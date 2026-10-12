import os
import numpy as np
import einops
import imageio
from typing import Union
from matplotlib import pyplot as plt
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True  # UnidentifiedImageError: https://github.com/python-pillow/Pillow/issues/5631
from pathlib import Path

import torch
import torchvision
import wandb
import traceback

import lightning.pytorch as pl
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.utilities.rank_zero import rank_zero_only

from .util import exists, isheatmap

import torch.nn.functional as F
from sklearn.decomposition import PCA
from vidtok_v2.modules.util import compute_psnr, compute_ssim
from vidtok_v2.modules.lpips import LPIPS
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.functional.multimodal import clip_score

import argparse
import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from pathlib import Path
from tqdm import tqdm
from einops import rearrange
import requests
from sklearn.decomposition import PCA
import cv2
from decord import VideoReader
import torchvision.transforms as T
import torchvision.io as io
import json
import glob
from .pca_converter import convert_feature_to_rgb

class ImageVideoLogger(Callback):
    def __init__(
        self,
        batch_frequency,
        max_samples,
        clamp=True,
        increase_log_steps=True,
        batch_frequency_val=None,
        video_fps=8,
        rescale=True,
        disabled=False,
        log_on_batch_idx=True,  # log on batch_idx instead of global_step. global_step is fixed in validation. batch_idx restarts at each validation
        log_first_step=True,
        log_images_kwargs=None,
        log_videos_kwargs=None,
        log_before_first_step=True,
        enable_autocast=True,
    ):
        super().__init__()
        self.enable_autocast = enable_autocast
        self.rescale = rescale
        self.batch_freq = batch_frequency
        self.batch_freq_val = batch_frequency_val if batch_frequency_val is not None else batch_frequency
        self.video_fps = video_fps
        self.max_samples = max_samples
        self.log_steps = [2**n for n in range(int(np.log2(self.batch_freq)) + 1)]
        if not increase_log_steps:
            self.log_steps = [self.batch_freq]
        self.clamp = clamp
        self.disabled = disabled
        self.log_on_batch_idx = log_on_batch_idx
        self.log_images_kwargs = log_images_kwargs if log_images_kwargs else {}
        self.log_videos_kwargs = log_videos_kwargs if log_videos_kwargs else {}
        self.log_first_step = log_first_step
        self.log_before_first_step = log_before_first_step

    @rank_zero_only
    def log_img_local(
        self,
        save_dir,
        split,
        images,
        global_step,
        current_epoch,
        batch_idx,
        pl_module: Union[None, pl.LightningModule] = None,
    ):
        root = os.path.join(save_dir, "images", split)
        for k in images:
            if isheatmap(images[k]):
                fig, ax = plt.subplots()
                ax = ax.matshow(
                    images[k].cpu().numpy(), cmap="hot", interpolation="lanczos"
                )
                plt.colorbar(ax)
                plt.axis("off")

                filename = "{}_gs-{:06}_e-{:06}_b-{:06}.png".format(
                    k, global_step, current_epoch, batch_idx
                )
                os.makedirs(root, exist_ok=True)
                path = os.path.join(root, filename)
                plt.savefig(path)
                plt.close()
            else:
                if images[k].ndim == 5:
                    images[k] = einops.rearrange(images[k], "b c t h w -> (b t) c h w")
                nrow = self.log_images_kwargs.get("n_rows", 8)
                grid = torchvision.utils.make_grid(images[k], nrow=nrow)
                if self.rescale:
                    grid = (grid + 1.0) / 2.0  # -1,1 -> 0,1; c,h,w
                grid = grid.transpose(0, 1).transpose(1, 2).squeeze(-1)
                grid = grid.numpy()
                grid = (grid * 255).astype(np.uint8)
                filename = "{}_gs-{:06}_e-{:06}_b-{:06}.png".format(
                    k, global_step, current_epoch, batch_idx
                )
                path = os.path.join(root, filename)
                os.makedirs(os.path.split(path)[0], exist_ok=True)
                img = Image.fromarray(grid)
                img.save(path)
                if exists(pl_module):
                    assert isinstance(
                        pl_module.logger, WandbLogger
                    ), "logger_log_image only supports WandbLogger currently"
                    pl_module.logger.log_image(
                        key=f"{split}/{k}",
                        images=[
                            img,
                        ],
                        step=pl_module.global_step,
                    )

    @rank_zero_only
    def log_vid_local(
        self,
        save_dir,
        split,
        videos,
        global_step,
        current_epoch,
        batch_idx,
        pl_module: Union[None, pl.LightningModule] = None,
    ):
        root = os.path.join(save_dir, "videos", split)
        for k in videos:
            # if is video, we can add captions
            if isinstance(videos[k], torch.Tensor) and videos[k].ndim == 5:
                if self.rescale:
                    videos[k] = (videos[k] + 1.0) / 2.0  # -1,1 -> 0,1; c,h,w
                frames = [videos[k][:, :, i] for i in range(videos[k].shape[2])]
                frames = [torchvision.utils.make_grid(each, nrow=4) for each in frames]
                frames = [einops.rearrange(each, "c h w -> 1 c h w") for each in frames]
                frames = torch.clamp(torch.cat(frames, dim=0), min=0.0, max=1.0)
                frames = (frames.numpy() * 255).astype(np.uint8)

                filename = "{}_gs-{:06}_e-{:06}_b-{:06}.gif".format(
                    k, global_step, current_epoch, batch_idx
                )
                os.makedirs(root, exist_ok=True)
                path = os.path.join(root, filename)
                save_numpy_as_gif(frames, path, duration=1 / self.video_fps)
                if exists(pl_module):
                    assert isinstance(
                        pl_module.logger, WandbLogger
                    ), "log_videos only supports WandbLogger currently"
                    wandb.log({f"{split}/{k}": wandb.Video(frames, fps=self.video_fps)})  # k is str

    @rank_zero_only
    def log_img(self, pl_module, batch, batch_idx, split="train"):
        check_idx = batch_idx if self.log_on_batch_idx else pl_module.global_step
        if (
            (self.check_frequency(check_idx) or self.check_frequency_val(batch_idx, split))
            and hasattr(pl_module, "log_images")  # batch_idx % self.batch_freq == 0
            and callable(pl_module.log_images)
            and self.max_samples > 0
        ):
            logger = type(pl_module.logger)
            is_train = pl_module.training
            if is_train:
                pl_module.eval()

            with torch.no_grad(), torch.autocast(enabled=self.enable_autocast, device_type="cuda"):
                images = pl_module.log_images(batch)

            for k in images:
                N = min(images[k].shape[0], self.max_samples)
                if not isheatmap(images[k]):
                    images[k] = images[k][:N]
                if isinstance(images[k], torch.Tensor):
                    images[k] = images[k].detach().float().cpu()
                    if self.clamp and not isheatmap(images[k]):
                        images[k] = torch.clamp(images[k], -1.0, 1.0)

            self.log_img_local(
                pl_module.logger.save_dir,
                split,
                images,
                pl_module.global_step,
                pl_module.current_epoch,
                batch_idx,
                pl_module=pl_module
                if isinstance(pl_module.logger, WandbLogger)
                else None,
            )

            if is_train:
                pl_module.train()

    @rank_zero_only
    def log_vid(self, pl_module, batch, batch_idx, split="train"):
        check_idx = batch_idx if self.log_on_batch_idx else pl_module.global_step
        if (
            (self.check_frequency(check_idx) or self.check_frequency_val(batch_idx, split))
            and hasattr(pl_module, "log_videos")  # batch_idx % self.batch_freq == 0
            and callable(pl_module.log_videos)
            and self.max_samples > 0
        ):
            logger = type(pl_module.logger)
            is_train = pl_module.training
            if is_train:
                pl_module.eval()

            with torch.no_grad(), torch.autocast(enabled=self.enable_autocast, device_type="cuda"):
                videos = pl_module.log_videos(
                    batch, split=split, **self.log_videos_kwargs
                )

            for k in videos:
                N = min(videos[k].shape[0], self.max_samples)
                videos[k] = videos[k][:N]
                if isinstance(videos[k], torch.Tensor):
                    videos[k] = videos[k].detach().float().cpu()
                    if self.clamp:
                        videos[k] = torch.clamp(videos[k], -1.0, 1.0)

            self.log_vid_local(
                pl_module.logger.save_dir,
                split,
                videos,
                pl_module.global_step,
                pl_module.current_epoch,
                batch_idx,
                pl_module=pl_module
                if isinstance(pl_module.logger, WandbLogger)
                else None,
            )

            if is_train:
                pl_module.train()

    def check_frequency(self, check_idx):
        if ((check_idx % self.batch_freq) == 0 or (check_idx in self.log_steps)) and (
            check_idx > 0 or self.log_first_step
        ):
            try:
                self.log_steps.pop(0)
            except IndexError as e:
                pass
            return True
        return False

    def check_frequency_val(self, check_idx, split):
        if 'val' in split:
            if ((check_idx % self.batch_freq_val) == 0) and (
                check_idx > 0 or self.log_first_step):
                return True
        return False

    @rank_zero_only
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not self.disabled and (pl_module.global_step > 0 or self.log_first_step):
            self.log_img(pl_module, batch, batch_idx, split="train")
            self.log_vid(pl_module, batch, batch_idx, split="train")

    @rank_zero_only
    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if self.log_before_first_step and pl_module.global_step == 0:
            self.log_img(pl_module, batch, batch_idx, split="train")
            self.log_vid(pl_module, batch, batch_idx, split="train")

    #@rank_zero_only # removed to fix multiprocessing validation freezing
    def on_validation_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx, *args, **kwargs
    ):
        if not self.disabled and pl_module.global_step > 0:
            self.log_img(pl_module, batch, batch_idx, split="val")
            self.log_vid(pl_module, batch, batch_idx, split="val")
        if hasattr(pl_module, "calibrate_grad_norm"):
            if (
                pl_module.calibrate_grad_norm and batch_idx % 25 == 0
            ) and batch_idx > 0:
                self.log_gradients(trainer, pl_module, batch_idx=batch_idx)


def save_numpy_as_gif(frames, path, duration=None):
    """
    save numpy array as gif file
    """
    image_list = []
    for frame in frames:
        image = frame.transpose(1, 2, 0)
        image_list.append(image)
    if duration:
        imageio.mimsave(path, image_list, format="GIF", duration=duration, loop=0)
    else:
        imageio.mimsave(path, image_list, format="GIF", loop=0)

from vidtok_v2.modules.util import compute_psnr, compute_ssim
from .pca_converter import convert_feature_to_rgb

class FeatureVideoLogger(ImageVideoLogger):
    """Simple feature logger that computes metrics directly"""
    
    def log_img(self, pl_module, batch, batch_idx, split="train", **kwargs):
        """Direct metric computation without hijacking forward"""
        if self.disabled or split != "val":
            return
            
        try:
            # Get features
            if pl_module.use_features == "CLIP-B16":
                inputs = pl_module.extract_clip_features(batch['jpg'])  # [B, 512, T, H, W]
            elif pl_module.use_features == "DINOv2-B14":
                inputs = pl_module.extract_dino_features(batch['jpg'])  # [B, 768, T, H, W]
            elif pl_module.use_features == "DINOv2-B14-global":
                inputs = pl_module.extract_dino_features(batch['jpg'], global_features=True)  # [B, 768, T, 1, 1]                
            elif pl_module.use_features == "siglip2":
                inputs = pl_module.extract_siglip_features(batch['jpg'])  # [B, 768, T, H, W]
            elif pl_module.use_features == "vjepa2":
                inputs = pl_module.extract_vjepa_features(batch['jpg'])  # [B, 768, T, H, W]
            else:
                inputs = batch['jpg']  # [B, C, T, H, W]
            
            with torch.no_grad():
                # Forward pass to get reconstruction
                outputs = pl_module(inputs)
                if isinstance(outputs, tuple) and len(outputs) >= 2:
                    reconstructions = outputs[1]  # Get reconstruction
                else:
                    reconstructions = outputs

                if batch_idx % 10 == 0:
                    vid = reconstructions.float()
                    print(f"recons features: mean: {vid.mean():.3f}, std: {vid.std():.3f}, min: {vid.min():.3f}, max: {vid.max():.3f}. Inputs features: mean: {inputs.mean():.3f}, std: {inputs.std():.3f}, min: {inputs.min():.3f}, max: {inputs.max():.3f}")
                
                # Convert to RGB using PCA
                inputs_rgb = convert_feature_to_rgb(inputs)        # [B, 3, T, H, W]
                recons_rgb = convert_feature_to_rgb(reconstructions)  # [B, 3, T, H, W]
                
                # Compute metrics directly
                # Reshape to frames: [B*T, 3, H, W]
                B, C, T, H, W = inputs.shape
                inputs_frames = inputs.permute(0, 2, 1, 3, 4).reshape(B*T, C, H, W)
                recons_frames = reconstructions.permute(0, 2, 1, 3, 4).reshape(B*T, C, H, W)
                inputs_rgb_frames = inputs_rgb.permute(0, 2, 1, 3, 4).reshape(B*T, 3, H, W)
                recons_rgb_frames = recons_rgb.permute(0, 2, 1, 3, 4).reshape(B*T, 3, H, W)
                
                # Compute PSNR and SSIM
                psnr = compute_psnr(recons_frames, inputs_frames)
                ssim = compute_ssim(recons_frames, inputs_frames)
                pca_psnr = compute_psnr(recons_rgb_frames, inputs_rgb_frames)
                pca_ssim = compute_ssim(recons_rgb_frames, inputs_rgb_frames)
                
                # Log metrics
                pl_module.log(f"{split}/psnr", psnr, prog_bar=True, logger=True, sync_dist=True)
                pl_module.log(f"{split}/ssim", ssim, prog_bar=True, logger=True, sync_dist=True)
                pl_module.log(f"{split}/pca_psnr", pca_psnr, prog_bar=True, logger=True, sync_dist=True)
                pl_module.log(f"{split}/pca_ssim", pca_ssim, prog_bar=True, logger=True, sync_dist=True)
                
                #print(f"CLIP PCA Metrics (Step {pl_module.global_step}): PSNR={psnr:.2f}, SSIM={ssim:.4f}")
                
                # Optional: Log images to tensorboard
                if hasattr(pl_module.logger, 'experiment') and batch_idx == 0:
                    try:
                        # Log first frame of first sample
                        pred_img = recons_rgb[0, :, 0, :, :].cpu()  # [3, H, W]
                        target_img = inputs_rgb[0, :, 0, :, :].cpu()  # [3, H, W]
                        
                        if hasattr(pl_module.logger.experiment, 'add_image'):
                            # TensorBoard
                            pl_module.logger.experiment.add_image(
                                f"{split}/pca_reconstruction", pred_img, pl_module.global_step
                            )
                            pl_module.logger.experiment.add_image(
                                f"{split}/pca_target", target_img, pl_module.global_step
                            )
                        elif hasattr(pl_module.logger, 'log_image'):
                            # W&B (using Lightning's wrapper)
                            pl_module.logger.log_image(
                                key=f"{split}/pca_reconstruction", 
                                images=[pred_img],
                                step=pl_module.global_step
                            )
                            pl_module.logger.log_image(
                                key=f"{split}/pca_target", 
                                images=[target_img], 
                                step=pl_module.global_step
                            )
                    except:
                        pass  # Skip if image logging fails
                        
        except Exception as e:
            print(f"FeatureVideoLogger error: {e}")
            import traceback
            traceback.print_exc()

def save_numpy_as_gif(frames, path, duration=None):
    """
    save numpy array as gif file
    """
    image_list = []
    for frame in frames:
        image = frame.transpose(1, 2, 0)
        image_list.append(image)
    if duration:
        imageio.mimsave(path, image_list, format="GIF", duration=duration, loop=0)
    else:
        imageio.mimsave(path, image_list, format="GIF", loop=0)

def compute_cos_sim(inputs, reconstructions):
    recons_flat = rearrange(reconstructions, 'b c h w -> b (c h w)')
    inputs_flat = rearrange(inputs, 'b c h w -> b (c h w)')
    
    # Compute cosine similarity per sample: [b]
    cos_sim = F.cosine_similarity(recons_flat, inputs_flat, dim=1)
    return cos_sim.detach().mean()

def compute_l1(inputs, reconstructions):
    rec_loss = torch.abs(inputs.contiguous() - reconstructions.contiguous())
    return rec_loss.detach().mean()

def normalize_one_one(tensor):
    """Normalize each sample in batch independently to [-1,1]"""
    # tensor shape: [B, C, T, H, W] or [B, C, H, W]
    batch_size = tensor.shape[0]
    normalized = torch.zeros_like(tensor)
    
    for i in range(batch_size):
        sample = tensor[i]
        sample_min = sample.min()
        sample_max = sample.max()
        zero_one = (sample - sample_min) / (sample_max - sample_min + 1e-8)
        normalized[i] = zero_one * 2 - 1  # Scale to [-1, 1]
    
    return normalized

def normalize_zero_one(tensor):
    """Normalize each sample in batch independently to [0,1]"""
    # tensor shape: [B, C, T, H, W] or [B, C, H, W]
    batch_size = tensor.shape[0]
    normalized = torch.zeros_like(tensor)
    
    for i in range(batch_size):
        sample = tensor[i]
        sample_min = sample.min()
        sample_max = sample.max()
        zero_one = (sample - sample_min) / (sample_max - sample_min + 1e-8)
        normalized[i] = zero_one
    
    return normalized

class ValFeatureLogger(ImageVideoLogger):
    def __init__(self, use_4m=True, metrics=True, zero_one_metrics=True, check_token_count=True, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.total_plots = 0
        self.use_4m = False #TODO: change
        self.metrics = metrics
        self.zero_one_metrics = zero_one_metrics
        self.check_token_count = check_token_count
    
    def log_img(self, pl_module, batch, batch_idx, split="train", **kwargs):
        """Direct metric computation without hijacking forward"""
        if self.disabled or split != "val":
            return 
            
        try:
            # Get features
            if pl_module.use_features == "CLIP-B16":
                inputs = pl_module.extract_clip_features(batch['jpg'])  # [B, 512, T, H, W]
            elif pl_module.use_features == "DINOv2-B14":
                inputs = pl_module.extract_dino_features(batch['jpg'])  # [B, 768, T, H, W]
            elif pl_module.use_features == "siglip2":
                inputs = pl_module.extract_siglip_features(batch['jpg'])  # [B, 768, T, H, W]
            elif pl_module.use_features == "vjepa2":
                inputs = pl_module.extract_vjepa_features(batch['jpg'])  # [B, 768, T, H, W]
            else:
                inputs = batch['jpg']  # [B, C, T, H, W]

            #print(inputs.dtype, inputs.shape)
            #print(inputs.mean(), inputs.std(), inputs.min(), inputs.max())

            with torch.no_grad():
                # Forward pass to get reconstruction
                outputs = pl_module(inputs)
                if isinstance(outputs, tuple) and len(outputs) >= 2:
                    reconstructions = outputs[1]  # Get reconstruction
                else:
                    reconstructions = outputs
                
                if batch_idx % 10 == 0:
                    vid = reconstructions.float()
                    print(f"recons features: mean: {vid.mean():.3f}, std: {vid.std():.3f}, min: {vid.min():.3f}, max: {vid.max():.3f}. Inputs features: mean: {inputs.mean():.3f}, std: {inputs.std():.3f}, min: {inputs.min():.3f}, max: {inputs.max():.3f}")

                if self.check_token_count:
                    z = pl_module.encode(inputs)
                    print(f"encoding shape: {z[0].shape}")
                    print(f"token count: {np.prod(z[0].shape)}")          

                # Convert to RGB using PCA
                inputs_rgb = convert_feature_to_rgb(inputs)        # [B, 3, T, H, W]
                recons_rgb = convert_feature_to_rgb(reconstructions)  # [B, 3, T, H, W]

                # Compute metrics directly
                # Reshape to frames: [B*T, 3, H, W]
                B, C, T, H, W = inputs_rgb.shape
                inputs_frames = inputs_rgb.permute(0, 2, 1, 3, 4).reshape(B*T, C, H, W)
                recons_frames = recons_rgb.permute(0, 2, 1, 3, 4).reshape(B*T, C, H, W)
                
                # Compute PSNR and SSIM
                input_vidtok_psnr = compute_psnr(recons_frames, inputs_frames)
                input_vidtok_ssim = compute_ssim(recons_frames, inputs_frames)
                input_vidtok_cos_sim = compute_cos_sim(inputs_frames, recons_frames)
                input_vidtok_l1 = compute_l1(inputs_frames, recons_frames)

                # Log metrics
                pl_module.log(f"{split}/pca_psnr", input_vidtok_psnr, prog_bar=True, logger=True, sync_dist=True)
                pl_module.log(f"{split}/pca_ssim", input_vidtok_ssim, prog_bar=True, logger=True, sync_dist=True)

                #print(f"CLIP PCA Metrics (Step {pl_module.global_step}): PSNR={psnr:.2f}, SSIM={ssim:.4f}")
                
                # Optional: Log images to tensorboard
                if hasattr(pl_module.logger, 'experiment') and batch_idx == 0:
                    try:
                        # Log first frame of first sample
                        pred_img = recons_rgb[0, :, 0, :, :].cpu()  # [3, H, W]
                        target_img = inputs_rgb[0, :, 0, :, :].cpu()  # [3, H, W]
                        
                        if hasattr(pl_module.logger.experiment, 'add_image'):
                            # TensorBoard
                            pl_module.logger.experiment.add_image(
                                f"{split}/pca_reconstruction", pred_img, pl_module.global_step
                            )
                            pl_module.logger.experiment.add_image(
                                f"{split}/pca_target", target_img, pl_module.global_step
                            )
                        elif hasattr(pl_module.logger, 'log_image'):
                            # W&B (using Lightning's wrapper)
                            pl_module.logger.log_image(
                                key=f"{split}/pca_reconstruction", 
                                images=[pred_img],
                                step=pl_module.global_step
                            )
                            pl_module.logger.log_image(
                                key=f"{split}/pca_target", 
                                images=[target_img], 
                                step=pl_module.global_step
                            )
                    except:
                        pass  # Skip if image logging fails

                num_to_viz = min(5, inputs.shape[0])
                rgb_frames = batch['jpg'].permute(0, 2, 3, 4, 1).cpu().numpy()  # [B, 3, T, H, W] -> [B, T, H, W, 3]
                # print(f"rgb_frames.shape: {rgb_frames.shape}")
                inputs_viz = inputs_rgb.permute(0, 2, 3, 4, 1).cpu().numpy()  # [B, 3, T, H, W] -> [B, T, H, W, 3]
                # print(f"inputs_viz.shape: {inputs_viz.shape}")
                recons_viz = recons_rgb.permute(0, 2, 3, 4, 1).cpu().numpy()  # [B, 3, T, H, W] -> [B, T, H, W, 3]

                if pl_module.use_features == "vjepa2":
                    for i in range(num_to_viz):                
                        self.visualize_features_pca(inputs_viz[i], recons_viz[i], save_path=os.path.join(pl_module.logger.save_dir, f"{split}_vidtok_pca_{i}.png"))
                        self.visualize_rgb_vjepa_features(rgb_frames[i], inputs_viz[i], recons_viz[i], 
                                        save_path=os.path.join(pl_module.logger.save_dir, f"{split}_rgb_pca_{i}.png"), 
                                        alignment_method='temporal_uniform')

                else:
                    pass

            print(f"VidTok → PSNR: {input_vidtok_psnr:.3f} | SSIM: {input_vidtok_ssim:.3f} | Cos: {input_vidtok_cos_sim:.3f} | L1: {input_vidtok_l1:.3f}")

        except Exception as e:
            print(f"FeatureVideoLogger error: {e}")
            import traceback
            traceback.print_exc()

    def visualize_feature_channels(self, original, reconstructed, save_path=None):
        """Visualize specific feature channels"""
        original, reconstructed = torch.from_numpy(original), torch.from_numpy(reconstructed)
        if original.dim() == 5:
            original = original[0]
            reconstructed = reconstructed[0]
        n_frames, d, h, w = original.shape
        
        # Select some channels to visualize
        channels_to_show = [0, d//4, d//2, 3*d//4, d-1]
        n_channels = len(channels_to_show)
        
        fig, axes = plt.subplots(2, n_channels, figsize=(2*n_channels, 4))
        
        # Handle single channel case
        if n_channels == 1:
            axes = axes.reshape(2, 1)
        
        # Show first frame for selected channels
        frame_idx = 0
        for i, ch in enumerate(channels_to_show):
            if ch < d:
                # Original channel
                orig_ch = original[frame_idx, ch].cpu().numpy()
                im1 = axes[0, i].imshow(orig_ch, cmap='viridis')
                axes[0, i].set_title(f'Orig Ch {ch}')
                axes[0, i].axis('off')
                plt.colorbar(im1, ax=axes[0, i])
                
                # Reconstructed channel
                recon_ch = reconstructed[frame_idx, ch].cpu().numpy()
                im2 = axes[1, i].imshow(recon_ch, cmap='viridis')
                axes[1, i].set_title(f'Recon Ch {ch}')
                axes[1, i].axis('off')
                plt.colorbar(im2, ax=axes[1, i])
        
        plt.suptitle(f'Feature Channels Comparison (Frame {frame_idx})', fontsize=14)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Channel visualization saved to {save_path}")
        
        return fig

    def visualize_features_pca(self, orig_pca, recon_pca, save_path=None):
        """Visualize features using PCA projection"""
        if orig_pca.ndim == 5:
            orig_pca = orig_pca[0]
            recon_pca = recon_pca[0]
        n_frames, d, h, w = orig_pca.shape
        
        # Create visualization
        n_frames_to_show = min(n_frames, 8)
        fig, axes = plt.subplots(2, n_frames_to_show, figsize=(2*n_frames_to_show, 4))
        
        # Handle single frame case
        if n_frames_to_show == 1:
            axes = axes.reshape(2, 1)
        
        for i in range(n_frames_to_show):
            # Original PCA
            axes[0, i].imshow(orig_pca[i])
            axes[0, i].set_title(f'Original Frame {i}')
            axes[0, i].axis('off')
            
            # Reconstructed PCA
            axes[1, i].imshow(recon_pca[i])
            axes[1, i].set_title(f'Reconstructed Frame {i}')
            axes[1, i].axis('off')
        
        plt.suptitle('CLIP Features Visualization (PCA)', fontsize=14)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"PCA visualization saved to {save_path}")
        
        return fig, (orig_pca, recon_pca)

    def visualize_rgb_vjepa_features(self, rgb_frames, gt_vjepa_pca, recon_vjepa_pca, 
                                    save_path=None, alignment_method='vjepa_mapping'):
        """
        Visualize RGB frames, ground truth VJEPA features, and reconstructed VJEPA features
        Designed to work with the img_log function format.
        
        Args:
            rgb_frames: Original RGB frames [T, H, W, 3] (numpy array, already normalized)
            gt_vjepa_pca: Ground truth VJEPA features [T, H_f, W_f, 3] (numpy array, already PCA'd and normalized)
            recon_vjepa_pca: Reconstructed VJEPA features [T, H_f, W_f, 3] (numpy array, already PCA'd and normalized)
            save_path: Path to save the visualization
            alignment_method: How to align RGB frames with VJEPA frames
        """
        
        # Get shapes - input format matches img_log
        n_rgb_frames, H_rgb, W_rgb, _ = rgb_frames.shape  # [17, H, W, 3]
        n_vjepa_frames, H_vjepa, W_vjepa, _ = gt_vjepa_pca.shape  # [8, H_f, W_f, 3]
        
        # print(f"RGB frames: {rgb_frames.shape}, VJEPA features: {gt_vjepa_pca.shape}")
        
        # Get corresponding RGB frame indices
        rgb_frame_indices = self.get_rgb_frame_indices(n_rgb_frames, n_vjepa_frames, alignment_method)
        
        # Create visualization
        n_frames_to_show = min(n_vjepa_frames, 8)
        fig, axes = plt.subplots(3, n_frames_to_show, figsize=(2.5*n_frames_to_show, 7.5))
        
        # Handle single frame case
        if n_frames_to_show == 1:
            axes = axes.reshape(3, 1)
        
        for i in range(n_frames_to_show):
            # Row 1: RGB frames (corresponding to VJEPA temporal positions)
            rgb_idx = rgb_frame_indices[i]
            rgb_img = rgb_frames[rgb_idx]  # Already [H, W, 3] and normalized
            
            axes[0, i].imshow(rgb_img)
            axes[0, i].set_title(f'RGB Frame {rgb_idx}', fontsize=10)
            axes[0, i].axis('off')
            
            # Row 2: Ground Truth VJEPA Features (already PCA'd and normalized)
            gt_img = gt_vjepa_pca[i]  # Already [H_f, W_f, 3] and normalized
            axes[1, i].imshow(gt_img)
            axes[1, i].set_title(f'GT VJEPA {i}', fontsize=10)
            axes[1, i].axis('off')
            
            # Row 3: Reconstructed VJEPA Features (already PCA'd and normalized)
            recon_img = recon_vjepa_pca[i]  # Already [H_f, W_f, 3] and normalized
            axes[2, i].imshow(recon_img)
            axes[2, i].set_title(f'Recon VJEPA {i}', fontsize=10)
            axes[2, i].axis('off')
        
        # Add row labels
        axes[0, 0].set_ylabel('RGB Frames', rotation=0, size='large', labelpad=60)
        axes[1, 0].set_ylabel('GT VJEPA', rotation=0, size='large', labelpad=60)
        axes[2, 0].set_ylabel('Recon VJEPA', rotation=0, size='large', labelpad=60)
        
        # Add alignment info to title
        alignment_info = f" (RGB indices: {rgb_frame_indices})"
        plt.suptitle(f'RGB vs VJEPA Features Comparison{alignment_info}', fontsize=14)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"RGB-VJEPA visualization saved to {save_path}")
            plt.close(fig)  # Close to free memory
        
        return fig

    def get_rgb_frame_indices(self, n_rgb_frames, n_vjepa_frames, method='vjepa_mapping'):
        """
        Get RGB frame indices that correspond to VJEPA frames
        
        Args:
            n_rgb_frames: Number of RGB frames (typically 17)
            n_vjepa_frames: Number of VJEPA frames (typically 8)
            method: Alignment method
        
        Returns:
            List of RGB frame indices to display
        """
        
        if method == 'vjepa_mapping':
            # Simulate VJEPA2's 2x temporal downsampling
            # For 17→8: [0, 2, 4, 6, 8, 10, 12, 14] (skip last frame to fit 8)
            if n_rgb_frames == 17 and n_vjepa_frames == 8:
                return [0, 2, 4, 6, 8, 10, 12, 14]
            else:
                # General case: every 2nd frame
                step = max(1, n_rgb_frames // n_vjepa_frames)
                indices = [min(i * step, n_rgb_frames - 1) for i in range(n_vjepa_frames)]
                return indices
        
        elif method == 'temporal_uniform':
            # Evenly spaced frames across the entire video
            indices = np.linspace(0, n_rgb_frames - 1, n_vjepa_frames).astype(int)
            return indices.tolist()
        
        elif method == 'center_focused':
            # More frames from center of video
            start = max(0, (n_rgb_frames - n_vjepa_frames * 2) // 2)
            indices = [start + i * 2 for i in range(n_vjepa_frames)]
            indices = [min(max(idx, 0), n_rgb_frames - 1) for idx in indices]
            return indices
        
        else:
            # Default: temporal_uniform
            indices = np.linspace(0, n_rgb_frames - 1, n_vjepa_frames).astype(int)
            return indices.tolist()

    def triple_visualize_features_pca(self, orig_pca, vidtok_recon_pca, fourm_recon_pca, save_path=None):
        """Visualize features using PCA projection for original, VidTok, and 4M reconstructions"""
        if orig_pca.ndim == 5:
            orig_pca = orig_pca[0]
            vidtok_recon_pca = vidtok_recon_pca[0]
            fourm_recon_pca = fourm_recon_pca[0]
        
        n_frames, d, h, w = orig_pca.shape
        
        # Create visualization
        n_frames_to_show = min(n_frames, 8)
        fig, axes = plt.subplots(3, n_frames_to_show, figsize=(2*n_frames_to_show, 6))
        
        # Handle single frame case
        if n_frames_to_show == 1:
            axes = axes.reshape(3, 1)
        
        for i in range(n_frames_to_show):
            # Original PCA
            axes[0, i].imshow(orig_pca[i])
            axes[0, i].set_title(f'Original Frame {i}')
            axes[0, i].axis('off')
            
            # VidTok Reconstructed PCA
            axes[1, i].imshow(vidtok_recon_pca[i])
            axes[1, i].set_title(f'VidTok Recon Frame {i}')
            axes[1, i].axis('off')
            
            # 4M Reconstructed PCA
            axes[2, i].imshow(fourm_recon_pca[i])
            axes[2, i].set_title(f'4M Recon Frame {i}')
            axes[2, i].axis('off')
        
        # Add row labels
        axes[0, 0].set_ylabel('Original', rotation=0, size='large', labelpad=40)
        axes[1, 0].set_ylabel('VidTok', rotation=0, size='large', labelpad=40)
        axes[2, 0].set_ylabel('4M', rotation=0, size='large', labelpad=40)
        
        plt.suptitle('CLIP Features Visualization (PCA Comparison)', fontsize=14)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"PCA visualization saved to {save_path}")
        
        return fig, (orig_pca, vidtok_recon_pca, fourm_recon_pca)

    def quad_visualize_features_pca(self, rgb_frames, orig_pca, vidtok_recon_pca, fourm_recon_pca, save_path=None):
        """Visualize RGB frames and features using PCA projection"""
        # Handle batch dimensions
        if rgb_frames.ndim == 5:
            rgb_frames = rgb_frames[0]  # [T, C, H, W]
        if orig_pca.ndim == 5:
            orig_pca = orig_pca[0]
            vidtok_recon_pca = vidtok_recon_pca[0]
            fourm_recon_pca = fourm_recon_pca[0]
        
        n_frames, d, h, w = orig_pca.shape
        
        # Convert RGB frames to numpy if tensor
        if torch.is_tensor(rgb_frames):
            # Assuming rgb_frames is [T, C, H, W] and normalized
            rgb_numpy = rgb_frames.permute(0, 2, 3, 1).cpu().numpy()  # [T, H, W, C]
            # If normalized to [-1, 1] or [0, 1], convert to [0, 1]
            if rgb_numpy.min() < 0:
                rgb_numpy = (rgb_numpy + 1) / 2  # [-1, 1] -> [0, 1]
            rgb_numpy = np.clip(rgb_numpy, 0, 1)
        else:
            rgb_numpy = rgb_frames
            # Ensure [0, 1] range
            if rgb_numpy.max() > 1:
                rgb_numpy = rgb_numpy / 255.0
        
        # Create visualization
        n_frames_to_show = min(n_frames, 8)
        fig, axes = plt.subplots(4, n_frames_to_show, figsize=(2*n_frames_to_show, 8))
        
        # Handle single frame case
        if n_frames_to_show == 1:
            axes = axes.reshape(4, 1)
        
        for i in range(n_frames_to_show):
            # Original RGB frames (top row)
            axes[0, i].imshow(rgb_numpy[i])
            axes[0, i].set_title(f'RGB Frame {i}')
            axes[0, i].axis('off')
            
            # Original PCA (second row)
            axes[1, i].imshow(orig_pca[i])
            axes[1, i].set_title(f'GT CLIP Frame {i}')
            axes[1, i].axis('off')
            
            # VidTok Reconstructed PCA (third row)
            axes[2, i].imshow(vidtok_recon_pca[i])
            axes[2, i].set_title(f'VidTok Recon Frame {i}')
            axes[2, i].axis('off')
            
            # 4M Reconstructed PCA (bottom row)
            axes[3, i].imshow(fourm_recon_pca[i])
            axes[3, i].set_title(f'4M Recon Frame {i}')
            axes[3, i].axis('off')
        
        # Add row labels on the left
        axes[0, 0].set_ylabel('Original RGB', rotation=0, size='large', labelpad=60)
        axes[1, 0].set_ylabel('GT CLIP', rotation=0, size='large', labelpad=60)
        axes[2, 0].set_ylabel('VidTok', rotation=0, size='large', labelpad=60)
        axes[3, 0].set_ylabel('4M', rotation=0, size='large', labelpad=60)
        
        plt.suptitle('RGB + CLIP Features Visualization (PCA Comparison)', fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"RGB + PCA visualization saved to {save_path}")
        
        return fig, (rgb_numpy, orig_pca, vidtok_recon_pca, fourm_recon_pca)


    def reconstruct_features_from_tokens(self, inputs):
        """Reconstruct CLIP features from discrete tokens"""
        device = inputs.device
        tokenizer_path = self.download_tokenizer()
        ckpt, config = load_safetensors(tokenizer_path)
        tokenizer = VQVAE(config=config)
        tokenizer.load_state_dict(ckpt)
        tokenizer = tokenizer.to(device).eval()
        codebook_size = config.get('codebook_size', 8192)
        print(f"Loaded tokenizer with codebook size: {codebook_size}")

        with torch.no_grad():
            print(inputs.shape)
            tokens = tokenizer.tokenize(inputs)
            if tokens.size(-1) == 1:  # For global embedding tokens, squeeze last dimension
                tokens = tokens.squeeze(2)
            tokens = rearrange(tokens, "b h w -> b (h w)")
            tokens = tokens.detach().cpu().numpy().astype(np.int16)

            # tokens = rearrange(tokens, '(b n t) d -> b n t d', 
            #         b=inputs.shape[0], n=1, t=17)
            # Convert tokens to tensor
            if isinstance(tokens, np.ndarray):
                tokens = torch.from_numpy(tokens).long().to(device)
            
            print(f"Input tokens shape: {tokens.shape}")
            
            # Handle different token shapes
            if tokens.dim() == 3:  # [n_crops, n_frames, spatial_tokens] 
                print("Detected 3D tokens: [crops, frames, spatial_tokens]")
                # Take first crop for now - you could extend this to handle multiple crops
                tokens = tokens[0]  # [n_frames, spatial_tokens]
                print(f"Using first crop, shape: {tokens.shape}")
            
            if tokens.dim() == 2:  # [n_frames, spatial_tokens]
                # Assume 14x14 spatial grid for CLIP-B16
                spatial_dim = int(np.sqrt(tokens.shape[1]))
                if spatial_dim ** 2 == tokens.shape[1]:
                    tokens = tokens.reshape(tokens.shape[0], spatial_dim, spatial_dim)
                    print(f"Reshaped to spatial format: {tokens.shape}")
                else:
                    raise ValueError(f"Cannot reshape tokens to spatial grid. Shape: {tokens.shape}")
            elif tokens.dim() == 3:  # [n_frames, height, width]
                print(f"Tokens already in spatial format: {tokens.shape}")
            else:
                raise ValueError(f"Unexpected token dimensions: {tokens.shape}")
            
            # Reconstruct features using 4M tokenizer
            reconstructed_features = tokenizer.decode_tokens(tokens)
            print(f"Reconstructed features shape: {reconstructed_features.shape}")
            
            # Add batch dimension if missing to match input format
            # if reconstructed_features.dim() == 4:  # [frames, channels, height, width]
            #     reconstructed_features = reconstructed_features.unsqueeze(0)  # [1, frames, channels, height, width]
            #     print(f"Added batch dimension: {reconstructed_features.shape}")

        #print(f"Rec features: {reconstructed_features.max(), reconstructed_features.min()}")    
        return reconstructed_features

    def download_tokenizer(self):
        """Download the CLIP tokenizer if not available locally"""
        url = "https://huggingface.co/EPFL-VILAB/4M_tokenizers_CLIP-B16_8k_224-448/resolve/main/model.safetensors"
        local_path = "./clip_tokenizer.safetensors"
        
        if not os.path.exists(local_path):
            print("Downloading CLIP tokenizer...")
            response = requests.get(url)
            response.raise_for_status()
            with open(local_path, 'wb') as f:
                f.write(response.content)
            print(f"Downloaded to {local_path}")
        
        return local_path

    def create_quad_comparison_video(self, orig_pca, vidtok_recon_pca, fourm_recon_pca, video_frames, output_path, fps=4):
        """Create quad-view video: original video | original CLIP features | VidTok reconstructed | 4M reconstructed"""
        
        # Handle different input shapes for PCA features
        if orig_pca.ndim == 5:  # [batch, frames, height, width, channels]
            orig_pca = orig_pca[0]  # Take first batch
            vidtok_recon_pca = vidtok_recon_pca[0]
            fourm_recon_pca = fourm_recon_pca[0]
        elif orig_pca.ndim == 4:  # [frames, height, width, channels]
            pass  # Already correct
        else:
            raise ValueError(f"Unexpected PCA array dimensions: {orig_pca.shape}")
            
        n_frames, h, w, c = orig_pca.shape
        print(f"Creating quad comparison video: {n_frames} frames")
        print(f"  Original RGB: will be resized to 224x224")
        print(f"  CLIP features: {h}x{w} (should be 14x14)")
        
        # Ensure CLIP features have 3 channels for visualization
        if c == 3:
            pass  # Already RGB
        elif c == 1:
            # Convert grayscale to RGB
            orig_pca = np.repeat(orig_pca, 3, axis=-1)
            vidtok_recon_pca = np.repeat(vidtok_recon_pca, 3, axis=-1)
            fourm_recon_pca = np.repeat(fourm_recon_pca, 3, axis=-1)
        else:
            # Take first 3 channels if more than 3
            orig_pca = orig_pca[..., :3]
            vidtok_recon_pca = vidtok_recon_pca[..., :3]
            fourm_recon_pca = fourm_recon_pca[..., :3]
        
        # Normalize PCA features to [0, 1] and convert to uint8
        print(video_frames.dtype, video_frames.max(), video_frames.min())
        video_frames = (video_frames * 255).astype(np.uint8)
        orig_pca_uint8 = (orig_pca * 255).astype(np.uint8)
        vidtok_recon_uint8 = (vidtok_recon_pca * 255).astype(np.uint8)
        fourm_recon_uint8 = (fourm_recon_pca * 255).astype(np.uint8)
        
        # Prepare video tensor for torchvision
        # Layout: 2x2 grid
        # [Original RGB] [GT CLIP]
        # [VidTok CLIP] [4M CLIP]
        
        video_tensor_list = []
        
        for i in range(n_frames):
            # Original RGB frame [224, 224, 3]
            orig_frame = video_frames[i]
            
            # Resize CLIP features from 14x14 to 224x224 for better visibility
            orig_clip_resized = cv2.resize(orig_pca_uint8[i], (224, 224))
            vidtok_clip_resized = cv2.resize(vidtok_recon_uint8[i], (224, 224))
            fourm_clip_resized = cv2.resize(fourm_recon_uint8[i], (224, 224))
            
            # Add text labels
            orig_frame_labeled = orig_frame.copy()
            orig_clip_labeled = orig_clip_resized.copy()
            vidtok_clip_labeled = vidtok_clip_resized.copy()
            fourm_clip_labeled = fourm_clip_resized.copy()
            
            cv2.putText(orig_frame_labeled, "Original RGB", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(orig_clip_labeled, "GT CLIP Features", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(vidtok_clip_labeled, "VidTok CLIP", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(fourm_clip_labeled, "4M CLIP", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Create 2x2 grid
            top_row = np.hstack([orig_frame_labeled, orig_clip_labeled])     # [224, 448, 3]
            bottom_row = np.hstack([vidtok_clip_labeled, fourm_clip_labeled])  # [224, 448, 3]
            combined_frame = np.vstack([top_row, bottom_row])                # [448, 448, 3]
            
            # Convert to tensor format: [C, H, W] and RGB to RGB (no conversion needed)
            frame_tensor = torch.from_numpy(combined_frame).permute(2, 0, 1).float()
            video_tensor_list.append(frame_tensor)
        
        # Stack into video tensor
        video_tensor = torch.stack(video_tensor_list, dim=0)
        video_tensor = video_tensor.permute(0, 2, 3, 1)
        
        # Ensure values are in [0, 255] range for uint8
        video_tensor = video_tensor.clamp(0, 255).byte()
        
        print(f"Final video tensor shape: {video_tensor.shape}")
        print(f"Output video dimensions: 448x448 (2x2 grid of 224x224 panels)")
        
        # Save video using torchvision
        io.write_video(output_path, video_tensor, fps=fps, video_codec='libx264')
        
        print(f"Quad comparison video saved to {output_path}")
        
        return output_path  

class LongValFeatureLogger(ImageVideoLogger):
    def __init__(self, use_4m=False, metrics=True, zero_one_metrics=True, check_token_count=True, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.total_plots = 0
        self.use_4m = False
        self.metrics = metrics
        self.zero_one_metrics = zero_one_metrics
        self.check_token_count = check_token_count
        
        # Add validation tracking variables
        self.val_metrics_buffer = []
        self.val_4m_metrics_buffer = []
        self.videos_visualized = 0
        self.max_videos_to_visualize = 10

    def on_validation_epoch_start(self, trainer, pl_module):
        """Reset validation tracking at the start of each validation epoch"""
        self.val_metrics_buffer = []
        self.val_4m_metrics_buffer = []
        self.videos_visualized = 0
        
    def on_validation_epoch_end(self, trainer, pl_module):
        """Compute and log aggregated metrics at the end of validation epoch"""
        if not self.metrics or len(self.val_metrics_buffer) == 0:
            return
            
        # Aggregate VidTok metrics
        avg_metrics = {}
        for key in self.val_metrics_buffer[0].keys():
            avg_metrics[key] = sum(batch[key] for batch in self.val_metrics_buffer) / len(self.val_metrics_buffer)
        
        # Aggregate 4M metrics if available
        avg_4m_metrics = {}
        if self.use_4m and len(self.val_4m_metrics_buffer) > 0:
            for key in self.val_4m_metrics_buffer[0].keys():
                avg_4m_metrics[key] = sum(batch[key] for batch in self.val_4m_metrics_buffer) / len(self.val_4m_metrics_buffer)
        
        # Log aggregated metrics
        split = "val"
        pl_module.log(f"{split}/avg_psnr", avg_metrics['psnr'], prog_bar=True, logger=True, sync_dist=True)
        pl_module.log(f"{split}/avg_ssim", avg_metrics['ssim'], prog_bar=True, logger=True, sync_dist=True)
        pl_module.log(f"{split}/avg_pca_psnr", avg_metrics['pca_psnr'], prog_bar=True, logger=True, sync_dist=True)
        pl_module.log(f"{split}/avg_pca_ssim", avg_metrics['pca_ssim'], prog_bar=True, logger=True, sync_dist=True)
        pl_module.log(f"{split}/avg_cos_sim", avg_metrics['cos_sim'], prog_bar=True, logger=True, sync_dist=True)
        pl_module.log(f"{split}/avg_l1", avg_metrics['l1'], prog_bar=True, logger=True, sync_dist=True)
        
        if self.use_4m and avg_4m_metrics:
            pl_module.log(f"{split}/avg_4m_psnr", avg_4m_metrics['psnr'], prog_bar=True, logger=True, sync_dist=True)
            pl_module.log(f"{split}/avg_4m_ssim", avg_4m_metrics['ssim'], prog_bar=True, logger=True, sync_dist=True)
            pl_module.log(f"{split}/avg_4m_pca_psnr", avg_4m_metrics['pca_psnr'], prog_bar=True, logger=True, sync_dist=True)
            pl_module.log(f"{split}/avg_4m_pca_ssim", avg_4m_metrics['pca_ssim'], prog_bar=True, logger=True, sync_dist=True)
            pl_module.log(f"{split}/avg_4m_cos_sim", avg_4m_metrics['cos_sim'], prog_bar=True, logger=True, sync_dist=True)
            pl_module.log(f"{split}/avg_4m_l1", avg_4m_metrics['l1'], prog_bar=True, logger=True, sync_dist=True)
        
        # Print summary
        print(f"\n=== Validation Summary (n={len(self.val_metrics_buffer)} batches) ===")
        print(f"VidTok → PSNR: {avg_metrics['psnr']:.3f} | SSIM: {avg_metrics['ssim']:.3f} | Cos: {avg_metrics['cos_sim']:.3f} | L1: {avg_metrics['l1']:.3f}")
        
        if self.use_4m and avg_4m_metrics:
            print(f"4M     → PSNR: {avg_4m_metrics['psnr']:.3f} | SSIM: {avg_4m_metrics['ssim']:.3f} | Cos: {avg_4m_metrics['cos_sim']:.3f} | L1: {avg_4m_metrics['l1']:.3f}")
            print(f"Diff   → PSNR: {avg_metrics['psnr'] - avg_4m_metrics['psnr']:+.3f} | SSIM: {avg_metrics['ssim'] - avg_4m_metrics['ssim']:+.3f} | Cos: {avg_metrics['cos_sim'] - avg_4m_metrics['cos_sim']:+.3f} | L1: {avg_metrics['l1'] - avg_4m_metrics['l1']:+.3f}")

    def log_img(self, pl_module, batch, batch_idx, split="train", **kwargs):
        """Direct metric computation without hijacking forward"""
        if self.disabled or split != "val":
            return

        try:
            self.norm = pl_module.normalize

            # Get features
            if pl_module.use_features == "CLIP-B16":
                inputs = pl_module.extract_clip_features(batch['jpg'], norm=self.norm)
                inputs_4m = pl_module.extract_clip_features(batch['jpg'], norm=False)
            elif pl_module.use_features == "DINOv2-B14":
                inputs = pl_module.extract_dino_features(batch['jpg'], norm=self.norm)
                inputs_4m = pl_module.extract_dino_features(batch['jpg'], norm=False)
            elif pl_module.use_features == "DINOv2-B14-global":
                inputs = pl_module.extract_dino_features(batch['jpg'], global_features=True, norm=self.norm)
                inputs_4m = pl_module.extract_dino_features(batch['jpg'], global_features=True, norm=False)
            elif pl_module.use_features == "siglip2":
                inputs = pl_module.extract_siglip_features(batch['jpg'], norm=self.norm)
            elif pl_module.use_features == "vjepa2":
                inputs = pl_module.extract_vjepa_features(batch['jpg'], norm=self.norm)
            else:
                inputs = batch['jpg']
                inputs_4m = batch['jpg']

            with torch.no_grad():
                outputs = pl_module(inputs)
                if isinstance(outputs, tuple) and len(outputs) >= 2:
                    reconstructions = outputs[1]
                else:
                    reconstructions = outputs

                if batch_idx % 10 == 0:
                    vid = reconstructions.float()
                    print(f"recons features: mean: {vid.mean():.3f}, std: {vid.std():.3f}, min: {vid.min():.3f}, max: {vid.max():.3f}. Inputs features: mean: {inputs.mean():.3f}, std: {inputs.std():.3f}, min: {inputs.min():.3f}, max: {inputs.max():.3f}")

                if self.check_token_count and batch_idx == 0:  # Only check on first batch
                    z = pl_module.encode(inputs)
                    print(f"latent shape: {z[0].shape}")
                    print(f"latent size: {np.prod(z[0].shape)}")

                inputs_rgb = convert_feature_to_rgb(inputs)
                recons_rgb = convert_feature_to_rgb(reconstructions)
                B, C, T, H, W = inputs.shape

                if self.use_4m:
                    recons_4m = []
                    inputs_4m = inputs_4m.permute(0, 2, 1, 3, 4)
                    for i in range(inputs.shape[0]):
                        recons_4m.append(self.reconstruct_features_from_tokens(inputs_4m[i], modality = pl_module.use_features).cpu())

                    recons_4m = torch.from_numpy(np.array(recons_4m)).to(inputs.device)
                    if self.norm:
                        recons_4m = normalize_one_one(recons_4m)

                    recons_4m_rgb = convert_feature_to_rgb(recons_4m.permute(0, 2, 1, 3, 4)).to(inputs.device)
                    recons_4m_frames = recons_4m.reshape(B*T, C, H, W)
                    recons_4m_rgb_frames = recons_4m_rgb.permute(0, 2, 1, 3, 4).reshape(B*T, 3, H, W)

                    if self.zero_one_metrics:
                        recons_4m_frames = normalize_zero_one(recons_4m_frames)
                        recons_4m_rgb_frames = normalize_zero_one(recons_4m_rgb_frames)

                    recons_4m_viz = recons_4m_rgb.permute(0, 2, 3, 4, 1).cpu().numpy()

                if self.metrics:
                    inputs_frames = inputs.permute(0, 2, 1, 3, 4).reshape(B*T, C, H, W)
                    recons_frames = reconstructions.permute(0, 2, 1, 3, 4).reshape(B*T, C, H, W)
                    inputs_rgb_frames = inputs_rgb.permute(0, 2, 1, 3, 4).reshape(B*T, 3, H, W)
                    recons_rgb_frames = recons_rgb.permute(0, 2, 1, 3, 4).reshape(B*T, 3, H, W)

                    print(f"Raw Cos Sim: {compute_cos_sim(inputs_frames, recons_frames):.3f}")

                    if self.zero_one_metrics:
                        inputs_frames = normalize_zero_one(inputs_frames)
                        recons_frames = normalize_zero_one(recons_frames)
                        inputs_rgb_frames = normalize_zero_one(inputs_rgb_frames)
                        recons_rgb_frames = normalize_zero_one(recons_rgb_frames)

                    input_vidtok_psnr = compute_psnr(recons_frames, inputs_frames)
                    input_vidtok_ssim = compute_ssim(recons_frames, inputs_frames)
                    input_vidtok_pca_psnr = compute_psnr(recons_rgb_frames, inputs_rgb_frames)
                    input_vidtok_pca_ssim = compute_ssim(recons_rgb_frames, inputs_rgb_frames)
                    input_vidtok_cos_sim = compute_cos_sim(inputs_frames, recons_frames)
                    input_vidtok_l1 = compute_l1(inputs_frames, recons_frames)

                    # Store metrics for aggregation
                    batch_metrics = {
                        'psnr': input_vidtok_psnr,
                        'ssim': input_vidtok_ssim,
                        'pca_psnr': input_vidtok_pca_psnr,
                        'pca_ssim': input_vidtok_pca_ssim,
                        'cos_sim': input_vidtok_cos_sim,
                        'l1': input_vidtok_l1
                    }
                    self.val_metrics_buffer.append(batch_metrics)

                    if self.use_4m:
                        input_4m_psnr = compute_psnr(recons_4m_frames, inputs_frames)
                        input_4m_ssim = compute_ssim(recons_4m_frames, inputs_frames)
                        input_4m_pca_psnr = compute_psnr(recons_4m_rgb_frames, inputs_rgb_frames)
                        input_4m_pca_ssim = compute_ssim(recons_4m_rgb_frames, inputs_rgb_frames)
                        input_4m_cos_sim = compute_cos_sim(inputs_frames, recons_4m_frames)
                        input_4m_l1 = compute_l1(inputs_frames, recons_4m_frames)

                        batch_4m_metrics = {
                            'psnr': input_4m_psnr,
                            'ssim': input_4m_ssim,
                            'pca_psnr': input_4m_pca_psnr,
                            'pca_ssim': input_4m_pca_ssim,
                            'cos_sim': input_4m_cos_sim,
                            'l1': input_4m_l1
                        }
                        self.val_4m_metrics_buffer.append(batch_4m_metrics)

                    # Log individual batch metrics (removed from per-batch logging to reduce noise)
                    # pl_module.log(f"{split}/psnr", input_vidtok_psnr, prog_bar=True, logger=True, sync_dist=True)
                    # pl_module.log(f"{split}/ssim", input_vidtok_ssim, prog_bar=True, logger=True, sync_dist=True)
                    # pl_module.log(f"{split}/pca_psnr", input_vidtok_psnr, prog_bar=True, logger=True, sync_dist=True)
                    # pl_module.log(f"{split}/pca_ssim", input_vidtok_ssim, prog_bar=True, logger=True, sync_dist=True)

                # Only log single images for tensorboard/wandb on first batch
                if hasattr(pl_module.logger, 'experiment') and batch_idx == 0:
                    try:
                        pred_img = recons_rgb[0, :, 0, :, :].cpu()
                        target_img = inputs_rgb[0, :, 0, :, :].cpu()

                        if hasattr(pl_module.logger.experiment, 'add_image'):
                            pl_module.logger.experiment.add_image(
                                f"{split}/pca_reconstruction", pred_img, pl_module.global_step
                            )
                            pl_module.logger.experiment.add_image(
                                f"{split}/pca_target", target_img, pl_module.global_step
                            )
                        elif hasattr(pl_module.logger, 'log_image'):
                            pl_module.logger.log_image(
                                key=f"{split}/pca_reconstruction", 
                                images=[pred_img],
                                step=pl_module.global_step
                            )
                            pl_module.logger.log_image(
                                key=f"{split}/pca_target", 
                                images=[target_img], 
                                step=pl_module.global_step
                            )
                    except:
                        pass

                # Only visualize first 10 videos in the entire validation segment
                videos_in_batch = inputs.shape[0]
                videos_to_viz_from_batch = min(videos_in_batch, max(0, self.max_videos_to_visualize - self.videos_visualized))
                
                if videos_to_viz_from_batch > 0:
                    os.makedirs(pl_module.logger.save_dir, exist_ok=True)
                    
                    rgb_frames = batch['jpg'].permute(0, 2, 3, 4, 1).cpu().numpy()
                    inputs_viz = inputs_rgb.permute(0, 2, 3, 4, 1).cpu().numpy()
                    recons_viz = recons_rgb.permute(0, 2, 3, 4, 1).cpu().numpy()

                    if not self.use_4m:
                        if pl_module.use_features == "siglip2":
                            for i in range(videos_to_viz_from_batch):                
                                self.triple_visualize_rgb_features_pca(rgb_frames[i], inputs_viz[i], recons_viz[i], save_path=os.path.join(pl_module.logger.save_dir, f"{split}_vidtok_pca_{self.videos_visualized + i}.png"))
                                self.create_quad_comparison_video(inputs_viz[i], recons_viz[i], rgb_frames[i], output_path=os.path.join(pl_module.logger.save_dir, f"{split}_quad_{self.videos_visualized + i}.mp4"))
                        elif pl_module.use_features == "vjepa2":
                            for i in range(videos_to_viz_from_batch):
                                self.visualize_rgb_vjepa_features(rgb_frames[i], inputs_viz[i], recons_viz[i], 
                                        save_path=os.path.join(pl_module.logger.save_dir, f"{split}_rgb_pca_{i}.png"), 
                                        alignment_method='temporal_uniform')
                                self.create_quad_vjepa_comparison_video(rgb_frames[i], inputs_viz[i], recons_viz[i], output_path=os.path.join(pl_module.logger.save_dir, f"{split}_quad_{i}.mp4"))                
                    else:
                        for i in range(videos_to_viz_from_batch):
                            self.visualize_feature_channels(inputs_viz[i], recons_viz[i], save_path=os.path.join(pl_module.logger.save_dir, f"{split}_channels_{self.videos_visualized + i}.png"))
                            self.quad_visualize_features_pca(rgb_frames[i], inputs_viz[i], recons_viz[i], recons_4m_viz[i], save_path=os.path.join(pl_module.logger.save_dir, f"{split}_pca_{self.videos_visualized + i}.png"))    
                            #self.create_quad_comparison_video(inputs_viz[i], recons_viz[i], recons_4m_viz[i], rgb_frames[i], output_path=os.path.join(pl_module.logger.save_dir, f"{split}_quad_{self.videos_visualized + i}.mp4"), fps=4)
                    
                    self.videos_visualized += videos_to_viz_from_batch

            # Print batch metrics (reduced verbosity)
            if self.metrics and batch_idx % 50 == 0:  # Print every 50 batches instead of every batch
                print(f"Batch {batch_idx:3d} → VidTok PSNR: {input_vidtok_psnr:.3f} | SSIM: {input_vidtok_ssim:.3f}")

        except Exception as e:
            print(f"FeatureVideoLogger error: {e}")
            traceback.print_exc()
    
    def visualize_rgb_vjepa_features(self, rgb_frames, gt_vjepa_pca, recon_vjepa_pca, 
                                    save_path=None, alignment_method='vjepa_mapping'):
        """
        Visualize RGB frames, ground truth VJEPA features, and reconstructed VJEPA features
        Designed to work with the img_log function format.
        
        Args:
            rgb_frames: Original RGB frames [T, H, W, 3] (numpy array, already normalized)
            gt_vjepa_pca: Ground truth VJEPA features [T, H_f, W_f, 3] (numpy array, already PCA'd and normalized)
            recon_vjepa_pca: Reconstructed VJEPA features [T, H_f, W_f, 3] (numpy array, already PCA'd and normalized)
            save_path: Path to save the visualization
            alignment_method: How to align RGB frames with VJEPA frames
        """
        
        # Get shapes - input format matches img_log
        n_rgb_frames, H_rgb, W_rgb, _ = rgb_frames.shape  # [17, H, W, 3]
        n_vjepa_frames, H_vjepa, W_vjepa, _ = gt_vjepa_pca.shape  # [8, H_f, W_f, 3]
        
        # print(f"RGB frames: {rgb_frames.shape}, VJEPA features: {gt_vjepa_pca.shape}")
        
        # Get corresponding RGB frame indices
        rgb_frame_indices = self.get_rgb_frame_indices(n_rgb_frames, n_vjepa_frames, alignment_method)
        
        # Create visualization
        n_frames_to_show = min(n_vjepa_frames, 8)
        fig, axes = plt.subplots(3, n_frames_to_show, figsize=(2.5*n_frames_to_show, 7.5))
        
        # Handle single frame case
        if n_frames_to_show == 1:
            axes = axes.reshape(3, 1)
        
        for i in range(n_frames_to_show):
            # Row 1: RGB frames (corresponding to VJEPA temporal positions)
            rgb_idx = rgb_frame_indices[i]
            rgb_img = rgb_frames[rgb_idx]  # Already [H, W, 3] and normalized
            
            axes[0, i].imshow(rgb_img)
            axes[0, i].set_title(f'RGB Frame {rgb_idx}', fontsize=10)
            axes[0, i].axis('off')
            
            # Row 2: Ground Truth VJEPA Features (already PCA'd and normalized)
            gt_img = gt_vjepa_pca[i]  # Already [H_f, W_f, 3] and normalized
            axes[1, i].imshow(gt_img)
            axes[1, i].set_title(f'GT VJEPA {i}', fontsize=10)
            axes[1, i].axis('off')
            
            # Row 3: Reconstructed VJEPA Features (already PCA'd and normalized)
            recon_img = recon_vjepa_pca[i]  # Already [H_f, W_f, 3] and normalized
            axes[2, i].imshow(recon_img)
            axes[2, i].set_title(f'Recon VJEPA {i}', fontsize=10)
            axes[2, i].axis('off')
        
        # Add row labels
        axes[0, 0].set_ylabel('RGB Frames', rotation=0, size='large', labelpad=60)
        axes[1, 0].set_ylabel('GT VJEPA', rotation=0, size='large', labelpad=60)
        axes[2, 0].set_ylabel('Recon VJEPA', rotation=0, size='large', labelpad=60)
        
        # Add alignment info to title
        alignment_info = f" (RGB indices: {rgb_frame_indices})"
        plt.suptitle(f'RGB vs VJEPA Features Comparison{alignment_info}', fontsize=14)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"RGB-VJEPA visualization saved to {save_path}")
            plt.close(fig)  # Close to free memory
        
        return fig
    
    def create_quad_vjepa_comparison_video(self, rgb_frames, gt_vjepa_pca, recon_vjepa_pca, output_path,
                                     fourm_recon_pca=None, fps=4, alignment_method='temporal_uniform'):
        """Create quad-view video: original RGB | GT VJEPA features | VidTok reconstructed | 4M reconstructed (or black)
        
        Args:
            rgb_frames: Original RGB frames [T, H, W, 3] (numpy array, already normalized)
            gt_vjepa_pca: Ground truth VJEPA features [T, H_f, W_f, 3] (numpy array, already PCA'd and normalized)
            recon_vjepa_pca: VidTok reconstructed VJEPA features [T, H_f, W_f, 3] (numpy array, already PCA'd and normalized)
            output_path: Path to save the output video
            fourm_recon_pca: Optional 4M reconstructed VJEPA features. If None, shows black squares
            fps: Frames per second for output video
            alignment_method: How to align RGB frames with VJEPA frames ('vjepa_mapping', 'temporal_uniform', etc.)
        """
        
        # Handle different input shapes for PCA features
        if gt_vjepa_pca.ndim == 5:  # [batch, frames, height, width, channels]
            gt_vjepa_pca = gt_vjepa_pca[0]  # Take first batch
            recon_vjepa_pca = recon_vjepa_pca[0]
            if fourm_recon_pca is not None:
                fourm_recon_pca = fourm_recon_pca[0]
        elif gt_vjepa_pca.ndim == 4:  # [frames, height, width, channels]
            pass  # Already correct
        else:
            raise ValueError(f"Unexpected VJEPA PCA array dimensions: {gt_vjepa_pca.shape}")
        
        # Get shapes
        n_rgb_frames, H_rgb, W_rgb, _ = rgb_frames.shape  # [17, H, W, 3]
        n_vjepa_frames, H_vjepa, W_vjepa, c = gt_vjepa_pca.shape  # [8, H_f, W_f, 3]
        
        # Get corresponding RGB frame indices using the alignment method
        rgb_frame_indices = self.get_rgb_frame_indices(n_rgb_frames, n_vjepa_frames, alignment_method)
        
        # Create black placeholder for 4M if not provided
        if fourm_recon_pca is None:
            fourm_recon_pca = np.zeros_like(gt_vjepa_pca)
            has_fourm = False
        else:
            has_fourm = True
        
        # Ensure VJEPA features have 3 channels for visualization
        if c == 3:
            pass  # Already RGB
        elif c == 1:
            # Convert grayscale to RGB
            gt_vjepa_pca = np.repeat(gt_vjepa_pca, 3, axis=-1)
            recon_vjepa_pca = np.repeat(recon_vjepa_pca, 3, axis=-1)
            fourm_recon_pca = np.repeat(fourm_recon_pca, 3, axis=-1)
        else:
            # Take first 3 channels if more than 3
            gt_vjepa_pca = gt_vjepa_pca[..., :3]
            recon_vjepa_pca = recon_vjepa_pca[..., :3]
            fourm_recon_pca = fourm_recon_pca[..., :3]
        
        # Normalize to [0, 255] and convert to uint8
        gt_vjepa_uint8 = (gt_vjepa_pca * 255).astype(np.uint8)
        recon_vjepa_uint8 = (recon_vjepa_pca * 255).astype(np.uint8)
        
        # Handle 4M features - either normalize or keep as black
        if has_fourm:
            fourm_recon_uint8 = (fourm_recon_pca * 255).astype(np.uint8)
        else:
            # Keep as black (already zeros)
            fourm_recon_uint8 = fourm_recon_pca.astype(np.uint8)
        
        # Prepare video tensor for output
        # Layout: 2x2 grid
        # [Original RGB] [GT VJEPA]
        # [VidTok VJEPA] [4M VJEPA or Black]
        
        video_tensor_list = []
        
        for i in range(n_vjepa_frames):
            # Get corresponding RGB frame using the alignment indices
            rgb_idx = rgb_frame_indices[i]
            rgb_frame = rgb_frames[rgb_idx]
            
            # Convert RGB frame to uint8 if needed
            if rgb_frame.dtype != np.uint8:
                if rgb_frame.max() <= 1.0:
                    rgb_frame = (rgb_frame * 255).astype(np.uint8)
                else:
                    rgb_frame = rgb_frame.astype(np.uint8)
            
            # Resize VJEPA features to match RGB frame size for better visibility
            target_size = (W_rgb, H_rgb)  # (width, height) for cv2.resize
            
            gt_vjepa_resized = cv2.resize(gt_vjepa_uint8[i], target_size)
            recon_vjepa_resized = cv2.resize(recon_vjepa_uint8[i], target_size)
            fourm_vjepa_resized = cv2.resize(fourm_recon_uint8[i], target_size)
            
            # Add text labels
            rgb_frame_labeled = rgb_frame.copy()
            gt_vjepa_labeled = gt_vjepa_resized.copy()
            recon_vjepa_labeled = recon_vjepa_resized.copy()
            fourm_vjepa_labeled = fourm_vjepa_resized.copy()
            
            cv2.putText(rgb_frame_labeled, f"RGB Frame {rgb_idx}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(gt_vjepa_labeled, "GT VJEPA", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(recon_vjepa_labeled, "VidTok VJEPA", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Only add 4M label if we have actual 4M data
            if has_fourm:
                cv2.putText(fourm_vjepa_labeled, "4M VJEPA", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            # If no 4M data, leave the black square unlabeled
            
            # Create 2x2 grid
            top_row = np.hstack([rgb_frame_labeled, gt_vjepa_labeled])     # [H, 2*W, 3]
            bottom_row = np.hstack([recon_vjepa_labeled, fourm_vjepa_labeled])  # [H, 2*W, 3]
            combined_frame = np.vstack([top_row, bottom_row])                # [2*H, 2*W, 3]
            
            # Convert to tensor format: [C, H, W] and RGB to RGB (no conversion needed)
            frame_tensor = torch.from_numpy(combined_frame).permute(2, 0, 1).float()
            video_tensor_list.append(frame_tensor)
        
        # Stack into video tensor
        video_tensor = torch.stack(video_tensor_list, dim=0)
        video_tensor = video_tensor.permute(0, 2, 3, 1)
        
        # Ensure values are in [0, 255] range for uint8
        video_tensor = video_tensor.clamp(0, 255).byte()

        video_np = video_tensor.numpy()
        imageio.mimwrite(output_path, video_np, fps=fps, codec='libx264', format='ffmpeg')
        
        if has_fourm:
            print(f"Quad VJEPA comparison video saved to {output_path}")
        else:
            print(f"Triple VJEPA comparison video (with blank 4M) saved to {output_path}")
        
        print(f"RGB frame alignment: {rgb_frame_indices} (method: {alignment_method})")
        
        return output_path

    def get_rgb_frame_indices(self, n_rgb_frames, n_vjepa_frames, method='vjepa_mapping'):
        """
        Get RGB frame indices that correspond to VJEPA frames
        
        Args:
            n_rgb_frames: Number of RGB frames (typically 17)
            n_vjepa_frames: Number of VJEPA frames (typically 8)
            method: Alignment method
        
        Returns:
            List of RGB frame indices to display
        """
        
        if method == 'vjepa_mapping':
            # Simulate VJEPA2's 2x temporal downsampling
            # For 17→8: [0, 2, 4, 6, 8, 10, 12, 14] (skip last frame to fit 8)
            if n_rgb_frames == 17 and n_vjepa_frames == 8:
                return [0, 2, 4, 6, 8, 10, 12, 14]
            else:
                # General case: every 2nd frame
                step = max(1, n_rgb_frames // n_vjepa_frames)
                indices = [min(i * step, n_rgb_frames - 1) for i in range(n_vjepa_frames)]
                return indices
        
        elif method == 'temporal_uniform':
            # Evenly spaced frames across the entire video
            indices = np.linspace(0, n_rgb_frames - 1, n_vjepa_frames).astype(int)
            return indices.tolist()
        
        elif method == 'center_focused':
            # More frames from center of video
            start = max(0, (n_rgb_frames - n_vjepa_frames * 2) // 2)
            indices = [start + i * 2 for i in range(n_vjepa_frames)]
            indices = [min(max(idx, 0), n_rgb_frames - 1) for idx in indices]
            return indices
        
        else:
            # Default: temporal_uniform
            indices = np.linspace(0, n_rgb_frames - 1, n_vjepa_frames).astype(int)
            return indices.tolist()

    def visualize_feature_channels(self, original, reconstructed, save_path=None):
        """Visualize specific feature channels"""
        original, reconstructed = torch.from_numpy(original), torch.from_numpy(reconstructed)
        if original.dim() == 5:
            original = original[0]
            reconstructed = reconstructed[0]
        n_frames, d, h, w = original.shape
        
        # Select some channels to visualize
        channels_to_show = [0, d//4, d//2, 3*d//4, d-1]
        n_channels = len(channels_to_show)
        
        fig, axes = plt.subplots(2, n_channels, figsize=(2*n_channels, 4))
        
        # Handle single channel case
        if n_channels == 1:
            axes = axes.reshape(2, 1)
        
        # Show first frame for selected channels
        frame_idx = 0
        for i, ch in enumerate(channels_to_show):
            if ch < d:
                # Original channel
                orig_ch = original[frame_idx, ch].cpu().numpy()
                im1 = axes[0, i].imshow(orig_ch, cmap='viridis')
                axes[0, i].set_title(f'Orig Ch {ch}')
                axes[0, i].axis('off')
                plt.colorbar(im1, ax=axes[0, i])
                
                # Reconstructed channel
                recon_ch = reconstructed[frame_idx, ch].cpu().numpy()
                im2 = axes[1, i].imshow(recon_ch, cmap='viridis')
                axes[1, i].set_title(f'Recon Ch {ch}')
                axes[1, i].axis('off')
                plt.colorbar(im2, ax=axes[1, i])
        
        plt.suptitle(f'Feature Channels Comparison (Frame {frame_idx})', fontsize=14)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Channel visualization saved to {save_path}")
        
        return fig

    def visualize_features_pca(self, orig_pca, recon_pca, save_path=None):
        """Visualize features using PCA projection"""
        if orig_pca.ndim == 5:
            orig_pca = orig_pca[0]
            recon_pca = recon_pca[0]
        n_frames, d, h, w = orig_pca.shape
        
        # Create visualization
        n_frames_to_show = min(n_frames, 8)
        fig, axes = plt.subplots(2, n_frames_to_show, figsize=(2*n_frames_to_show, 4))
        
        # Handle single frame case
        if n_frames_to_show == 1:
            axes = axes.reshape(2, 1)
        
        for i in range(n_frames_to_show):
            # Original PCA
            axes[0, i].imshow(orig_pca[i])
            axes[0, i].set_title(f'Original Frame {i}')
            axes[0, i].axis('off')
            
            # Reconstructed PCA
            axes[1, i].imshow(recon_pca[i])
            axes[1, i].set_title(f'Reconstructed Frame {i}')
            axes[1, i].axis('off')
        
        plt.suptitle('CLIP Features Visualization (PCA)', fontsize=14)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"PCA visualization saved to {save_path}")
        
        return fig, (orig_pca, recon_pca)

    def triple_visualize_features_pca(self, orig_pca, vidtok_recon_pca, fourm_recon_pca, save_path=None):
        """Visualize features using PCA projection for original, VidTok, and 4M reconstructions"""
        if orig_pca.ndim == 5:
            orig_pca = orig_pca[0]
            vidtok_recon_pca = vidtok_recon_pca[0]
            fourm_recon_pca = fourm_recon_pca[0]
        
        n_frames, d, h, w = orig_pca.shape
        
        # Create visualization
        n_frames_to_show = min(n_frames, 8)
        fig, axes = plt.subplots(3, n_frames_to_show, figsize=(2*n_frames_to_show, 6))
        
        # Handle single frame case
        if n_frames_to_show == 1:
            axes = axes.reshape(3, 1)
        
        for i in range(n_frames_to_show):
            # Original PCA
            axes[0, i].imshow(orig_pca[i])
            axes[0, i].set_title(f'Original Frame {i}')
            axes[0, i].axis('off')
            
            # VidTok Reconstructed PCA
            axes[1, i].imshow(vidtok_recon_pca[i])
            axes[1, i].set_title(f'VidTok Recon Frame {i}')
            axes[1, i].axis('off')
            
            # 4M Reconstructed PCA
            axes[2, i].imshow(fourm_recon_pca[i])
            axes[2, i].set_title(f'4M Recon Frame {i}')
            axes[2, i].axis('off')
        
        # Add row labels
        axes[0, 0].set_ylabel('Original', rotation=0, size='large', labelpad=40)
        axes[1, 0].set_ylabel('VidTok', rotation=0, size='large', labelpad=40)
        axes[2, 0].set_ylabel('4M', rotation=0, size='large', labelpad=40)
        
        plt.suptitle('Features Visualization (PCA Comparison)', fontsize=14)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"PCA visualization saved to {save_path}")
        
        return fig, (orig_pca, vidtok_recon_pca, fourm_recon_pca)
    
    def triple_visualize_rgb_features_pca(self, rgb_frames, orig_pca, vidtok_recon_pca, save_path=None):
        """Visualize RGB frames and features using PCA projection"""
        # Handle batch dimensions
        if rgb_frames.ndim == 5:
            rgb_frames = rgb_frames[0]  # [T, C, H, W]
        if orig_pca.ndim == 5:
            orig_pca = orig_pca[0]
            vidtok_recon_pca = vidtok_recon_pca[0]
        
        n_frames, d, h, w = orig_pca.shape
        
        # Convert RGB frames to numpy if tensor
        if torch.is_tensor(rgb_frames):
            # Assuming rgb_frames is [T, C, H, W] and normalized
            rgb_numpy = rgb_frames.permute(0, 2, 3, 1).cpu().numpy()  # [T, H, W, C]
            # If normalized to [-1, 1] or [0, 1], convert to [0, 1]
            if rgb_numpy.min() < 0:
                rgb_numpy = (rgb_numpy + 1) / 2  # [-1, 1] -> [0, 1]
            rgb_numpy = np.clip(rgb_numpy, 0, 1)
        else:
            rgb_numpy = rgb_frames
            # Ensure [0, 1] range
            if rgb_numpy.max() > 1:
                rgb_numpy = rgb_numpy / 255.0
        
        # Create visualization
        n_frames_to_show = min(n_frames, 8)
        fig, axes = plt.subplots(3, n_frames_to_show, figsize=(2*n_frames_to_show, 8))
        
        # Handle single frame case
        if n_frames_to_show == 1:
            axes = axes.reshape(3, 1)

        for i in range(n_frames_to_show):
            # Original RGB frames (top row)
            axes[0, i].imshow(rgb_numpy[i])
            axes[0, i].set_title(f'RGB Frame {i}')
            axes[0, i].axis('off')
            
            # Original PCA (second row)
            axes[1, i].imshow(orig_pca[i])
            axes[1, i].set_title(f'GT Feature Frame {i}')
            axes[1, i].axis('off')
            
            # VidTok Reconstructed PCA (third row)
            axes[2, i].imshow(vidtok_recon_pca[i])
            axes[2, i].set_title(f'VidTok Recon Frame {i}')
            axes[2, i].axis('off')
        
        # Add row labels on the left
        axes[0, 0].set_ylabel('Original RGB', rotation=0, size='large', labelpad=60)
        axes[1, 0].set_ylabel('GT Feature', rotation=0, size='large', labelpad=60)
        axes[2, 0].set_ylabel('VidTok', rotation=0, size='large', labelpad=60)
        
        plt.suptitle('RGB + Feature Features Visualization (PCA Comparison)', fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"RGB + PCA visualization saved to {save_path}")
        
        return fig, (rgb_numpy, orig_pca, vidtok_recon_pca)

    def quad_visualize_features_pca(self, rgb_frames, orig_pca, vidtok_recon_pca, fourm_recon_pca, save_path=None):
        """Visualize RGB frames and features using PCA projection"""
        # Handle batch dimensions
        if rgb_frames.ndim == 5:
            rgb_frames = rgb_frames[0]  # [T, C, H, W]
        if orig_pca.ndim == 5:
            orig_pca = orig_pca[0]
            vidtok_recon_pca = vidtok_recon_pca[0]
            fourm_recon_pca = fourm_recon_pca[0]
        
        n_frames, d, h, w = orig_pca.shape
        
        # Convert RGB frames to numpy if tensor
        if torch.is_tensor(rgb_frames):
            # Assuming rgb_frames is [T, C, H, W] and normalized
            rgb_numpy = rgb_frames.permute(0, 2, 3, 1).cpu().numpy()  # [T, H, W, C]
            # If normalized to [-1, 1] or [0, 1], convert to [0, 1]
            if rgb_numpy.min() < 0:
                rgb_numpy = (rgb_numpy + 1) / 2  # [-1, 1] -> [0, 1]
            rgb_numpy = np.clip(rgb_numpy, 0, 1)
        else:
            rgb_numpy = rgb_frames
            # Ensure [0, 1] range
            if rgb_numpy.max() > 1:
                rgb_numpy = rgb_numpy / 255.0
        
        # Create visualization
        n_frames_to_show = min(n_frames, 8)
        fig, axes = plt.subplots(4, n_frames_to_show, figsize=(2*n_frames_to_show, 8))
        
        # Handle single frame case
        if n_frames_to_show == 1:
            axes = axes.reshape(4, 1)
        
        for i in range(n_frames_to_show):
            # Original RGB frames (top row)
            axes[0, i].imshow(rgb_numpy[i])
            axes[0, i].set_title(f'RGB Frame {i}')
            axes[0, i].axis('off')
            
            # Original PCA (second row)
            axes[1, i].imshow(orig_pca[i])
            axes[1, i].set_title(f'GT Feature Frame {i}')
            axes[1, i].axis('off')
            
            # VidTok Reconstructed PCA (third row)
            axes[2, i].imshow(vidtok_recon_pca[i])
            axes[2, i].set_title(f'VidTok Recon Frame {i}')
            axes[2, i].axis('off')
            
            # 4M Reconstructed PCA (bottom row)
            axes[3, i].imshow(fourm_recon_pca[i])
            axes[3, i].set_title(f'4M Recon Frame {i}')
            axes[3, i].axis('off')
        
        # Add row labels on the left
        axes[0, 0].set_ylabel('Original RGB', rotation=0, size='large', labelpad=60)
        axes[1, 0].set_ylabel('GT Feature', rotation=0, size='large', labelpad=60)
        axes[2, 0].set_ylabel('VidTok', rotation=0, size='large', labelpad=60)
        axes[3, 0].set_ylabel('4M', rotation=0, size='large', labelpad=60)
        
        plt.suptitle('RGB + Feature Features Visualization (PCA Comparison)', fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"RGB + PCA visualization saved to {save_path}")
        
        return fig, (rgb_numpy, orig_pca, vidtok_recon_pca, fourm_recon_pca)


    def reconstruct_features_from_tokens(self, inputs, modality="CLIP-B16"):
        """Reconstruct CLIP features from discrete tokens"""
        device = inputs.device
        if modality == "CLIP-B16":
            tokenizer_path = self.download_clip_tokenizer()
        elif modality == "DINOv2-B14":
            tokenizer_path = self.download_dino_tokenizer()
        ckpt, config = load_safetensors(tokenizer_path)
        tokenizer = VQVAE(config=config)
        tokenizer.load_state_dict(ckpt)
        tokenizer = tokenizer.to(device).eval()
        codebook_size = config.get('codebook_size', 8192)
        #print(f"Loaded tokenizer with codebook size: {codebook_size}")

        with torch.no_grad():
            #print(inputs.shape)
            tokens = tokenizer.tokenize(inputs)
            if tokens.size(-1) == 1:  # For global embedding tokens, squeeze last dimension
                tokens = tokens.squeeze(2)
            tokens = rearrange(tokens, "b h w -> b (h w)")
            tokens = tokens.detach().cpu().numpy().astype(np.int16)

            # tokens = rearrange(tokens, '(b n t) d -> b n t d', 
            #         b=inputs.shape[0], n=1, t=17)
            # Convert tokens to tensor
            if isinstance(tokens, np.ndarray):
                tokens = torch.from_numpy(tokens).long().to(device)
            
            #print(f"Input tokens shape: {tokens.shape}")
            
            # Handle different token shapes
            if tokens.dim() == 3:  # [n_crops, n_frames, spatial_tokens] 
                #print("Detected 3D tokens: [crops, frames, spatial_tokens]")
                # Take first crop for now - you could extend this to handle multiple crops
                tokens = tokens[0]  # [n_frames, spatial_tokens]
                #print(f"Using first crop, shape: {tokens.shape}")
            
            if tokens.dim() == 2:  # [n_frames, spatial_tokens]
                # Assume 14x14 spatial grid for CLIP-B16
                spatial_dim = int(np.sqrt(tokens.shape[1]))
                if spatial_dim ** 2 == tokens.shape[1]:
                    tokens = tokens.reshape(tokens.shape[0], spatial_dim, spatial_dim)
                    #print(f"Reshaped to spatial format: {tokens.shape}")
                else:
                    raise ValueError(f"Cannot reshape tokens to spatial grid. Shape: {tokens.shape}")
            elif tokens.dim() == 3:  # [n_frames, height, width]
                pass
            else:
                raise ValueError(f"Unexpected token dimensions: {tokens.shape}")
            
            # Reconstruct features using 4M tokenizer
            reconstructed_features = tokenizer.decode_tokens(tokens)
            #print(f"Reconstructed features shape: {reconstructed_features.shape}")
            
            # Add batch dimension if missing to match input format
            # if reconstructed_features.dim() == 4:  # [frames, channels, height, width]
            #     reconstructed_features = reconstructed_features.unsqueeze(0)  # [1, frames, channels, height, width]
            #     print(f"Added batch dimension: {reconstructed_features.shape}")

        #print(f"Rec features: {reconstructed_features.max(), reconstructed_features.min()}")    
        return reconstructed_features

    def download_clip_tokenizer(self):
        """Download the CLIP tokenizer if not available locally"""
        url = "https://huggingface.co/EPFL-VILAB/4M_tokenizers_CLIP-B16_8k_224-448/resolve/main/model.safetensors"
        local_path = "./clip_tokenizer.safetensors"
        
        if not os.path.exists(local_path):
            print("Downloading 4M CLIP tokenizer...")
            response = requests.get(url)
            response.raise_for_status()
            with open(local_path, 'wb') as f:
                f.write(response.content)
        
        return local_path

    def download_dino_tokenizer(self):
        """Download the DINO tokenizer if not available locally"""
        url = "https://huggingface.co/EPFL-VILAB/4M_tokenizers_DINOv2-B14_8k_224-448/resolve/main/model.safetensors"
        local_path = "./dino_tokenizer.safetensors"
        
        if not os.path.exists(local_path):
            print("Downloading 4M DINO tokenizer...")
            response = requests.get(url)
            response.raise_for_status()
            with open(local_path, 'wb') as f:
                f.write(response.content)
        
        return local_path

    def create_quad_comparison_video(self, orig_pca, vidtok_recon_pca, video_frames, output_path, 
                                    fourm_recon_pca=None, fps=4):
        """Create quad-view video: original video | original features | VidTok reconstructed | 4M reconstructed (or black)
        
        Args:
            orig_pca: Original PCA features
            vidtok_recon_pca: VidTok reconstructed PCA features  
            video_frames: Original video frames
            output_path: Path to save the output video
            fourm_recon_pca: Optional 4M reconstructed PCA features. If None, shows black squares
            fps: Frames per second for output video
        """
        
        # Handle different input shapes for PCA features
        if orig_pca.ndim == 5:  # [batch, frames, height, width, channels]
            orig_pca = orig_pca[0]  # Take first batch
            vidtok_recon_pca = vidtok_recon_pca[0]
            if fourm_recon_pca is not None:
                fourm_recon_pca = fourm_recon_pca[0]
        elif orig_pca.ndim == 4:  # [frames, height, width, channels]
            pass  # Already correct
        else:
            raise ValueError(f"Unexpected PCA array dimensions: {orig_pca.shape}")
            
        n_frames, h, w, c = orig_pca.shape
        
        # Create black placeholder for 4M if not provided
        if fourm_recon_pca is None:
            fourm_recon_pca = np.zeros_like(orig_pca)
            has_fourm = False
        else:
            has_fourm = True
        
        # Ensure CLIP features have 3 channels for visualization
        if c == 3:
            pass  # Already RGB
        elif c == 1:
            # Convert grayscale to RGB
            orig_pca = np.repeat(orig_pca, 3, axis=-1)
            vidtok_recon_pca = np.repeat(vidtok_recon_pca, 3, axis=-1)
            fourm_recon_pca = np.repeat(fourm_recon_pca, 3, axis=-1)
        else:
            # Take first 3 channels if more than 3
            orig_pca = orig_pca[..., :3]
            vidtok_recon_pca = vidtok_recon_pca[..., :3]
            fourm_recon_pca = fourm_recon_pca[..., :3]
        
        # Normalize PCA features to [0, 1] and convert to uint8
        video_frames = (video_frames * 255).astype(np.uint8)
        orig_pca_uint8 = (orig_pca * 255).astype(np.uint8)
        vidtok_recon_uint8 = (vidtok_recon_pca * 255).astype(np.uint8)
        
        # Handle 4M features - either normalize or keep as black
        if has_fourm:
            fourm_recon_uint8 = (fourm_recon_pca * 255).astype(np.uint8)
        else:
            # Keep as black (already zeros)
            fourm_recon_uint8 = fourm_recon_pca.astype(np.uint8)
        
        # Prepare video tensor for torchvision
        # Layout: 2x2 grid
        # [Original RGB] [GT CLIP]
        # [VidTok CLIP] [4M CLIP or Black]
        
        video_tensor_list = []
        
        for i in range(n_frames):
            # Original RGB frame [224, 224, 3]
            orig_frame = video_frames[i]
            
            # Resize CLIP features from 14x14 to 224x224 for better visibility
            orig_clip_resized = cv2.resize(orig_pca_uint8[i], (224, 224))
            vidtok_clip_resized = cv2.resize(vidtok_recon_uint8[i], (224, 224))
            fourm_clip_resized = cv2.resize(fourm_recon_uint8[i], (224, 224))
            
            # Add text labels
            orig_frame_labeled = orig_frame.copy()
            orig_clip_labeled = orig_clip_resized.copy()
            vidtok_clip_labeled = vidtok_clip_resized.copy()
            fourm_clip_labeled = fourm_clip_resized.copy()
            
            cv2.putText(orig_frame_labeled, "Original RGB", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(orig_clip_labeled, "GT Features", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(vidtok_clip_labeled, "VidTok", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Only add 4M label if we have actual 4M data
            if has_fourm:
                cv2.putText(fourm_clip_labeled, "4M", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            # If no 4M data, leave the black square unlabeled
            
            # Create 2x2 grid
            top_row = np.hstack([orig_frame_labeled, orig_clip_labeled])     # [224, 448, 3]
            bottom_row = np.hstack([vidtok_clip_labeled, fourm_clip_labeled])  # [224, 448, 3]
            combined_frame = np.vstack([top_row, bottom_row])                # [448, 448, 3]
            
            # Convert to tensor format: [C, H, W] and RGB to RGB (no conversion needed)
            frame_tensor = torch.from_numpy(combined_frame).permute(2, 0, 1).float()
            video_tensor_list.append(frame_tensor)
        
        # Stack into video tensor
        video_tensor = torch.stack(video_tensor_list, dim=0)
        video_tensor = video_tensor.permute(0, 2, 3, 1)
        
        # Ensure values are in [0, 255] range for uint8
        video_tensor = video_tensor.clamp(0, 255).byte()

        video_np = video_tensor.numpy()
        imageio.mimwrite(output_path, video_np, fps=fps, codec='libx264', format='ffmpeg')
        
        # Save video using torchvision
        #io.write_video(output_path, video_tensor, fps=fps, video_codec='libx264')
        
        if has_fourm:
            print(f"Quad comparison video saved to {output_path}")
        else:
            print(f"Triple comparison video (with blank 4M) saved to {output_path}")
        
        return output_path