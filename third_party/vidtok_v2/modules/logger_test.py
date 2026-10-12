import os
import numpy as np
import einops
import imageio
from typing import Union
from matplotlib import pyplot as plt
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True  # UnidentifiedImageError: https://github.com/python-pillow/Pillow/issues/5631
from pathlib import Path
import traceback

import torch
import torchvision
import wandb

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

import matplotlib.patches as mpatches
import cv2
from matplotlib.colors import ListedColormap
from typing import List, Tuple, Optional, Dict
import seaborn as sns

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
                psnr = compute_psnr(normalize_zero_one(recons_frames), normalize_zero_one(inputs_frames))
                ssim = compute_ssim(normalize_zero_one(recons_frames), normalize_zero_one(inputs_frames))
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
            traceback.print_exc()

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
from torchvision.transforms import v2
import torchvision.transforms as T
import torchvision.io as io
import json
import glob

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from fourm.vq.vqvae import VQVAE
from fourm.utils import load_safetensors
from fourm.data import CenterCropImageAugmenter, RandomCropImageAugmenter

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
        self.use_4m = use_4m
        self.metrics = metrics
        self.zero_one_metrics = zero_one_metrics
        self.check_token_count = check_token_count

    def log_img(self, pl_module, batch, batch_idx, split="train", **kwargs):
        """Direct metric computation without hijacking forward"""
        if self.disabled or split != "val":
            return

        try:
            self.norm = pl_module.normalize

            vid = batch['jpg']
            print(f"mean: {vid.mean():.3f}, std: {vid.std():.3f}, min: {vid.min():.3f}, max: {vid.max():.3f}")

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

            vid = inputs
            print(f"input features mean: {vid.mean():.3f}, std: {vid.std():.3f}, min: {vid.min():.3f}, max: {vid.max():.3f}")
            vid = inputs_4m
            print(f"input 4M features mean: {vid.mean():.3f}, std: {vid.std():.3f}, min: {vid.min():.3f}, max: {vid.max():.3f}")

            with torch.no_grad():
                outputs = pl_module(inputs)
                if isinstance(outputs, tuple) and len(outputs) >= 2:
                    reconstructions = outputs[1]
                    vid = reconstructions
                    print(f"output features mean: {vid.mean():.3f}, std: {vid.std():.3f}, min: {vid.min():.3f}, max: {vid.max():.3f}")
                    print(f"saved output features mean: {vid.mean():.3f}, std: {vid.std():.3f}, min: {vid.min():.3f}, max: {vid.max():.3f}")

                    # print(reconstructions[1].mean())
                    # print(reconstructions[2].mean())
                    # print(reconstructions[0, 0, :, :, :])
                    # print(reconstructions[1, 0, :, :, :])
                    # print(reconstructions[2, 0, :, :, :])
                else:
                    reconstructions = outputs

                if self.check_token_count:
                    z = pl_module.encode(inputs)
                    print(f"latent shape: {z[0].shape}")
                    print(f"latent size: {np.prod(z[0].shape)}")

                # # vidtok_v2 expects the tokens as follows: B, C, T, H, W
                # latents, reconstruction, reg_log = model(sub_batch)
                # B, C, t, H, W = latents.shape
                # token_indices = reg_log['indices']  # B, T, H, W
                # if token_indices.size(-1) == 1:  # For the global embedding tokens, squeeze the last dimension
                #     token_indices = token_indices.squeeze(2)
                # # flatten the tokens
                # tokens = rearrange(token_indices, "b t h w -> b (t h w)")
                # tokens = tokens.detach().cpu().numpy().astype(np.int16) #TODO: add back

                inputs_rgb = convert_feature_to_rgb(inputs)
                recons_rgb = convert_feature_to_rgb(reconstructions)
                B, C, T, H, W = inputs.shape

                if self.use_4m:
                    recons_4m = []
                    inputs_4m = inputs_4m.permute(0, 2, 1, 3, 4)
                    for i in range(inputs.shape[0]):
                        recons_4m.append(self.reconstruct_features_from_tokens(inputs_4m[i], modality = pl_module.use_features).cpu())

                    recons_4m = torch.from_numpy(np.array(recons_4m)).to(inputs.device)
                    vid = recons_4m
                    print(f"output 4M mean: {vid.mean():.3f}, std: {vid.std():.3f}, min: {vid.min():.3f}, max: {vid.max():.3f}")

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

                    if self.use_4m:
                        input_4m_psnr = compute_psnr(recons_4m_frames, inputs_frames)
                        input_4m_ssim = compute_ssim(recons_4m_frames, inputs_frames)
                        input_4m_pca_psnr = compute_psnr(recons_4m_rgb_frames, inputs_rgb_frames)
                        input_4m_pca_ssim = compute_ssim(recons_4m_rgb_frames, inputs_rgb_frames)
                        input_4m_cos_sim = compute_cos_sim(inputs_frames, recons_4m_frames)
                        input_4m_l1 = compute_l1(inputs_frames, recons_4m_frames)

                    pl_module.log(f"{split}/psnr", input_vidtok_psnr, prog_bar=True, logger=True, sync_dist=True)
                    pl_module.log(f"{split}/ssim", input_vidtok_ssim, prog_bar=True, logger=True, sync_dist=True)
                    pl_module.log(f"{split}/pca_psnr", input_vidtok_psnr, prog_bar=True, logger=True, sync_dist=True)
                    pl_module.log(f"{split}/pca_ssim", input_vidtok_ssim, prog_bar=True, logger=True, sync_dist=True)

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

                num_to_viz = min(5, inputs.shape[0])
                rgb_frames = batch['jpg'].permute(0, 2, 3, 4, 1).cpu().numpy()
                inputs_viz = inputs_rgb.permute(0, 2, 3, 4, 1).cpu().numpy()
                recons_viz = recons_rgb.permute(0, 2, 3, 4, 1).cpu().numpy()

                if not self.use_4m:
                    for i in range(num_to_viz):                
                        self.visualize_features_pca(inputs_viz[i], recons_viz[i], save_path=os.path.join(pl_module.logger.save_dir, f"{split}_vidtok_pca_{i}.png"))
                else:
                    for i in range(num_to_viz):
                        self.visualize_feature_channels(inputs_viz[i], recons_viz[i], save_path=os.path.join(pl_module.logger.save_dir, f"{split}_channels_{i}.png"))
                        self.quad_visualize_features_pca(rgb_frames[i], inputs_viz[i], recons_viz[i], recons_4m_viz[i], save_path=os.path.join(pl_module.logger.save_dir, f"{split}_pca_{i}.png"))    
                        self.create_quad_comparison_video(inputs_viz[i], recons_viz[i], recons_4m_viz[i], rgb_frames[i], output_path=os.path.join(pl_module.logger.save_dir, f"{split}_quad_{i}.mp4"), fps=4)

            if self.metrics:
                print(f"VidTok → PSNR: {input_vidtok_psnr:.3f} | SSIM: {input_vidtok_ssim:.3f} | Cos: {input_vidtok_cos_sim:.3f} | L1: {input_vidtok_l1:.3f}")

                if self.use_4m:
                    print(f"4M     → PSNR: {input_4m_psnr:.3f} | SSIM: {input_4m_ssim:.3f} | Cos: {input_4m_cos_sim:.3f} | L1: {input_4m_l1:.3f}")
                    print(f"Diff   → PSNR: {input_vidtok_psnr - input_4m_psnr:+.3f} | SSIM: {input_vidtok_ssim - input_4m_ssim:+.3f} | Cos: {input_vidtok_cos_sim - input_4m_cos_sim:+.3f} | L1: {input_vidtok_l1 - input_4m_l1:+.3f}")

        except Exception as e:
            print(f"FeatureVideoLogger error: {e}")
            traceback.print_exc()

        torch.save({
            'model_state_dict': pl_module.state_dict()
        }, 'direct_model.pth')     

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
        
        plt.suptitle('Features Visualization (PCA)', fontsize=14)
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
        
        plt.suptitle('RGB + CLIP Features Visualization (PCA Comparison)', fontsize=16)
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
            cv2.putText(orig_clip_labeled, "GT Features", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(vidtok_clip_labeled, "VidTok", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(fourm_clip_labeled, "4M", (10, 30), 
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

        video_np = video_tensor.numpy()
        imageio.mimwrite(output_path, video_np, fps=fps, codec='libx264', format='ffmpeg')
        
        # Save video using torchvision
        #io.write_video(output_path, video_tensor, fps=fps, video_codec='libx264')
        
        print(f"Quad comparison video saved to {output_path}")
        
        return output_path     

class LongValFeatureLogger(ImageVideoLogger):
    def __init__(self, use_4m=True, metrics=True, zero_one_metrics=True, check_token_count=True, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.total_plots = 0
        self.use_4m = use_4m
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
                        for i in range(videos_to_viz_from_batch):                
                            self.visualize_features_pca(inputs_viz[i], recons_viz[i], save_path=os.path.join(pl_module.logger.save_dir, f"{split}_vidtok_pca_{self.videos_visualized + i}.png"))
                    else:
                        for i in range(videos_to_viz_from_batch):
                            self.visualize_feature_channels(inputs_viz[i], recons_viz[i], save_path=os.path.join(pl_module.logger.save_dir, f"{split}_channels_{self.videos_visualized + i}.png"))
                            self.quad_visualize_features_pca(rgb_frames[i], inputs_viz[i], recons_viz[i], recons_4m_viz[i], save_path=os.path.join(pl_module.logger.save_dir, f"{split}_pca_{self.videos_visualized + i}.png"))    
                            self.create_quad_comparison_video(inputs_viz[i], recons_viz[i], recons_4m_viz[i], rgb_frames[i], output_path=os.path.join(pl_module.logger.save_dir, f"{split}_quad_{self.videos_visualized + i}.mp4"), fps=4)
                    
                    self.videos_visualized += videos_to_viz_from_batch

            # Print batch metrics (reduced verbosity)
            if self.metrics and batch_idx % 50 == 0:  # Print every 50 batches instead of every batch
                print(f"Batch {batch_idx:3d} → VidTok PSNR: {input_vidtok_psnr:.3f} | SSIM: {input_vidtok_ssim:.3f}")

        except Exception as e:
            print(f"FeatureVideoLogger error: {e}")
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

    def create_quad_comparison_video(self, orig_pca, vidtok_recon_pca, fourm_recon_pca, video_frames, output_path, fps=4):
        """Create quad-view video: original video | original features | VidTok reconstructed | 4M reconstructed"""
        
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
            cv2.putText(orig_clip_labeled, "GT Features", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(vidtok_clip_labeled, "VidTok", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(fourm_clip_labeled, "4M", (10, 30), 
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

        video_np = video_tensor.numpy()
        imageio.mimwrite(output_path, video_np, fps=fps, codec='libx264', format='ffmpeg')
        
        # Save video using torchvision
        #io.write_video(output_path, video_tensor, fps=fps, video_codec='libx264')
        
        print(f"Quad comparison video saved to {output_path}")
        
        return output_path  

class ValSegformerLogger(ImageVideoLogger):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.total_plots = 0

    def log_img(self, pl_module, batch, batch_idx, split="train", **kwargs):
        """Direct metric computation without hijacking forward"""

        if self.disabled or split != "val":
            return

        use_4m = False
        metrics = True
        norm = pl_module.normalize
            
        try:
            # Get features
            if pl_module.use_features == "segformer":
                inputs = pl_module.extract_segformer_features(batch['jpg'], norm=norm)  # [B, 1, T, H, W]
                inputs_4m = pl_module.extract_segformer_features(batch['jpg'], norm=False) # [B, 1, T, H, W]
            else:
                inputs = batch['jpg']  # [B, C, T, H, W]
                inputs_4m = batch['jpg']

            with torch.no_grad():
                # Forward pass to get reconstruction
                outputs = pl_module(inputs)
                if isinstance(outputs, tuple) and len(outputs) >= 2:
                    reconstructions = outputs[1]  # Get reconstruction
                else:
                    reconstructions = outputs

                B, C, t, H, W = inputs.shape
                
                if use_4m:
                    recons_4m = []
                    inputs_4m = inputs_4m.permute(0, 2, 1, 3, 4)  # [B, T, C, H, W]
                    for i in range(inputs.shape[0]):
                        recons_4m.append(self.reconstruct_features_from_tokens(inputs_4m[i]).cpu()) # [T, C, H, W]

                    recons_4m = torch.from_numpy(np.array(recons_4m)).to(inputs.device)
                    if norm:
                        recons_4m = normalize_one_one(recons_4m)

                    recons_4m_rgb = convert_feature_to_rgb(recons_4m.permute(0, 2, 1, 3, 4)).to(inputs.device)  # [B, 3, T, H, W]
                    recons_4m_frames = recons_4m.reshape(B*t, C, H, W)
                    recons_4m_rgb_frames = recons_4m_rgb.permute(0, 2, 1, 3, 4).reshape(B*t, 3, H, W)

                    recons_4m_viz = recons_4m_rgb.permute(0, 2, 3, 4, 1).cpu().numpy()  # [B, 3, T, H, W] -> [B, T, H, W, 3]

                if metrics:
                    # Compute metrics directly
                    # Reshape to frames: [B*T, 3, H, W]
                    inputs_frames = inputs.permute(0, 2, 1, 3, 4).reshape(B*t, C, H, W)
                    recons_frames = reconstructions.permute(0, 2, 1, 3, 4).reshape(B*t, C, H, W)
                    # inputs_rgb_frames = inputs_rgb.permute(0, 2, 1, 3, 4).reshape(B*T, 3, H, W)
                    # recons_rgb_frames = recons_rgb.permute(0, 2, 1, 3, 4).reshape(B*T, 3, H, W)
                    
                    # Compute PSNR and SSIM
                    input_vidtok_psnr = compute_psnr(recons_frames, inputs_frames)
                    input_vidtok_ssim = compute_ssim(recons_frames, inputs_frames)
                    input_vidtok_cos_sim = compute_cos_sim(inputs_frames, recons_frames)
                    input_vidtok_l1 = compute_l1(inputs_frames, recons_frames)

                    if use_4m:
                        input_4m_psnr = compute_psnr(recons_4m_rgb_frames, inputs_rgb_frames)
                        input_4m_ssim = compute_ssim(recons_4m_rgb_frames, inputs_rgb_frames)
                        input_4m_cos_sim = compute_cos_sim(inputs_frames, recons_4m_frames)
                        input_4m_l1 = compute_l1(inputs_frames, recons_4m_frames)

                    # Log metrics
                    pl_module.log(f"{split}/pca_psnr", input_vidtok_psnr, prog_bar=True, logger=True, sync_dist=True)
                    pl_module.log(f"{split}/pca_ssim", input_vidtok_ssim, prog_bar=True, logger=True, sync_dist=True)

                    #print(f"CLIP PCA Metrics (Step {pl_module.global_step}): PSNR={psnr:.2f}, SSIM={ssim:.4f}")
                
                # Optional: Log images to tensorboard
                # if hasattr(pl_module.logger, 'experiment') and batch_idx == 0:
                #     try:
                #         # Log first frame of first sample
                #         pred_img = recons_rgb[0, :, 0, :, :].cpu()  # [3, H, W]
                #         target_img = inputs_rgb[0, :, 0, :, :].cpu()  # [3, H, W]
                        
                #         if hasattr(pl_module.logger.experiment, 'add_image'):
                #             # TensorBoard
                #             pl_module.logger.experiment.add_image(
                #                 f"{split}/pca_reconstruction", pred_img, pl_module.global_step
                #             )
                #             pl_module.logger.experiment.add_image(
                #                 f"{split}/pca_target", target_img, pl_module.global_step
                #             )
                #         elif hasattr(pl_module.logger, 'log_image'):
                #             # W&B (using Lightning's wrapper)
                #             pl_module.logger.log_image(
                #                 key=f"{split}/pca_reconstruction", 
                #                 images=[pred_img],
                #                 step=pl_module.global_step
                #             )
                #             pl_module.logger.log_image(
                #                 key=f"{split}/pca_target", 
                #                 images=[target_img], 
                #                 step=pl_module.global_step
                #             )
                #     except:
                #         pass  # Skip if image logging fails

                num_to_viz = min(5, inputs.shape[0])
                rgb_frames = batch['jpg'].permute(0, 2, 3, 4, 1).cpu().numpy()  # [B, 3, T, H, W] -> [B, T, H, W, 3]
                inputs_viz = inputs.permute(0, 2, 3, 4, 1).squeeze(-1).cpu().numpy()  # [B, 1, T, H, W] -> [B, T, H, W]
                recons_viz = reconstructions.permute(0, 2, 3, 4, 1).squeeze(-1).cpu().numpy()  # [B, 1, T, H, W] -> [B, T, H, W]

                resize = T.Resize((224, 224))

                inputs_re = inputs.permute(0, 2, 3, 4, 1).squeeze(-1).cpu().reshape(B * t, H, W).unsqueeze(1)
                inputs_re = F.interpolate(inputs_re, size=(224, 224), mode='nearest').squeeze(1).reshape(B, t, 224, 224) 
                recons_re = reconstructions.permute(0, 2, 3, 4, 1).squeeze(-1).cpu().reshape(B * t, H, W).unsqueeze(1)
                recons_re = F.interpolate(recons_re, size=(224, 224), mode='nearest').squeeze(1).reshape(B, t, 224, 224) 

                if not use_4m:
                    for i in range(num_to_viz):
                        visualize_segmentation_maps(rgb_frames[i], inputs_viz[i], recons_viz[i], save_path=os.path.join(pl_module.logger.save_dir, f"{split}_{self.total_plots}.png"))
                        visualize_segmentation_maps(rgb_frames[i], inputs_re[i], recons_re[i], save_path=os.path.join(pl_module.logger.save_dir, f"{split}_resize_{self.total_plots}.png"))
                        self.total_plots += 1

                else:
                    for i in range(num_to_viz):
                        self.visualize_feature_channels(inputs_viz[i], recons_viz[i], save_path=os.path.join(pl_module.logger.save_dir, f"{split}_channels_{i}.png"))

            if metrics:
                print(f"VidTok → PSNR: {input_vidtok_psnr:.3f} | SSIM: {input_vidtok_ssim:.3f} | Cos: {input_vidtok_cos_sim:.3f} | L1: {input_vidtok_l1:.3f}")

                if use_4m:
                    print(f"4M     → PSNR: {input_4m_psnr:.3f} | SSIM: {input_4m_ssim:.3f} | Cos: {input_4m_cos_sim:.3f} | L1: {input_4m_l1:.3f}")
                    print(f"Diff   → PSNR: {input_vidtok_psnr - input_4m_psnr:+.3f} | SSIM: {input_vidtok_ssim - input_4m_ssim:+.3f} | Cos: {input_vidtok_cos_sim - input_4m_cos_sim:+.3f} | L1: {input_vidtok_l1 - input_4m_l1:+.3f}")

        except Exception as e:
            print(f"FeatureVideoLogger error: {e}")
            traceback.print_exc()

def get_ade20k_classes():
    """Get ADE20K class names for visualization."""
    return [
        "wall", "building", "sky", "floor", "tree", "ceiling", "road", "bed", 
        "windowpane", "grass", "cabinet", "sidewalk", "person", "earth", 
        "door", "table", "mountain", "plant", "curtain", "chair", "car", 
        "water", "painting", "sofa", "shelf", "house", "sea", "mirror", 
        "rug", "field", "armchair", "seat", "fence", "desk", "rock", 
        "wardrobe", "lamp", "bathtub", "railing", "cushion", "base", 
        "box", "column", "signboard", "chest of drawers", "counter", 
        "sand", "sink", "skyscraper", "fireplace", "refrigerator", 
        "grandstand", "path", "stairs", "runway", "case", "pool table", 
        "pillow", "screen door", "stairway", "river", "bridge", "bookcase", 
        "blind", "coffee table", "toilet", "flower", "book", "hill", 
        "bench", "countertop", "stove", "palm", "kitchen island", 
        "computer", "swivel chair", "boat", "bar", "arcade machine", 
        "hovel", "bus", "towel", "light", "truck", "tower", "chandelier", 
        "awning", "streetlight", "booth", "television receiver", "airplane", 
        "dirt track", "apparel", "pole", "land", "bannister", "escalator", 
        "ottoman", "bottle", "buffet", "poster", "stage", "van", "ship", 
        "fountain", "conveyer belt", "canopy", "washer", "plaything", 
        "swimming pool", "stool", "barrel", "basket", "waterfall", 
        "tent", "bag", "minibike", "cradle", "oven", "ball", "food", 
        "step", "tank", "trade name", "microwave", "pot", "animal", 
        "bicycle", "lake", "dishwasher", "screen", "blanket", "sculpture", 
        "hood", "sconce", "vase", "traffic light", "tray", "ashcan", 
        "fan", "pier", "crt screen", "plate", "monitor", "bulletin board", 
        "shower", "radiator", "glass", "clock", "flag"
    ]

def create_segmentation_colormap(num_classes: int = 150) -> ListedColormap:
    """
    Create a colormap for semantic segmentation visualization.
    Uses distinct colors for different classes.
    """
    # Use a combination of different color palettes for better distinction
    colors = []
    
    # Start with some predefined colors for common classes
    predefined_colors = [
        [0, 0, 0],        # 0: background/unlabeled (black)
        [128, 64, 128],   # 1: wall (purple)
        [244, 35, 232],   # 2: building (magenta)
        [70, 70, 70],     # 3: sky (dark gray)
        [102, 102, 156],  # 4: floor (blue-gray)
        [190, 153, 153],  # 5: tree (light brown)
        [153, 153, 153],  # 6: ceiling (gray)
        [250, 170, 30],   # 7: road (orange)
        [220, 220, 0],    # 8: bed (yellow)
        [107, 142, 35],   # 9: windowpane (olive)
        [152, 251, 152],  # 10: grass (light green)
        [70, 130, 180],   # 11: cabinet (steel blue)
        [220, 20, 60],    # 12: sidewalk (crimson)
        [255, 0, 0],      # 13: person (red)
        [0, 0, 142],      # 14: earth (dark blue)
        [0, 0, 70],       # 15: door (navy)
        [0, 60, 100],     # 16: table (dark cyan)
        [0, 80, 100],     # 17: mountain (dark teal)
        [0, 0, 230],      # 18: plant (blue)
        [119, 11, 32],    # 19: curtain (dark red)
        [0, 0, 255],      # 20: chair (pure blue)
    ]
    
    # Add predefined colors
    colors.extend(predefined_colors)
    
    # Generate remaining colors using different strategies
    remaining = num_classes - len(predefined_colors)
    if remaining > 0:
        # Use HSV color space for better distribution
        for i in range(remaining):
            hue = (i * 137.5) % 360  # Golden angle for good distribution
            saturation = 0.7 + 0.3 * (i % 3) / 3  # Vary saturation
            value = 0.8 + 0.2 * (i % 2)  # Vary brightness
            
            # Convert HSV to RGB
            h_i = int(hue / 60)
            f = hue / 60 - h_i
            p = value * (1 - saturation)
            q = value * (1 - saturation * f)
            t = value * (1 - saturation * (1 - f))
            
            if h_i == 0:
                r, g, b = value, t, p
            elif h_i == 1:
                r, g, b = q, value, p
            elif h_i == 2:
                r, g, b = p, value, t
            elif h_i == 3:
                r, g, b = p, q, value
            elif h_i == 4:
                r, g, b = t, p, value
            else:
                r, g, b = value, p, q
            
            colors.append([int(r * 255), int(g * 255), int(b * 255)])
    
    # Convert to numpy array and normalize
    colors = np.array(colors[:num_classes]) / 255.0
    return ListedColormap(colors)

def add_class_boundaries(segmentation_map: np.ndarray, thickness: int = 1) -> np.ndarray:
    """
    Add boundaries between different semantic classes.
    
    Args:
        segmentation_map: [H, W] array with class indices
        thickness: Thickness of boundary lines
        
    Returns:
        boundary_map: [H, W] boolean array where True indicates boundaries
    """
    # Find edges using gradient
    grad_x = np.abs(np.diff(segmentation_map, axis=1, prepend=segmentation_map[:, :1]))
    grad_y = np.abs(np.diff(segmentation_map, axis=0, prepend=segmentation_map[:1, :]))
    
    # Combine gradients to find boundaries
    boundaries = (grad_x > 0) | (grad_y > 0)
    
    # # Add padding to match original size
    # boundaries = np.pad(boundaries, ((0, 1), (0, 1)), mode='constant', constant_values=False)
    
    # Dilate boundaries if thickness > 1
    if thickness > 1:
        kernel = np.ones((thickness, thickness), np.uint8)
        boundaries = cv2.dilate(boundaries.astype(np.uint8), kernel, iterations=1).astype(bool)
    
    return boundaries

def get_class_stats(segmentation_map: np.ndarray, class_names: List[str]) -> Dict[int, Dict]:
    """
    Get statistics for each class present in the segmentation map.
    
    Args:
        segmentation_map: [H, W] array with class indices
        class_names: List of class names
        
    Returns:
        Dictionary with class statistics
    """
    unique_classes, counts = np.unique(segmentation_map, return_counts=True)
    total_pixels = segmentation_map.size
    
    class_stats = {}
    for class_id, count in zip(unique_classes, counts):
        if 0 <= class_id < len(class_names):
            class_stats[int(class_id)] = {
                'name': class_names[int(class_id)],
                'count': int(count),
                'percentage': (count / total_pixels) * 100,
                'color_idx': int(class_id)
            }
    
    return class_stats

def visualize_segmentation_maps(
    original_rgb: np.ndarray, 
    original_seg: np.ndarray, 
    reconstructed_seg: np.ndarray,
    save_path: Optional[str] = None,
    show_boundaries: bool = True,
    show_legend: bool = True,
    boundary_thickness: int = 1,
    class_names: Optional[List[str]] = None
) -> plt.Figure:
    """
    Visualize semantic segmentation maps with class boundaries and labels.
    Follows the same format as visualize_features_pca.
    
    Args:
        original_rgb: Original RGB frames [T, H, W, 3] in range [0, 1]
        original_seg: Original segmentation maps [T, H, W] with class indices
        reconstructed_seg: Reconstructed segmentation maps [T, H, W] with class indices
        save_path: Path to save the visualization
        show_boundaries: Whether to show class boundaries
        show_legend: Whether to show class legend
        boundary_thickness: Thickness of boundary lines
        class_names: List of class names (defaults to ADE20K)
        
    Returns:
        matplotlib Figure object
    """
    if class_names is None:
        class_names = get_ade20k_classes()
    
    # Convert to numpy if needed
    if isinstance(original_rgb, torch.Tensor):
        original_rgb = original_rgb.cpu().numpy()
    if isinstance(original_seg, torch.Tensor):
        original_seg = original_seg.cpu().numpy()
    if isinstance(reconstructed_seg, torch.Tensor):
        reconstructed_seg = reconstructed_seg.cpu().numpy()
    
    # Handle batch dimension
    if original_rgb.ndim == 5:
        original_rgb = original_rgb[0]
        # original_seg = original_seg[0]
        # reconstructed_seg = reconstructed_seg[0]
    
    n_frames, h, w = original_seg.shape

    resize = T.Resize((h, w))

    # print(f"original rgb: {original_rgb.shape}")
    # print(f"original seg: {original_seg.shape, original_seg.dtype}")
    # print(original_seg)
    # print(f"recon seg: {reconstructed_seg.shape}")
    # print(reconstructed_seg)
    reconstructed_seg = np.round(reconstructed_seg).astype(np.int64)
    reconstructed_seg = np.clip(reconstructed_seg, 0, len(class_names) - 1)
    # print(reconstructed_seg)
    
    # Create colormap
    colormap = create_segmentation_colormap(len(class_names))
    
    # Determine number of frames to show (similar to PCA visualization)
    n_frames_to_show = min(n_frames, 8)
    
    # Create figure with 3 rows: RGB, Original Segmentation, Reconstructed Segmentation
    fig_height = 7 if not show_legend else 9
    fig, axes = plt.subplots(3, n_frames_to_show, figsize=(2.7*n_frames_to_show, fig_height))
    
    # Handle single frame case
    if n_frames_to_show == 1:
        axes = axes.reshape(3, 1)
    
    for i in range(n_frames_to_show):
        # Row 1: Original RGB
        rgb_frame = original_rgb[i]
        if rgb_frame.max() <= 1.0:
            rgb_frame = np.clip(rgb_frame, 0, 1)
        else:
            rgb_frame = np.clip(rgb_frame / 255.0, 0, 1)
        
        axes[0, i].imshow(rgb_frame)
        axes[0, i].set_title(f'RGB Frame {i}', fontsize=10)
        axes[0, i].axis('off')
        
        # Row 2: Original Segmentation
        orig_seg_frame = original_seg[i]
        # seg_colored = colormap(orig_seg_frame)[:, :, :3]  # Remove alpha channel
        seg_colored = np.take(colormap.colors, orig_seg_frame.astype(np.int64), axis=0)
        
        if show_boundaries:
            boundaries = add_class_boundaries(orig_seg_frame, boundary_thickness)
            seg_colored[boundaries] = [1, 1, 1]  # White boundaries
        
        axes[1, i].imshow(seg_colored)
        axes[1, i].set_title(f'Original Seg Frame {i}', fontsize=10)
        axes[1, i].axis('off')
        
        # Row 3: Reconstructed Segmentation
        recon_seg_frame = reconstructed_seg[i]
        # recon_colored = colormap(recon_seg_frame)[:, :, :3]  # Remove alpha channel
        recon_colored = np.take(colormap.colors, recon_seg_frame.astype(np.int64), axis=0)
        
        if show_boundaries:
            boundaries = add_class_boundaries(recon_seg_frame, boundary_thickness)
            recon_colored[boundaries] = [1, 1, 1]  # White boundaries
        
        axes[2, i].imshow(recon_colored)
        axes[2, i].set_title(f'Reconstructed Seg Frame {i}', fontsize=10)
        axes[2, i].axis('off')
    
    plt.suptitle('Semantic Segmentation Tokenizer Visualization', fontsize=16, y=1.02)
    
    # Add legend if requested
    if show_legend:
        mid_frame = n_frames_to_show // 2
        orig_stats = get_class_stats(original_seg[mid_frame], class_names)
        recon_stats = get_class_stats(reconstructed_seg[mid_frame], class_names)

        # Get top classes
        sorted_classes = sorted(orig_stats.items(), key=lambda x: x[1]['count'], reverse=True)[:10]

        # Create color patches
        legend_handles = []
        for class_id, stats in sorted_classes:
            color = colormap.colors[class_id]
            patch = mpatches.Patch(color=color, label=f"{stats['name']} ({stats['percentage']:.1f}%)")
            legend_handles.append(patch)

        # Add to figure
        fig.legend(handles=legend_handles, loc='lower center', ncol=5, fontsize=8)
    
    # Adjust subplot spacing
    plt.subplots_adjust(top=0.92, bottom=0.15, hspace=0.4)

    # Ensure layout fits everything
    plt.tight_layout(rect=[0, 0.1, 1, 0.95])
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', pad_inches=0.1)
        print(f"Segmentation visualization saved to {save_path}")
    
    return fig

def visualize_segmentation_comparison(
    original_seg: np.ndarray,
    reconstructed_seg: np.ndarray, 
    save_path: Optional[str] = None,
    class_names: Optional[List[str]] = None
) -> plt.Figure:
    """
    Create a detailed comparison between original and reconstructed segmentation.
    Shows difference maps and class distribution changes.
    
    Args:
        original_seg: Original segmentation [T, H, W]
        reconstructed_seg: Reconstructed segmentation [T, H, W] 
        save_path: Path to save visualization
        class_names: List of class names
        
    Returns:
        matplotlib Figure object
    """
    if class_names is None:
        class_names = get_ade20k_classes()
    
    # Convert to numpy if needed
    if isinstance(original_seg, torch.Tensor):
        original_seg = original_seg.cpu().numpy()
    if isinstance(reconstructed_seg, torch.Tensor):
        reconstructed_seg = reconstructed_seg.cpu().numpy()
    
    # Handle batch dimension
    if original_seg.ndim == 4:
        original_seg = original_seg[0]
        reconstructed_seg = reconstructed_seg[0]
    
    n_frames, h, w = original_seg.shape
    colormap = create_segmentation_colormap(len(class_names))
    
    # Create difference map (where predictions don't match)
    mid_frame = n_frames // 2
    orig_frame = original_seg[mid_frame]
    recon_frame = reconstructed_seg[mid_frame]
    
    # Calculate accuracy per pixel
    correct_pixels = (orig_frame == recon_frame)
    accuracy = np.mean(correct_pixels) * 100
    
    # Create figure
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Original segmentation
    axes[0, 0].imshow(colormap(orig_frame)[:, :, :3])
    axes[0, 0].set_title('Original Segmentation', fontsize=12)
    axes[0, 0].axis('off')
    
    # Reconstructed segmentation  
    axes[0, 1].imshow(colormap(recon_frame)[:, :, :3])
    axes[0, 1].set_title('Reconstructed Segmentation', fontsize=12)
    axes[0, 1].axis('off')
    
    # Difference map (red = incorrect, green = correct)
    diff_map = np.zeros((h, w, 3))
    diff_map[:, :, 1] = correct_pixels  # Green for correct
    diff_map[:, :, 0] = ~correct_pixels  # Red for incorrect
    axes[0, 2].imshow(diff_map)
    axes[0, 2].set_title(f'Accuracy Map ({accuracy:.1f}% correct)', fontsize=12)
    axes[0, 2].axis('off')
    
    # Class distribution comparison
    orig_stats = get_class_stats(orig_frame, class_names)
    recon_stats = get_class_stats(recon_frame, class_names)
    
    # Get top classes
    top_classes = sorted(orig_stats.items(), key=lambda x: x[1]['count'], reverse=True)[:15]
    
    class_names_plot = [orig_stats[cls_id]['name'] for cls_id, _ in top_classes]
    orig_percentages = [orig_stats[cls_id]['percentage'] for cls_id, _ in top_classes]
    recon_percentages = [recon_stats.get(cls_id, {'percentage': 0})['percentage'] for cls_id, _ in top_classes]
    
    x = np.arange(len(class_names_plot))
    width = 0.35
    
    axes[1, 0].bar(x - width/2, orig_percentages, width, label='Original', alpha=0.8)
    axes[1, 0].bar(x + width/2, recon_percentages, width, label='Reconstructed', alpha=0.8)
    axes[1, 0].set_xlabel('Classes')
    axes[1, 0].set_ylabel('Percentage (%)')
    axes[1, 0].set_title('Class Distribution Comparison')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(class_names_plot, rotation=45, ha='right')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Per-class accuracy
    class_accuracies = {}
    for cls_id in orig_stats.keys():
        if cls_id in recon_stats:
            cls_mask = (orig_frame == cls_id)
            if np.sum(cls_mask) > 0:
                cls_correct = np.sum((orig_frame == recon_frame) & cls_mask)
                class_accuracies[cls_id] = (cls_correct / np.sum(cls_mask)) * 100
    
    if class_accuracies:
        sorted_acc = sorted(class_accuracies.items(), key=lambda x: orig_stats[x[0]]['count'], reverse=True)[:15]
        acc_names = [orig_stats[cls_id]['name'] for cls_id, _ in sorted_acc]
        acc_values = [acc for _, acc in sorted_acc]
        
        axes[1, 1].bar(range(len(acc_names)), acc_values, alpha=0.8, color='skyblue')
        axes[1, 1].set_xlabel('Classes')
        axes[1, 1].set_ylabel('Accuracy (%)')
        axes[1, 1].set_title('Per-Class Accuracy')
        axes[1, 1].set_xticks(range(len(acc_names)))
        axes[1, 1].set_xticklabels(acc_names, rotation=45, ha='right')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].set_ylim(0, 100)
    
    # Confusion matrix for top classes (simplified)
    top_5_classes = [cls_id for cls_id, _ in top_classes[:5]]
    confusion_data = np.zeros((len(top_5_classes), len(top_5_classes)))
    
    for i, orig_cls in enumerate(top_5_classes):
        for j, pred_cls in enumerate(top_5_classes):
            confusion_data[i, j] = np.sum((orig_frame == orig_cls) & (recon_frame == pred_cls))
    
    # Normalize by row
    row_sums = confusion_data.sum(axis=1, keepdims=True)
    confusion_data = np.divide(confusion_data, row_sums, out=np.zeros_like(confusion_data), where=row_sums!=0) * 100
    
    im = axes[1, 2].imshow(confusion_data, cmap='Blues', aspect='auto')
    axes[1, 2].set_title('Confusion Matrix (Top 5 Classes)')
    axes[1, 2].set_xlabel('Predicted')
    axes[1, 2].set_ylabel('Actual')
    
    top_5_names = [orig_stats[cls_id]['name'][:8] for cls_id in top_5_classes]
    axes[1, 2].set_xticks(range(len(top_5_names)))
    axes[1, 2].set_xticklabels(top_5_names, rotation=45, ha='right')
    axes[1, 2].set_yticks(range(len(top_5_names)))
    axes[1, 2].set_yticklabels(top_5_names)
    
    # Add text annotations
    for i in range(len(top_5_classes)):
        for j in range(len(top_5_classes)):
            axes[1, 2].text(j, i, f'{confusion_data[i, j]:.1f}%', 
                        ha='center', va='center', fontsize=8)
    
    plt.colorbar(im, ax=axes[1, 2])
    plt.suptitle(f'Semantic Segmentation Analysis (Frame {mid_frame})', fontsize=16)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Segmentation comparison saved to {save_path}")
    
    return fig