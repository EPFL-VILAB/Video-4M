import os
import glob
from typing import Union

import decord
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2
from tqdm import trange

from vidtok_v2.modules.util import print0
from .video_read import read_frames_with_decord

import argparse
#from scripts.inference_evaluate import load_model_from_config
import datetime
import os
import requests
import random
import time
from typing import Optional
import torchvision.transforms as T
import numpy as np
import torch
from einops import rearrange, repeat
from PIL import Image
from torch.utils.data import Dataset
from torchvision.datasets.folder import find_classes, make_dataset
from tqdm import tqdm
from decord import VideoReader
import fourm.utils as utils
from fourm.data import CenterCropImageAugmenter, RandomCropImageAugmenter
from fourm.data.modality_info import MODALITY_TRANSFORMS_DIVAE, MODALITY_TRANSFORMS
import fourm.utils.clip as clip
from fourm.utils import load_safetensors

from decord import VideoReader, cpu

class VidTokDataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        meta_path: str,
        video_params: dict,
        data_frac: float = 1.0,
        is_strict_loading: bool = False,
        skip_missing_files: bool = True,
        start_index: Union[None, int] = None,
        root: str,
        tokens_dir: str,
        crop_settings_dir: str,
        task: str,
        n_crops: int = 10,
        min_crop_scale: float = 0.2,
        input_size: int = 224,
        mask_value: Optional[float] = None,
        task_transforms: dict = MODALITY_TRANSFORMS_DIVAE,
        resample_mode: str = 'bilinear',
        corrupt_samples_log: Optional[str] = None,
        dryrun: bool = False,
        force_load_crop: bool = False,
        fps_given=4,
        video_duration=4,
        device='cuda'  # Add device parameter
    ):
        super().__init__()

        self.data_dir = data_dir
        print0(f"[bold yellow]\[vidtok_v2.data.vidtok][VidTokDataset][/bold yellow] Use data dir: {self.data_dir}")

        self.meta_path = meta_path
        print0(f"[bold yellow]\[vidtok_v2.data.vidtok][VidTokDataset][/bold yellow] Use meta path: {self.meta_path}")

        self.video_params = video_params

        self.data_frac = data_frac
        self.is_strict_loading = is_strict_loading
        self.skip_missing_files = skip_missing_files
        self.start_index = start_index
        self.transforms = self._get_transforms(
            video_params["input_height"],
            video_params["input_width"],
        )

        self.missing_files = []
        self._load_metadata()

        # Add device
        self.device = device

        # Initialize CLIP model
        self.clip_model, _ = clip.load("ViT-B/16", device=self.device, jit=False)
        self.clip_model = self.clip_model.visual.eval()

        # Make sure to update task to 'rgb' for loading videos
        loader_task = 'rgb'  # Always load RGB videos

        self.center_crop_augmenter = CenterCropImageAugmenter(
            target_size=self.input_size, hflip=0.0, main_domain=task
        )

        self.final_transforms = T.Compose([
            T.Resize((input_size, input_size)),
            T.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073], # clip normalization stats
                std=[0.26862954, 0.26130258, 0.27577711]
            )
        ])    

    def _get_transforms(self, input_height, input_width, norm_mean=[0.5, 0.5, 0.5], norm_std=[0.5, 0.5, 0.5]):
        normalize = v2.Normalize(mean=norm_mean, std=norm_std)
        return v2.Compose(
            [
                v2.Resize(input_height, antialias=True),
                v2.CenterCrop((input_height, input_width)),
                normalize,
            ]
        )

    def _load_metadata(self):
        metadata = pd.read_csv(
            self.meta_path,
            on_bad_lines="skip",
            encoding="ISO-8859-1",
            engine="python",
            sep=",",)

        if self.data_frac < 1:
            metadata = metadata.sample(frac=self.data_frac)
        self.metadata = metadata
        self.metadata.dropna(inplace=True)

    def _get_video_path(self, sample):
        """reduce the access to the disk
        """
        rel_video_fp = str(sample["videos"])
        abs_video_fp = os.path.join(self.data_dir, rel_video_fp)
        return abs_video_fp, rel_video_fp

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, index):
        path, _ = self.samples[index]
        video_frames = VideoReader(path,)  # or gpu() if using GPU
        
        if len(video_frames) == 0:
            raise ValueError(f"Empty video file: {path}")
        
        num_frames = len(video_frames)
        original_video_fps = video_frames.get_avg_fps()
        full_video_duration = num_frames / original_video_fps  # in seconds
        total_frames_to_be_extracted = (self.user_video_duration * self.user_fps) + self.causal

        class_id, file_id = path.split('/')[-2:]
        file_id = file_id.split('.')[0]

        if self.mask_value is not None:
            mask_path = os.path.join(self.data_root, 'mask_valid', class_id, f'{file_id}.png')
            mask = Image.open(mask_path)

        tokens_path = os.path.join(self.tokens_root, class_id, f'{file_id}.npy')
        if not self.dryrun:
            os.makedirs(os.path.dirname(tokens_path), exist_ok=True)

        crop_settings_path = os.path.join(self.crop_settings_root, class_id, f'{file_id}.npy')

        # Create or load crop settings (same as original)
        if os.path.exists(crop_settings_path) or self.force_load_crop:
            try:
                settings = np.load(crop_settings_path)
            except:
                raise FileNotFoundError
        else:
            settings = []

            # temporal crop settings - First crop is always center temporal crop
            shorter_video_flag = False
            starting_second_of_video = (full_video_duration - self.user_video_duration) // 2
            end_second_of_video = starting_second_of_video + self.user_video_duration
            
            # make sure end second does not exceed the full video duration
            if end_second_of_video > full_video_duration or end_second_of_video == full_video_duration:
                negative_gap = end_second_of_video - full_video_duration
                starting_second_of_video = starting_second_of_video + negative_gap
                end_second_of_video = end_second_of_video + negative_gap
            
            temporal_coords = (starting_second_of_video, end_second_of_video)

            first_frame_pil = T.ToPILImage()(torch.from_numpy(video_frames[0].asnumpy()).permute(2, 0, 1))

            spatial_coords, _, _, _, _ = self.center_crop_augmenter(
                {'rgb': first_frame_pil}, None)
            settings.append((*temporal_coords, *spatial_coords, 0))

            # Subsequent crops are random temporal and spatial
            for _ in range(1, self.n_crops):
                # Random temporal crop
                if self.user_video_duration < full_video_duration:
                    starting_second_of_video = np.random.randint(0, full_video_duration)
                    end_second_of_video = starting_second_of_video + self.user_video_duration
                    
                    if end_second_of_video > full_video_duration or end_second_of_video == full_video_duration:
                        negative_gap = end_second_of_video - full_video_duration
                        starting_second_of_video = starting_second_of_video - negative_gap
                        end_second_of_video = end_second_of_video - negative_gap
                else:
                    print("Warning: training sample length exceeds original video length \n  Resampling another video.")
                    return self.__getitem__(np.random.choice(self.__len__()))

                temporal_coords = (starting_second_of_video, end_second_of_video)
                spatial_coords, h_flip, _, _, _ = self.random_crop_augmenter(
                    {'rgb': first_frame_pil}, None
                )
                settings.append((*temporal_coords, *spatial_coords, 1 if h_flip else 0))

            settings = np.array(settings)
            if not self.dryrun:
                os.makedirs(os.path.dirname(crop_settings_path), exist_ok=True)
                np.save(crop_settings_path, settings)
        
        # Initialize CLIP model if not already done (add this to __init__ method)
        if not hasattr(self, 'clip_model'):
            self.clip_model, _ = clip.load("ViT-B/16", device=self.device, jit=False)
            self.clip_model = self.clip_model.visual.eval()
        
        # Process video clips and extract CLIP features
        clip_features = []
        is_crop_setting_changed = False
        potential_new_crop_settings = []
        
        for starting_time, ending_time, i, j, h, w, h_flip in settings:
            # Handle edge cases for video duration
            if ending_time > full_video_duration:
                if ending_time - full_video_duration > 1.0:
                    starting_time, ending_time = settings[0][0], settings[0][1]
                    is_crop_setting_changed = True
                else:
                    ending_time = full_video_duration
                    is_crop_setting_changed = True
            
            potential_new_crop_settings.append([starting_time, ending_time, i, j, h, w, h_flip])
            
            # Extract frames
            selected_frame_indices = np.linspace(
                starting_time * original_video_fps,
                ending_time * original_video_fps,
                total_frames_to_be_extracted,
                dtype=np.int32
            )
            selected_frame_indices[-1] = selected_frame_indices[-1] - 1
            
            sampled_frames = video_frames.get_batch(selected_frame_indices)
            sampled_frames = torch.from_numpy(sampled_frames.asnumpy()).permute(0, 3, 1, 2).float()  # [T, C, H, W]
            
            # Apply the same augmentation pipeline
            img_mod = self.task_transforms['rgb'].image_augment(
                sampled_frames, (i, j, h, w), False, None,
                (self.input_size, self.input_size), None, self.resample_mode, self.final_transforms
            )
            
            # Handle mask if needed
            if self.mask_value is not None:
                mask_valid = self.task_transforms['mask_valid'].preprocess(mask.copy())
                mask_valid = self.task_transforms['mask_valid'].image_augment(
                    mask_valid, (i, j, h, w), h_flip, None,
                    (self.input_size, self.input_size), None, None
                )
                mask_valid = self.task_transforms['mask_valid'].postprocess(mask_valid)
                img_mod[~repeat(mask_valid, '1 h w -> c h w', c=img_mod.shape[0])] = self.mask_value
                mask_valid = mask_valid.float() * 2 - 1
                # Note: For CLIP features, we don't concatenate the mask
            
            # Extract CLIP features for each frame
            with torch.no_grad():
                # Move frames to device
                img_mod = img_mod.to(self.device)
                
                # Get CLIP features
                B, C, H, W = img_mod.shape
                P_H, P_W = self.clip_model.conv1.kernel_size
                N_H, N_W = H // P_H, W // P_W
                
                features = self.clip_model(img_mod, return_final_tokens_no_cls=True)
                features = rearrange(features, 'b (nh nw) d -> b d nh nw', nh=N_H, nw=N_W)
                
                # Move back to CPU and append
                clip_features.append(features.detach().cpu().numpy())
        
        # Stack all clip features: [n_crops, n_frames, feature_dim, h, w]
        clip_features = torch.stack(clip_features)
        
        # Return CLIP features instead of raw video
        return clip_features, tokens_path
