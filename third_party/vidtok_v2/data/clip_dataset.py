import os
import sys
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from vidtok_v2.modules.util import print0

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

from decord import VideoReader, cpu

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', '..'))

import fourm.utils as utils
from fourm.data import CenterCropImageAugmenter, RandomCropImageAugmenter
from fourm.data.modality_info import MODALITY_TRANSFORMS_DIVAE, MODALITY_TRANSFORMS
import fourm.utils.clip as clip
from fourm.utils import load_safetensors

class CLIPFeatureDataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        meta_path: str,
        video_params: dict,
        **kwargs
    ):
        super().__init__()
        
        self.data_dir = data_dir
        self.video_params = video_params
        
        print0(f"[bold yellow]CLIPFeatureDataset: Loading from {data_dir}")
        
        # Load metadata CSV
        self.metadata = pd.read_csv(meta_path)
        print0(f"[bold yellow]CLIPFeatureDataset: Found {len(self.metadata)} samples")

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, item):
        sample = self.metadata.iloc[item]
        
        # Construct path to .npy file
        rel_path = str(sample["videos"])  # Should point to .npy file
        abs_path = os.path.join(self.data_dir, rel_path)
        
        try:
            # Load CLIP features from .npy file
            # Expected shape: [B, T, C, H, W]
            clip_features = np.load(abs_path)
            clip_features = torch.from_numpy(clip_features).float()
            
            print0(f"[bold cyan]Loaded features shape: {clip_features.shape}")
            
            # Handle 5D input [B, T, C, H, W]
            if clip_features.dim() == 5:
                # Take the first batch element: [B, T, C, H, W] -> [T, C, H, W]
                if clip_features.shape[0] > 0:
                    clip_features = clip_features[0]  # Take first batch element
                else:
                    raise ValueError(f"Empty batch dimension in {abs_path}")
                    
                # Now we have [T, C, H, W], need to convert to [C, T, H, W]
                clip_features = clip_features.permute(1, 0, 2, 3)
                
            elif clip_features.dim() == 4:
                # Handle [T, C, H, W] -> [C, T, H, W] 
                clip_features = clip_features.permute(1, 0, 2, 3)
                
            else:
                raise ValueError(f"Unexpected tensor dimensions: {clip_features.dim()}")
            
            # Verify expected shape
            C, time, H, W = clip_features.shape
            expected_C = 512  # CLIP features
            expected_H = self.video_params["input_height"]  # 14
            expected_W = self.video_params["input_width"]   # 14
            
            if C != expected_C:
                raise ValueError(f"Expected {expected_C} channels, got {C}")
            if H != expected_H or W != expected_W:
                print0(f"[bold yellow]Warning: Spatial size mismatch. Expected {expected_H}x{expected_W}, got {H}x{W}")
            
            # Handle temporal dimension
            target_frames = self.video_params["sample_num_frames"]
            current_frames = time

            if current_frames < target_frames:
                # Repeat last frame to reach target length
                padding = target_frames - current_frames
                last_frame = clip_features[:, -1:, :, :].repeat(1, padding, 1, 1)
                clip_features = torch.cat([clip_features, last_frame], dim=1)
                print0(f"[bold yellow]Padded from {current_frames} to {target_frames} frames")
                
            elif current_frames > target_frames:
                # Truncate to target length
                clip_features = clip_features[:, :target_frames, :, :]
                print0(f"[bold yellow]Truncated from {current_frames} to {target_frames} frames")
            
            # Final shape should be [C=512, T=target_frames, H=14, W=14]
            final_shape = clip_features.shape
            print0(f"[bold green]Final features shape: {final_shape}")
            
            return {
                'jpg': clip_features,  # VidTok expects 'jpg' key
                'path': abs_path
            }
            
        except Exception as e:
            print0(f"[bold red]Error loading {abs_path}: {e}")
            # Return dummy data with correct shape [C, T, H, W]
            target_frames = self.video_params["sample_num_frames"]
            dummy_features = torch.randn(
                512, 
                target_frames, 
                self.video_params["input_height"], 
                self.video_params["input_width"]
            )
            return {
                'jpg': dummy_features,
                'path': abs_path
            }

class RGBToCLIPDataset(Dataset):

    def __init__(
        self,
        data_dir: str,
        meta_path: str,
        video_params: dict,
        **kwargs
    ):
        super().__init__()
        
        self.data_dir = data_dir
        self.video_params = video_params
        
        print0(f"[bold yellow]RGBToCLIPDataset: Loading from {data_dir}")
        
        # Load metadata CSV
        self.metadata = pd.read_csv(meta_path)
        print0(f"[bold yellow]RGBToCLIPDataset: Found {len(self.metadata)} samples")

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device
        
        self.feature_extractor, _ = clip.load("ViT-B/16", device=device, jit=False)
        self.feature_extractor = self.feature_extractor.visual
        self.feature_extractor = self.feature_extractor.float().eval()
        self.clip_input_size = 224

        self.final_transforms = T.Compose([
            T.Resize((self.clip_input_size, self.clip_input_size)),
            T.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073], # clip normalization stats
                std=[0.26862954, 0.26130258, 0.27577711]
            )
        ])
        
        # Enable optimizations
        torch.backends.cudnn.benchmark = True  # Faster conv operations
        torch.set_grad_enabled(False)  # Disable gradients globally for inference
        
        # Compile model (PyTorch 2.0+)
        # if hasattr(torch, 'compile'):
        #     self.feature_extractor = torch.compile(self.feature_extractor)        

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, item):
        sample = self.metadata.iloc[item]
        
        # Construct path to .npy file
        rel_path = str(sample["videos"])  # Should point to .npy file
        abs_path = os.path.join(self.data_dir, rel_path)
        
        try:
            video_frames = VideoReader(abs_path,)
            video_frames = video_frames.get_batch(range(len(video_frames))).asnumpy() # [T, H, W, C]
            with torch.no_grad():
                # CLIP Normalization
                #print0(f"[bold cyan]{video_frames.shape}")
                video_frames = torch.from_numpy(video_frames).permute(0, 3, 1, 2).float().to(self.device) # [T, C, H, W]
                video_frames = self.final_transforms(video_frames)
                

                B, C, H, W = video_frames.shape
                P_H, P_W = self.feature_extractor.conv1.kernel_size
                N_H, N_W = H // P_H, W // P_W
                clip_features = self.feature_extractor(video_frames, return_final_tokens_no_cls=True)
                clip_features = rearrange(clip_features, 'b (nh nw) d -> b d nh nw', nh=N_H, nw=N_W)
                clip_features = clip_features.permute(1, 0, 2, 3) # [C, T, H, W]
                clip_features = clip_features.cpu()

                # Verify expected shape
                C, time, H, W = clip_features.shape
                expected_C = 512  # CLIP features
                expected_H = self.video_params["input_height"]  # 14
                expected_W = self.video_params["input_width"]   # 14
                
                if C != expected_C:
                    raise ValueError(f"Expected {expected_C} channels, got {C}")
                if H != expected_H or W != expected_W:
                    print0(f"[bold yellow]Warning: Spatial size mismatch. Expected {expected_H}x{expected_W}, got {H}x{W}")
                
                # Handle temporal dimension
                target_frames = self.video_params["sample_num_frames"]
                current_frames = time
                
                if current_frames < target_frames:
                    # Repeat last frame to reach target length
                    padding = target_frames - current_frames
                    last_frame = clip_features[:, -1:, :, :].repeat(1, padding, 1, 1)
                    clip_features = torch.cat([clip_features, last_frame], dim=1)
                    print0(f"[bold yellow]Padded from {current_frames} to {target_frames} frames")
                    
                elif current_frames > target_frames:
                    # Truncate to target length
                    clip_features = clip_features[:, :target_frames, :, :]
                    print0(f"[bold yellow]Truncated from {current_frames} to {target_frames} frames")
                
                # Final shape should be [C=512, T=target_frames, H=14, W=14]        
                # final_shape = video_frames.shape            
                # print0(f"[bold green]Final features shape: {final_shape}")
                
                return {
                    'jpg': clip_features,  # VidTok expects 'jpg' key
                    'path': abs_path
                }
            
        except Exception as e:
            print0(f"[bold red]Error loading {abs_path}: {e}")
            # Return dummy data with correct shape [C, T, H, W]
            target_frames = self.video_params["sample_num_frames"]
            dummy_features = torch.randn(
                512, 
                target_frames, 
                self.video_params["input_height"], 
                self.video_params["input_width"]
            )
            return {
                'jpg': dummy_features,
                'path': abs_path
            }