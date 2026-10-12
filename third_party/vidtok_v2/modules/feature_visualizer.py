#!/usr/bin/env python3
"""
Script to visualize DINO feature token reconstructions.
Loads tokenized videos, detokenizes them using a trained model, and creates visualizations.
"""

import os
import sys
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from typing import Optional, List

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

#from .util import exists, isheatmap

import torch.nn.functional as F
from sklearn.decomposition import PCA
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.functional.multimodal import clip_score

import matplotlib.patches as mpatches
import cv2
from matplotlib.colors import ListedColormap
from typing import List, Tuple, Optional, Dict
import seaborn as sns

# Add vidtok_v2 to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

# Import from vidtok_v2
from scripts.inference_evaluate import load_model_from_config

from vidtok_v2.modules.pca_converter import convert_feature_to_rgb

class DinoTokenVisualizer:
    def __init__(self, config_path: str, checkpoint_path: str, device: str = "cuda"):
        """
        Initialize the DINO token visualizer.
        
        Args:
            config_path: Path to model config file
            checkpoint_path: Path to model checkpoint
            device: Device to run inference on
        """
        self.device = device
        
        # Load the DINO tokenizer model
        print(f"Loading DINO tokenizer from {checkpoint_path}")
        self.model = load_model_from_config(config_path, checkpoint_path)
        # self.model.load_state_dict(checkpoint['model_state_dict'])   
        self.model.to(device).eval()

        
        # Check if model has the required methods
        if not hasattr(self.model, 'decode'):
            raise ValueError("Model must have a 'decode' method for detokenization")
        
        print(f"Model loaded successfully on {device}")
        print(f"Model type: {type(self.model).__name__}")
    
    def load_tokens(self, token_path: str) -> torch.Tensor:
        """
        Load tokenized video from .npy file.
        
        Args:
            token_path: Path to .npy file containing tokens
            
        Returns:
            Tensor of tokens with shape [n_crops, ...]
        """
        tokens = np.load(token_path)
        return torch.from_numpy(tokens).to(self.device)
    
    def detokenize_video(self, tokens: torch.Tensor, crop_idx: int = 0) -> torch.Tensor:
        """
        Detokenize video tokens back to feature space.
        
        Args:
            tokens: Token tensor of shape [n_crops, flattened_indices] where each token is a discrete index
            crop_idx: Which crop to detokenize (default: 0)
            
        Returns:
            Reconstructed features
        """
        # Select specific crop
        if tokens.dim() > 1:  # [n_crops, flattened_indices]
            selected_tokens = tokens[crop_idx]
        else:
            selected_tokens = tokens
        
        # Reshape flattened token indices to proper temporal-spatial dimensions
        # From your tokenization script: tokens are saved as reg_log['indices'] with shape [T, H, W] = [5, 16, 16]
        # Flattened to [T * H * W] = [5 * 16 * 16] = [1280]
        if selected_tokens.dim() == 1 and selected_tokens.shape[0] == 1280:
            # Reshape from [1280] to [T=5, H=16, W=16]
            selected_tokens = selected_tokens.reshape(5, 16, 16)
            print(f"Reshaped flattened token indices from [1280] to {selected_tokens.shape}")
            from_idx = True
        
        else:
            selected_tokens = selected_tokens.reshape(5, 5, 16, 16).unsqueeze(0)
            print(f"Reshaped flattened token indices to {selected_tokens.shape}")
            from_idx = False            
        
        # Add batch dimension if needed for model input: [T, H, W] -> [1, T, H, W]
        if selected_tokens.dim() == 3:  # [T, H, W] 
            selected_tokens = selected_tokens.unsqueeze(0)  # [1, T, H, W]
        
        print(f"Detokenizing token indices with shape: {selected_tokens.shape}")
        
        with torch.no_grad(), torch.autocast(device_type='cuda'):
            # Use decode with decode_from_indices=True since these are discrete token indices
            if hasattr(self.model, 'decode'):
                # Try decode_from_indices parameter first (based on VidTok inference examples)
                try:
                    if from_idx:
                        latents = self.model.regularization.indices_to_codes(selected_tokens.cuda())
                        reconstructed = self.model.decoder(latents)[:, :, 3:, :, :]
                        # reconstructed = self.model.decode(selected_tokens, decode_from_indices=True)[:, :, 3:, :, :]
                        print(f"Successfully decoded using decode(tokens, decode_from_indices=True)")
                    else:
                        reconstructed = self.model.decode(selected_tokens, decode_from_indices=False)
                except Exception as e:
                    print(f"decode_from_indices failed: {e}, trying alternative methods...")
                    # Fallback methods
                    if hasattr(self.model, 'decode_from_indices'):
                        reconstructed = self.model.decode_from_indices(selected_tokens)
                        print(f"Successfully decoded using decode_from_indices()")
                    else:
                        # Last resort - try regular decode (might not work for discrete tokens)
                        reconstructed = self.model.decode(selected_tokens)
                        print(f"Used regular decode() - results may be incorrect for discrete tokens")
            else:
                raise ValueError("Model doesn't have a decode method")

        vid = reconstructed
        print(f"recons: mean: {vid.mean():.3f}, std: {vid.std():.3f}, min: {vid.min():.3f}, max: {vid.max():.3f}")
        np.save(f"idx_tok_{crop_idx}.npy", reconstructed.cpu())
        
        return reconstructed
    
    def visualize_reconstructions_pca(self, features: torch.Tensor, save_path: str, 
                                    max_frames: int = 8, title_prefix: str = "DINO Reconstruction"):
        """
        Visualize reconstructed features using PCA projection (similar to visualize_features_pca).
        
        Args:
            features: Reconstructed features tensor
            save_path: Path to save visualization
            max_frames: Maximum number of frames to visualize
            title_prefix: Prefix for plot title
        """
        # Convert features to RGB using PCA
        features_rgb = convert_feature_to_rgb(features)
        
        # Move to CPU and convert to numpy
        if features_rgb.dim() == 5:  # [B, C, T, H, W]
            features_rgb = features_rgb[0]  # Remove batch dimension
        
        features_rgb = features_rgb.permute(1, 2, 3, 0).cpu().numpy()  # [T, H, W, C]
        
        n_frames = features_rgb.shape[0]
        n_frames_to_show = min(n_frames, max_frames)
        
        # Create visualization
        fig, axes = plt.subplots(1, n_frames_to_show, figsize=(2.5 * n_frames_to_show, 3))
        
        # Handle single frame case
        if n_frames_to_show == 1:
            axes = [axes]
        
        for i in range(n_frames_to_show):
            frame_rgb = features_rgb[i]
            
            # Normalize to [0, 1] for display
            frame_rgb = (frame_rgb - frame_rgb.min()) / (frame_rgb.max() - frame_rgb.min() + 1e-8)
            
            axes[i].imshow(frame_rgb)
            axes[i].set_title(f'Frame {i}')
            axes[i].axis('off')
        
        plt.suptitle(f'{title_prefix} (PCA Visualization)', fontsize=14)
        plt.tight_layout()
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"PCA visualization saved to {save_path}")
        plt.close()
        
        return fig
    
    def visualize_feature_channels(self, features: torch.Tensor, save_path: str,
                                 frame_idx: int = 0, channels_to_show: Optional[List[int]] = None):
        """
        Visualize specific feature channels (similar to visualize_feature_channels).
        
        Args:
            features: Feature tensor
            save_path: Path to save visualization  
            frame_idx: Which frame to visualize
            channels_to_show: List of channel indices to show
        """
        if features.dim() == 5:  # [B, C, T, H, W]
            features = features[0]  # Remove batch dimension
        
        features = features.cpu()
        c, t, h, w = features.shape
        
        # Select channels to show
        if channels_to_show is None:
            channels_to_show = [0, c//4, c//2, 3*c//4, c-1]
        
        channels_to_show = [ch for ch in channels_to_show if ch < c]
        n_channels = len(channels_to_show)
        
        fig, axes = plt.subplots(1, n_channels, figsize=(2.5 * n_channels, 3))
        
        # Handle single channel case
        if n_channels == 1:
            axes = [axes]
        
        # Show selected frame for selected channels
        for i, ch in enumerate(channels_to_show):
            channel_data = features[ch, frame_idx].numpy()
            im = axes[i].imshow(channel_data, cmap='viridis')
            axes[i].set_title(f'Channel {ch}')
            axes[i].axis('off')
            plt.colorbar(im, ax=axes[i], shrink=0.8)
        
        plt.suptitle(f'DINO Feature Channels (Frame {frame_idx})', fontsize=14)
        plt.tight_layout()
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Channel visualization saved to {save_path}")
        plt.close()
        
        return fig
    
    def process_token_file(self, token_path: str, output_dir: str, 
                         visualize_pca: bool = True, visualize_channels: bool = True,
                         max_crops: int = 7):
        """
        Process a single token file and create visualizations.
        
        Args:
            token_path: Path to .npy token file
            output_dir: Directory to save visualizations
            visualize_pca: Whether to create PCA visualizations
            visualize_channels: Whether to create channel visualizations
            max_crops: Maximum number of crops to process
        """
        # Load tokens
        tokens = self.load_tokens(token_path)
        print(f"Loaded tokens with shape: {tokens.shape}")
        
        # Get base filename
        base_name = Path(token_path).stem
        
        # Process multiple crops if available
        n_crops = tokens.shape[0]
        n_crops_to_process = min(n_crops, max_crops)
        
        for crop_idx in range(n_crops_to_process):
            print(f"Processing crop {crop_idx}/{n_crops_to_process}")
            
            try:
                # Detokenize
                reconstructed_features = self.detokenize_video(tokens, crop_idx)
                print(f"Reconstructed features shape: {reconstructed_features.shape}")
                
                # Create output subdirectory for this file
                file_output_dir = os.path.join(output_dir, base_name)
                os.makedirs(file_output_dir, exist_ok=True)
                
                # Create PCA visualization
                if visualize_pca:
                    pca_save_path = os.path.join(file_output_dir, f"crop_{crop_idx}_pca_reconstruction.png")
                    self.visualize_reconstructions_pca(
                        reconstructed_features, 
                        pca_save_path,
                        title_prefix=f"DINO Crop {crop_idx}"
                    )
                
                # Create channel visualization
                if visualize_channels:
                    channels_save_path = os.path.join(file_output_dir, f"crop_{crop_idx}_channels.png")
                    self.visualize_feature_channels(
                        reconstructed_features,
                        channels_save_path
                    )
                
            except Exception as e:
                print(f"Error processing crop {crop_idx}: {e}")
                continue
    
    def process_directory(self, tokens_root: str, output_dir: str, 
                         max_files_per_volume: int = 5, **kwargs):
        """
        Process all token files in directory structure.
        
        Args:
            tokens_root: Root directory containing vol_XX subdirectories
            output_dir: Directory to save all visualizations
            max_files_per_volume: Maximum files to process per volume
            **kwargs: Additional arguments for process_token_file
        """
        # Find all volume directories
        vol_dirs = sorted([d for d in os.listdir(tokens_root) 
                          if d.startswith('vol_') and os.path.isdir(os.path.join(tokens_root, d))])
        
        print(f"Found {len(vol_dirs)} volume directories")
        
        for vol_dir in tqdm(vol_dirs, desc="Processing volumes"):
            vol_path = os.path.join(tokens_root, vol_dir)
            vol_output_dir = os.path.join(output_dir, vol_dir)
            
            # Find all .npy files in this volume
            npy_files = sorted([f for f in os.listdir(vol_path) if f.endswith('.npy')])
            
            if not npy_files:
                print(f"No .npy files found in {vol_dir}")
                continue
            
            # Process subset of files
            files_to_process = npy_files[:max_files_per_volume]
            print(f"Processing {len(files_to_process)} files from {vol_dir}")
            
            for npy_file in files_to_process:
                token_path = os.path.join(vol_path, npy_file)
                try:
                    self.process_token_file(token_path, vol_output_dir, **kwargs)
                except Exception as e:
                    print(f"Error processing {token_path}: {e}")
                    continue

def main():
    parser = argparse.ArgumentParser(
        description="Visualize DINO token reconstructions",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process single file
  python dino_visualizer.py \\
    --config configs/dino_tokenizer.yaml \\
    --checkpoint checkpoints/dino_tokenizer.ckpt \\
    --token_file /path/to/tokens/vol_00/video.npy \\
    --output_dir ./visualizations

  # Process entire directory structure
  python dino_visualizer.py \\
    --config configs/dino_tokenizer.yaml \\
    --checkpoint checkpoints/dino_tokenizer.ckpt \\
    --tokens_root /path/to/tokens \\
    --output_dir ./visualizations \\
    --max_files_per_volume 10
        """
    )
    
    parser.add_argument(
        "--config", 
        type=str, 
        required=True,
        help="Path to model config file"
    )
    
    parser.add_argument(
        "--checkpoint", 
        type=str, 
        required=True,
        help="Path to model checkpoint"
    )
    
    parser.add_argument(
        "--tokens_root", 
        type=str,
        help="Root directory containing vol_XX subdirectories with .npy token files"
    )
    
    parser.add_argument(
        "--token_file", 
        type=str,
        help="Single token file to process (alternative to --tokens_root)"
    )
    
    parser.add_argument(
        "--output_dir", 
        type=str, 
        required=True,
        help="Directory to save visualizations"
    )
    
    parser.add_argument(
        "--device", 
        type=str, 
        default="cuda",
        help="Device to run inference on (default: cuda)"
    )
    
    parser.add_argument(
        "--max_files_per_volume", 
        type=int, 
        default=5,
        help="Maximum files to process per volume (default: 5)"
    )
    
    parser.add_argument(
        "--max_crops", 
        type=int, 
        default=3,
        help="Maximum crops to process per file (default: 3)"
    )
    
    parser.add_argument(
        "--no_pca", 
        action="store_true",
        help="Skip PCA visualizations"
    )
    
    parser.add_argument(
        "--no_channels", 
        action="store_true",
        help="Skip channel visualizations"
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    if not args.tokens_root and not args.token_file:
        parser.error("Either --tokens_root or --token_file must be specified")
    
    if args.tokens_root and args.token_file:
        parser.error("Cannot specify both --tokens_root and --token_file")
    
    # Check if files exist
    if not os.path.exists(args.config):
        parser.error(f"Config file not found: {args.config}")
    
    if not os.path.exists(args.checkpoint):
        parser.error(f"Checkpoint file not found: {args.checkpoint}")
    
    # Initialize visualizer
    print("Initializing DINO token visualizer...")
    visualizer = DinoTokenVisualizer(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        device=args.device
    )
    
    # Process files
    if args.token_file:
        # Single file processing
        print(f"Processing single file: {args.token_file}")
        visualizer.process_token_file(
            token_path=args.token_file,
            output_dir=args.output_dir,
            visualize_pca=not args.no_pca,
            visualize_channels=not args.no_channels,
            max_crops=args.max_crops
        )
    else:
        # Directory processing
        print(f"Processing directory structure: {args.tokens_root}")
        visualizer.process_directory(
            tokens_root=args.tokens_root,
            output_dir=args.output_dir,
            max_files_per_volume=args.max_files_per_volume,
            visualize_pca=not args.no_pca,
            visualize_channels=not args.no_channels,
            max_crops=args.max_crops
        )
    
    print("Processing complete!")

if __name__ == "__main__":
    main()

# cd my_VidTok/vidtok_v2/modules
# python feature_visualizer.py \
# --config /path/to/configs/dinov2_lr2_regmod_176_411_16807.yaml \
# --checkpoint /path/to/checkpoints/last.ckpt \
# --tokens_root /path/to/tokens/rgb_newt6_DINOv2-B14 \
# --output_dir ./visualizations_26 \
# --max_files_per_volume 5