# Copyright 2024 EPFL and Apple Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import os
import argparse
import time
import datetime
import copy
from pathlib import Path
import yaml
import json
import warnings
import random
from typing import Dict, List, Optional, Tuple
from torch import nn
# PyTorch & friends
import numpy as np
import torch
from fourm.utils import create_model
import csv
# Metrics -- FrechetInceptionDistance is FVDI3D's base class below, not used for FID itself
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics import MeanAbsoluteError, MeanSquaredError
from torchmetrics.image import PeakSignalNoiseRatio
# Tokenizers (text & image modalities)
from tokenizers import Tokenizer
from fourm.vq.vqvae import VQVAE
import sys
# vidtok/ and vidtok_v2/ hardcode absolute self-references to their own package
# name internally (e.g. `from vidtok_v2.modules.ema import ...`), so they need
# their common parent dir on sys.path rather than being importable via dotted
# third_party.X paths.
sys.path.append(os.path.join(os.path.dirname(__file__), 'third_party'))
from vidtok.scripts.inference_evaluate import load_model_from_config
from vidtok_v2.scripts.inference_evaluate_m import load_model_from_config_m
from huggingface_hub import hf_hub_download
os.environ['PYOPENGL_PLATFORM'] = 'egl'
from dataset_visualization.helper_functions import *
# 4M
from fourm.data.modality_info import MODALITY_INFO
from fourm.models.generate import GenerationSampler
from fourm.data.modality_transforms import VideoDetectionTransform
# FM itself is unused directly -- this import's side effect is what matters: fourm/models/fm.py
# registers all fm_* architectures (e.g. --model fm_large_24e_24d_swiglu_qknorm_nobias) via
# @register_model, which get_model()'s create_model() call looks up by name. Without this import,
# the registry is empty and create_model() can't find any architecture.
from fourm.models.fm import FM
# Data

from torch.utils.data import DataLoader
from fourm.data.fvd_multimodal_dataset import MultimodalVideoDataset, collate_multimodal_batch
from fourm.utils.plotting_utils import visualize_temporal_bboxes, decode_dict_text_modalities
from fourm.models.vclip_score_metrics import ViCLIPScore, UMTKineticsClassifier
# Local
import fourm.utils as utils
from fourm.models.generate import build_chained_generation_schedules
from fourm.utils.generation import batch_to_device

torch.set_grad_enabled(False)

# Set environment variables for full reproducibility
os.environ['PYTHONHASHSEED'] = str(0)  # Python hash seed

class I3DPretrained(nn.Module):
    def __init__(self, ckpt_path):
        super().__init__()
        self.i3d = torch.jit.load(ckpt_path).eval()
        # following the stylganv original pytorch version: https://github.com/universome/stylegan-v/blob/3fecd69c602e1cda204357201461c0fb0a634909/src/metrics/frechet_video_distance.py#L23
        # set resize=True, but rescale=False, since we scale
        self._kwargs = dict(rescale=False, resize=True, return_features=True)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        # due to torchmetrics not putting input on cuda at init
        device = next(iter(self.i3d.parameters())).device
        input = input.to(device)

        # assume [0, 1] input for compatibility with other torchmetrics
        # [0, 1] -> [-1, 1]
        input = (input - 0.5) * 2

        return self.i3d(x=input.contiguous(), **self._kwargs)


class FVDI3D(FrechetInceptionDistance):
    def __init__(
        self,
        i3d_ckpt_path: str,
        reset_real_features: bool = True,
        normalize: bool = False,
        input_img_size: tuple[int, int, int, int] = (3, 17, 128, 128),
        **kwargs,
    ):
        i3d = I3DPretrained(i3d_ckpt_path)
        super().__init__(i3d, reset_real_features, normalize, input_img_size, **kwargs)


def get_args(args=None):
    config_parser = parser = argparse.ArgumentParser(description='Generation Config', add_help=False)
    parser.add_argument('-c', '--config', default='', type=str, metavar='FILE',
                       help='YAML config file specifying default arguments')

    parser = argparse.ArgumentParser('Video-4M generation script', add_help=False)

    parser.add_argument('--run_name', type=str, default='auto')

    
    # Generation parameters

    parser.add_argument('--cond_domains_user', default='caption', type=str,
                        help='Conditioning domain names, separated by hyphen (default: %(default)s)')
    parser.add_argument('--partial_conditioning_tokens', default=None, type=int,
                        help='GT frames tokens as condition')
    parser.add_argument(
        '--use_chaining',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Generate via chaining through intermediate modalities, instead of generating the target modality directly.'
    )
    parser.add_argument(
        '--partial_conditioning',
        action='store_true',
        help='Condition on a partial (e.g. first-frame) view of a target modality instead of full conditioning.'
    )
    parser.add_argument(
        '--should_complete_partial_conditioned_modalities',
        action='store_true',
        help='should complete predicting the modality which is partially given as conditioning'
    )
    parser.add_argument('--calculate_metrics', action=argparse.BooleanOptionalAction, default=True,
                        help='Compute and log generation/reconstruction metrics (FVD, MAE, MSE, PSNR, alignment).')
    parser.add_argument('--my_custom_chain', default='transcription-det-siglip-dinov2-opticalflow-normal-depth-rgb', type=str,
                        help='Target domain names, separated by hyphen. (default: %(default)s)')
    parser.add_argument('--decoding_steps', default='0-0-50-20-30-30-30-100', type=str,
                        help='Number of decoding steps for each target modality. (default: %(default)s)')
    parser.add_argument('--tokens_per_target', default='0-0-980-1280-1280-1280-1280-1280', type=str,
                        help='Number of tokens for each target modality. (default: %(default)s)')
    parser.add_argument('--token_decoding_schedules', default='0-0-linear-linear-linear-linear-linear-linear', type=str,
                        help='Token decoding schedules for each target modality. (default: %(default)s)')
    parser.add_argument('--autoregression_schemes',
                        default='autoregressive-autoregressive-roar-roar-roar-roar-roar-roar', type=str,
                        help='Scheme of autoregressive generation for each target modality. "maskgit", "roar" or "autoregressive" (default: %(default)s)')
    parser.add_argument('--temps', default='3.0-2.0-1.0-3.0-0.2-0.5-0.5-0.1', type=str,
                        help='Starting temperature for each target modality. (default: %(default)s)')
    parser.add_argument('--save_all_visuals', action=argparse.BooleanOptionalAction, default=False,
                        help='Save every generated sample to disk, instead of only the first --num_log_videos.')
    parser.add_argument('--temp_schedules',
                        default='constant-constant-constant-constant-constant-constant-constant-constant', type=str,
                        help='Temperature schedules for each target modality. (default: %(default)s)')
    parser.add_argument('--cfg_scales', default='1.0-1.0-2.0-3.0-2.0-2.0-2.0-2.0', type=str,
                        help='Classifier-free guidance scales for each target modality. (default: %(default)s)')
    parser.add_argument('--cfg_schedules',
                        default='constant-constant-constant-constant-constant-constant-constant-constant', type=str,
                        help='Classifier-free guidance schedules for each target modality. (default: %(default)s)')
    parser.add_argument('--cfg_grow_conditioning', action='store_true',
                        help='After every completed modality, add them to classifier-free guidance conditioning.')
    parser.add_argument('--no_cfg_grow_conditioning', action='store_false', dest='cfg_grow_conditioning',
                        help='Perform classifier-free guidance only on initial conditioning.')
    parser.set_defaults(cfg_grow_conditioning=True)
    parser.add_argument('--top_p', default=0.8, type=float,
                        help='top_p > 0.0: Keep the top tokens with cumulative probability >= top_p (a.k.a. nucleus filtering) (default: %(default)s)')
    parser.add_argument('--top_k', default=0.0, type=float,
                        help='top_k > 0: Keep only top k tokens with highest probability (a.k.a. top-k filtering) (default: %(default)s)')

    # Script parameters
    parser.add_argument('--num_variations', default=1, type=int,
                        help='Number of variations to generate from each sample. (default: %(default)s)')
    parser.add_argument('--seed', default=0, type=int, help='Random seed ')

    # Tokenizer settings
    parser.add_argument('--spatial-resize-mode', default='interpolate', type=str,
                        )
    parser.add_argument('--temporal-stride', default=2, type=int,
                        )
    parser.add_argument(
        "--temporal-crop",
        type=str,
        default="last",
        choices=["none", "first", "middle", "last"],
        help="Temporal crop mode when T does not match num-frames",
    )

    parser.add_argument('--vidtok_tokenizer_id', default='vidtok_fsq_causal_488_32768', type=str,
                        help='Config name (under tokenization_scripts/configs/) shared by the rgb/depth/normal/'
                             'opticalflow tokenizers (default: %(default)s)')
    parser.add_argument('--rgb_ckpt_path', default=None, type=str,
                        help='RGB tokenizer checkpoint. If not set, downloaded automatically from the Hub.')
    parser.add_argument('--normal_ckpt_path', default=None, type=str,
                        help='Normal tokenizer checkpoint. If not set, downloaded automatically from the Hub.')
    parser.add_argument('--opticalflow_ckpt_path', default=None, type=str,
                        help='Optical flow tokenizer checkpoint. If not set, downloaded automatically from the Hub.')
    parser.add_argument('--depth_ckpt_path', default=None, type=str,
                        help='Depth tokenizer checkpoint. If not set, downloaded automatically from the Hub.')
    parser.add_argument('--vjepa2_config_path',
                        default='tokenization_scripts/configs/vjepa_l1_176_211_16807.yaml',
                        type=str, help='V-JEPA 2 feature-map tokenizer config path (default: %(default)s)')
    parser.add_argument('--vjepa2_ckpt_path', default=None, type=str,
                        help='V-JEPA 2 feature-map tokenizer checkpoint. If not set, downloaded automatically from the Hub.')
    parser.add_argument('--dinov2_config_path',
                        default='tokenization_scripts/configs/dinov2_l1_176_411_16807.yaml',
                        type=str, help='DINOv2 feature-map tokenizer config path (default: %(default)s)')
    parser.add_argument('--dinov2_ckpt_path', default=None, type=str,
                        help='DINOv2 feature-map tokenizer checkpoint. If not set, downloaded automatically from the Hub.')
    parser.add_argument('--siglip2_config_path',
                        default='tokenization_scripts/configs/siglip_ens_176_411_16807.yaml',
                        type=str, help='SigLIP 2 feature-map tokenizer config path (default: %(default)s)')
    parser.add_argument('--siglip2_ckpt_path', default=None, type=str,
                        help='SigLIP 2 feature-map tokenizer checkpoint. If not set, downloaded automatically from the Hub.')
    parser.add_argument('--human_poses_tokenizer_id', default='EPFL-VILAB/4M_tokenizers_human-poses_1k_8', type=str,
                        help='HuggingFace Hub ID for the human-poses tokenizer (default: %(default)s)')
    parser.add_argument('--i3d_ckpt_path', required=True, type=str,
                        help='Path to the I3D torchscript checkpoint used for the FVD metric. See README_EVALUATION.md '
                             'for where to download it from.')
    parser.add_argument('--umt_ckpt_path', default=None, type=str,
                        help='Path to the UMT-Kinetics-600 checkpoint used for the class-to-video alignment metric '
                             '(only needed when --cond_domains_user class). If not set, downloaded automatically '
                             'from the (gated) OpenGVLab/UMT Hub repo -- see README_EVALUATION.md.')

    # Model parameters
    parser.add_argument('--model', default=None, type=str, metavar='MODEL',
                        help='4M model: Hugging Face Hub ID, or path to local safetensors checkpoint (default: %(default)s)')
    parser.add_argument('--patch_size', default=16, type=int,
                        help='Base patch size for image-like modalities (default: %(default)s)')

    parser.add_argument('--dtype', type=str, default='float32',
                        choices=['float16', 'bfloat16', 'float32', 'bf16', 'fp16', 'fp32'],
                        help='Data type (default: %(default)s')
    # Data
    parser.add_argument('--total_videos_to_sample', type=int, default=500)
    parser.add_argument('--batch_size', type=int, default=5)
    parser.set_defaults(batch_size=6)
    parser.add_argument('--text_tokenizer_path',
                        default='fourm/utils/tokenizer/trained/text_tokenizer_4m_wordpiece_30k_video_2500_sentinel_tokens.json',
                        help="Path to trained text tokenizer")
    parser.add_argument('--min_input_tokens', type=int, default=None,
                        help="Minimum token budget for the input (None to set it to num_input_tokens)")
    parser.add_argument('--min_target_tokens', type=int, default=None,
                        help="Minimum token budget for the target (None to set it to num_target_tokens)")
    parser.add_argument('--data_path', required=True,
                        help='Root of a K600-MM-layout dataset (see README_DATA.md for how to set one up), '
                             'e.g. /path/to/k600-mm. The test split is evaluated. For --seed 0/1/2, the fixed '
                             '2000-clip subset under assets/eval_seed_videos/ is used instead of a random sample, '
                             'for reproducible comparisons across runs.')
    parser.add_argument('--data_name', default='', type=str,
                        help='Name of dataset, used for wandb and output folder. (default: %(default)s)')
    parser.add_argument('--num_workers', default=1, type=int)
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem', help='')
    parser.set_defaults(pin_mem=True)
    parser.add_argument('--model_path', required=True, type=str,
                        help='Path to the trained Video-4M checkpoint (.pth, containing a "model" key).')
    parser.add_argument('--label_map_path', default='assets/label_map_600.txt', type=str,
                        help='Path to a text file mapping Kinetics-600 class index (line number) to class name. '
                             'Only used for class-conditioned generation (--cond_domains_user class); if not '
                             'set, the class_condition modality is rendered with its raw integer index instead.')

    # Evaluation
    parser.add_argument('--num_register_tokens', default=0, type=int,
                        help='Number of register tokens to add to encoder (default: %(default)s)')
    parser.add_argument('--prefix', default='tok_video_rgb', type=str,
                        help='Prefix used for logged/saved metric names and output files (default: %(default)s)')
    # Misc.
    parser.add_argument('--name', default='', type=str,
                        help='wandb and folder name (default: %(default)s)')
    parser.add_argument('--sr_name', default='', type=str,
                        help='SR wandb and folder name (default: %(default)s)')
    parser.add_argument('--output_dir', default='./experment_1_visuals',
                        help='Path where to save, empty for no saving')
    parser.add_argument('--num_log_videos', default=2,
                        help='Number of images to log (default: %(default)s)')
    parser.add_argument('--save_all_outputs', action='store_true',
                        help='Save all conditioning and target modalities for all drawn samples as individual files.')
    parser.add_argument('--no_save_all_outputs', action='store_false', dest='save_all_outputs',
                        help='Do not save any outputs.')
    parser.set_defaults(save_all_outputs=False)

    # Wandb logging
    parser.add_argument('--log_wandb', default=False, action='store_true',
                        help='Log training and validation metrics to wandb')
    parser.add_argument('--no_log_wandb', action='store_false', dest='log_wandb')
    parser.set_defaults(log_wandb=False)
    parser.add_argument('--wandb_project', default=None, type=str,
                        help='Project name on wandb')
    parser.add_argument('--wandb_entity', default=None, type=str,
                        help='User or team name on wandb')
    parser.add_argument('--wandb_run_name', default=None, type=str,
                        help='Run name on wandb')
    parser.add_argument('--wandb_mode', default='online', type=str,
                        help='Wandb mode')
    parser.add_argument('--show_user_warnings', default=False, action='store_true')

    # GPU / Distributed parameters
    parser.add_argument('--device', default='cuda',
                        help='Device to use for training / testing')
    parser.add_argument('--dist_gen', action='store_true', default=False,
                        help='Enabling distributed generation')
    parser.add_argument('--no_dist_gen', action='store_false', dest='dist_gen',
                        help='Disabling distributed generation')
    parser.set_defaults(dist_gen=True)
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')

    # Parse config file if there is one
    args_config, remaining = config_parser.parse_known_args(args)

    if args_config.config:
        with open(args_config.config, 'r') as f:
            cfg = yaml.safe_load(f)
            parser.set_defaults(**cfg)

    # The main arg parser parses the rest of the args, the usual
    # defaults will have been overridden if config file specified.
    args = parser.parse_args(remaining)

    # Add the config paths if given
    args.config_path = args_config.config

    return args


def get_all_file_paths(root_folder):
    file_paths = []
    for dirpath, _, filenames in os.walk(root_folder):
        for filename in filenames:
            full_path = os.path.join(dirpath, filename)
            file_paths.append(full_path)
    return file_paths


EVAL_SEED_VIDEOS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'assets', 'eval_seed_videos')


def get_eval_video_paths(args):
    """Seeds 0/1/2 use the fixed 2000-clip test subsets under assets/eval_seed_videos/ (one per seed)
    instead of a random sample, so results are directly comparable across models/runs. Any other seed
    falls back to randomly sampling from the full K600-MM test split under --data_path."""
    if args.base_seed in (0, 1, 2):
        seed_file = os.path.join(EVAL_SEED_VIDEOS_DIR, f'seed_{args.base_seed}_2k_test_files.txt')
        with open(seed_file) as f:
            rel_paths = [line.strip() for line in f if line.strip()]
        video_paths = [os.path.join(args.data_path, rel_path) for rel_path in rel_paths]
        return video_paths[:args.total_videos_to_sample]
    else:
        video_paths = get_all_file_paths(os.path.join(args.data_path, 'test', 'tok_video_rgb@128'))
        return random.Random(args.base_seed).sample(video_paths, min(args.total_videos_to_sample, len(video_paths)))


def get_model(args, modality_info):
    """Creates and returns model from arguments
    """
    print(f"Creating model: {args.model} for modalities {list(modality_info.keys())}")

    encoder_embeddings = {}
    for mod in args.in_domains:
        info = modality_info[mod]
        if info.get("encoder_embedding", None) is not None:
            if info["type"] == "img":
                image_size, patch_size = info.get('input_size', args.input_size), info.get('patch_size',
                                                                                           args.patch_size)
                encoder_embeddings[mod] = info["encoder_embedding"](patch_size=patch_size, image_size=image_size)
            else:
                encoder_embeddings[mod] = info["encoder_embedding"]()

    decoder_embeddings = {}
    for mod in args.out_domains:
        info = modality_info[mod]
        if info.get("decoder_embedding", None) is not None:
            if info["type"] == "img":
                image_size, patch_size = info.get('input_size', args.input_size), info.get('patch_size',
                                                                                           args.patch_size)
                decoder_embeddings[mod] = info["decoder_embedding"](patch_size=patch_size, image_size=image_size)
            else:
                decoder_embeddings[mod] = info["decoder_embedding"]()

    model = create_model(
        args.model,
        encoder_embeddings=encoder_embeddings,
        decoder_embeddings=decoder_embeddings,
        modality_info=modality_info,
        num_register_tokens=args.num_register_tokens,
    )

    return model



def string_to_list(input_string, dtype=float, delim='-'):
    """
    Convert a string separated by hyphens into a list of a given data type,
    replacing invalid values with None.

    Args:
        input_string (str): The input string to convert.
        dtype (type): The target data type for conversion. Default is float.
        delim (str): The delimiter used to separate values in the string. Default is '-'.

    Returns:
        list: A list of values in the specified data type or None for invalid values.
    """
    if input_string is None:
        return [None]

    if isinstance(input_string, float) or isinstance(input_string, int):
        return [input_string]

    def try_cast(item, dtype):
        try:
            converted = dtype(item)
            if dtype == str and converted == "0":
                return None
            else:
                return dtype(item)
        except ValueError:
            return None

    return [try_cast(item, dtype) for item in input_string.split(delim)]





TOKENIZERS_REPO = "EPFL-VILAB/Video-4M-tokenizers"
TOKENIZER_HUB_SUBFOLDER = {
    "rgb": "rgb", "depth": "depth", "normal": "surface-normals", "opticalflow": "opticalflow",
    "dinov2": "dinov2", "siglip2": "siglip-2", "vjepa2": "v-jepa-2",
}


def load_tokenizers(args, device):
    def ckpt_path(task, explicit_path):
        return explicit_path or hf_hub_download(repo_id=TOKENIZERS_REPO, filename=f"{TOKENIZER_HUB_SUBFOLDER[task]}/ckpt.ckpt")

    # rgb/normal/opticalflow/depth all share one vidtok config, differing only by checkpoint
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "tokenization_scripts", "configs", f"{args.vidtok_tokenizer_id}.yaml")

    model_tokenizer_rgb = load_model_from_config(cfg_path, ckpt_path("rgb", args.rgb_ckpt_path))
    model_tokenizer_rgb.to(device).eval().float()
    model_tokenizer_normal = load_model_from_config(cfg_path, ckpt_path("normal", args.normal_ckpt_path))
    model_tokenizer_normal.to(device).eval().float()
    model_tokenizer_opticalflow = load_model_from_config(cfg_path, ckpt_path("opticalflow", args.opticalflow_ckpt_path))
    model_tokenizer_opticalflow.to(device).eval().float()
    model_tokenizer_depth = load_model_from_config(cfg_path, ckpt_path("depth", args.depth_ckpt_path))
    model_tokenizer_depth.to(device).eval().float()

    human_pose_tokenizer = VQVAE.from_pretrained(args.human_poses_tokenizer_id).eval().to(device)

    # Feature-map tokenizers each have their own architecture, so their own config + checkpoint
    tokenizer_model_dinov2 = load_model_from_config_m(args.dinov2_config_path, ckpt_path("dinov2", args.dinov2_ckpt_path))
    tokenizer_model_dinov2.to(args.device).eval().float()
    tokenizer_model_vjepa = load_model_from_config_m(args.vjepa2_config_path, ckpt_path("vjepa2", args.vjepa2_ckpt_path))
    tokenizer_model_vjepa.to(args.device).eval().float()
    tokenizer_model_siglipv2 = load_model_from_config_m(args.siglip2_config_path, ckpt_path("siglip2", args.siglip2_ckpt_path))
    tokenizer_model_siglipv2.to(args.device).eval().float()


    # Modality config for decoding
    n_recon_frames_vjepa = 17 // 2
    n_recon_frames_others = 17

    MODALITY_CONFIG = {
        'tok_video_depth@128': {
            'tokenizer': model_tokenizer_depth,
            'frames': 5,
            'requires_decoding': True,
            'output_key': 'tok_video_depth@128_detokenized'
        },
        'tok_video_opticalflow@128': {
            'tokenizer': model_tokenizer_opticalflow,
            'frames': 5,
            'requires_decoding': True,
            'output_key': 'tok_video_opticalflow@128_detokenized',
            'post_process': lambda x: torch.tensor(convert_raw_optical_flow(np.array(x), bound=20))
        },
        'tok_video_normal@128': {
            'tokenizer': model_tokenizer_normal,
            'frames': 5,
            'requires_decoding': True,
            'output_key': 'tok_video_normal@128_detokenized'
        },
        'tok_video_rgb@128': {
            'tokenizer': model_tokenizer_rgb,
            'frames': 5,
            'requires_decoding': True,
            'output_key': 'tok_video_rgb@128_detokenized'
        },
        'tok_video_vjepa@256': {
            'tokenizer': tokenizer_model_vjepa,
            'frames': n_recon_frames_vjepa,
            'requires_pca': True,
            'output_key': 'tok_video_vjepa@256_detokenized',
        },
        'tok_video_dinov2@224': {
            'tokenizer': tokenizer_model_dinov2,
            'frames': n_recon_frames_others,
            'requires_pca': True,
            'output_key': 'tok_video_dinov2@224_detokenized',
        },
        'tok_video_siglipv2@224': {
            'tokenizer': tokenizer_model_siglipv2,
            'frames': n_recon_frames_others,
            'requires_pca': True,
            'output_key': 'tok_video_siglipv2@224_detokenized'
        },
        'human_poses': {
            'tokenizer': human_pose_tokenizer,
        },
    }

    return MODALITY_CONFIG

def setup_modality_info(args):
    # Global modality info
    modality_info = {mod: MODALITY_INFO[mod] for mod in args.all_domains}

    # Max tokens
    for mod in modality_info:
        image_size, patch_size = modality_info[mod].get('input_size', args.input_size), modality_info[mod].get(
            'patch_size', args.patch_size)
        num_patches = (image_size // patch_size) ** 2
        if modality_info[mod]['type'] == 'img':
            if 'tok_video_vjepa' in mod:
                modality_info[mod]['max_tokens'] = 1024  # TODO: need to make it adaptive later on
            elif 'tok_video' in mod:
                # compression by 4 in temporal + causal
                assert args.total_frames_to_be_extracted % 2 != 0, 'for causal tokenizers, number of frames must be odd'
                modality_info[mod]['max_tokens'] = num_patches * (
                            ((args.total_frames_to_be_extracted) // 4) + 1)  # here we need to make it adaptive 1280:
            elif 'video_rgb' in mod:
                modality_info[mod]['max_tokens'] = num_patches * ((args.total_frames_to_be_extracted) // 4)

    return modality_info


def setup_data(args):
    # Set number of tokens for the sampling
    if args.min_input_tokens is None:
        args.min_input_tokens = args.num_input_tokens
    if args.min_target_tokens is None:
        args.min_target_tokens = args.num_target_tokens

    # Load text tokenizer
    text_tokenizer = Tokenizer.from_file(args.text_tokenizer_path)

    print(f"Loading data config from: {args.data_config}")
    with open(args.data_config, "r") as f:
        data_config = yaml.safe_load(f)

    # Train
    train_config = data_config['train']['datasets']

    # All input and output domains from potentially multiple datasets
    args.in_domains = sorted(set.union(*[set(cfg['in_domains'].split('-')) for cfg in train_config.values()]))
    args.out_domains = sorted(set.union(*[set(cfg['out_domains'].split('-')) for cfg in train_config.values()]))
    args.all_domains = sorted(list(set(args.in_domains) | set(args.out_domains)))

    # Set up shared modality info
    modality_info = setup_modality_info(args)

    # Initialize (multiple) train loaders
    # Each train loader needs to be split by node if there are multiple
    if any([cfg['data_path'].startswith('s3') for cfg in train_config.values()]):
        utils.s3_utils.override_wds_s3_tar_loading(args.s3_data_endpoint, args.s3_multipart_threshold_mb,
                                                   args.s3_multipart_chunksize_mb, args.s3_max_io_queue)

    return modality_info, text_tokenizer

def create_dataloader(
        video_paths: List[str],
        cond_domains: List[str],
        target_domains: List[str],
        partial_conditioning_tokens: List[Optional[int]],
        should_complete_partial_conditioned_modalities: bool,
        partial_conditioning: bool,
        text_tokenizer,
        detection_transforms,
        modality_info: Dict,
        label_map_path: str,
        special_tokens_det_names: List[str],
        special_tokens_transcription_names: List[str],
        mask_special_tokens: bool,
        device: str = 'cuda',
) -> DataLoader:
    """Create batched dataloader"""

    dataset = MultimodalVideoDataset(
        video_paths=video_paths,
        cond_domains=cond_domains,
        target_domains=target_domains,
        partial_conditioning_tokens=partial_conditioning_tokens,
        should_complete_partial_conditioned_modalities=should_complete_partial_conditioned_modalities,
        partial_conditioning=partial_conditioning,
        text_tokenizer=text_tokenizer,
        detection_transforms=detection_transforms,
        modality_info=modality_info,
        label_map_path=label_map_path,
        special_tokens_det_names=special_tokens_det_names,
        special_tokens_transcription_names=special_tokens_transcription_names,
        mask_special_tokens=mask_special_tokens,
        device=device,
    )

    return dataset


def main(args):
    args = copy.deepcopy(args)
    utils.init_distributed_mode(args)

    device = torch.device(args.device)

    # Fix the seed for reproducibility
    base_seed = args.seed  # Save original seed for reproducible generation across GPU counts
    args.base_seed = base_seed  # Store in args for use in generate function
    args.seed = args.seed + utils.get_rank()  # Rank-specific seed for any distributed operations
    torch.manual_seed(base_seed)
    np.random.seed(base_seed)
    random.seed(base_seed)
    torch.cuda.manual_seed(base_seed)
    torch.cuda.manual_seed_all(base_seed)
    torch.backends.cudnn.benchmark = True

    if not args.show_user_warnings:
        warnings.filterwarnings("ignore", category=UserWarning)

    if args.dtype in ['float16', 'fp16']:
        dtype = torch.float16
    elif args.dtype in ['bfloat16', 'bf16']:
        dtype = torch.bfloat16
    elif args.dtype in ['float32', 'fp32']:
        dtype = torch.float32
    else:
        raise ValueError(f"Invalid dtype: {args.dtype}")

    if args.data_name == 'auto':
        args.data_name = Path(args.data_config_path).stem
    if args.name == 'auto':
        args.name = Path(args.gen_config_path).stem
    if args.sr_name == 'auto':
        args.sr_name = Path(args.sr_config_path).stem

    # Output directory
    args.output_dir = os.path.join(args.output_dir, args.data_name, f'{args.name}--{args.sr_name}' if args.sr_name else args.name)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # Prepare args
    delim = '-'
    # our own logic to define generation parameters
    partial_conditioning = args.partial_conditioning
    should_complete_partial_conditioned_modalities = args.should_complete_partial_conditioned_modalities
    cond_domains_user = (list(string_to_list(args.cond_domains_user, dtype=str, delim=delim)))
    partial_conditioning_tokens = [args.partial_conditioning_tokens]
    use_chaining = args.use_chaining
    my_custom_chain = (list(string_to_list(args.my_custom_chain, dtype=str, delim=delim)))
    if not partial_conditioning:
        my_custom_chain = list(dict.fromkeys(cond_domains_user + my_custom_chain))
    else:
        my_custom_chain = list(dict.fromkeys(my_custom_chain))

    if not use_chaining:
        my_custom_chain = [my_custom_chain[-1]]

    autoregression_schemes = (list(string_to_list(args.autoregression_schemes, dtype=str, delim=delim)))
    if len(autoregression_schemes) != len(my_custom_chain):
        autoregression_schemes = ['dummy'] + (list(string_to_list(args.autoregression_schemes, dtype=str, delim=delim)))
        decoding_steps = ['dummy'] + (list(string_to_list(args.decoding_steps, dtype=int, delim=delim)))
        tokens_per_target_intermediate_modalities = ['dummy'] + (list(string_to_list(args.tokens_per_target, dtype=int, delim=delim)))
        temps = ['dummy'] + (list(string_to_list(args.temps, dtype=float, delim=delim)))
        temp_schedules = ['dummy'] + (list(string_to_list(args.temp_schedules, dtype=str, delim=delim)))
        cfg_schedules = ['dummy'] + (list(string_to_list(args.cfg_schedules, dtype=str, delim=delim)))
        token_decoding_schedules = ['dummy'] + (list(string_to_list(args.token_decoding_schedules, dtype=str, delim=delim)))
        cfg_scales = ['dummy'] + (list(string_to_list(args.cfg_scales, dtype=float, delim=delim)))
    else:
        decoding_steps = (list(string_to_list(args.decoding_steps, dtype=int, delim=delim)))
        tokens_per_target_intermediate_modalities =  (list(string_to_list(args.tokens_per_target, dtype=int, delim=delim)))
        temps = (list(string_to_list(args.temps, dtype=float, delim=delim)))
        temp_schedules =  (list(string_to_list(args.temp_schedules, dtype=str, delim=delim)))
        cfg_schedules = (list(string_to_list(args.cfg_schedules, dtype=str, delim=delim)))
        token_decoding_schedules = (list(string_to_list(args.token_decoding_schedules, dtype=str, delim=delim)))
        cfg_scales =  (list(string_to_list(args.cfg_scales, dtype=float, delim=delim)))

    CONFIGS = {  # these
        'siglip': 'tok_video_siglipv2@224',
        'dinov2': 'tok_video_dinov2@224',
        'vjepa': 'tok_video_vjepa@256',
        'caption': 'caption',
        'transcription': 'transcription',
        'det': 'det',
        'depth': 'tok_video_depth@128',
        'normal': 'tok_video_normal@128',
        'opticalflow': 'tok_video_opticalflow@128',
        'rgb': 'tok_video_rgb@128',
        'human_poses': 'human_poses',
        'class': 'class_condition',
    }

    cond_domains = [CONFIGS[key] for key in cond_domains_user]
    target_domains = [CONFIGS[key] for key in my_custom_chain]

    # Pop conditioning domains if needed
    if not partial_conditioning:
        (
            target_domains,
            autoregression_schemes,
            decoding_steps,
            token_decoding_schedules,
            temps,
            temp_schedules,
            cfg_scales,
            cfg_schedules,
            tokens_per_target_intermediate_modalities,
            _
        ) = pop_conditioning_domain(
            cond_domains,
            target_domains,
            partial_conditioning_tokens,
            should_complete_partial_conditioned_modalities,
            autoregression_schemes,
            decoding_steps,
            token_decoding_schedules,
            temps,
            temp_schedules,
            cfg_scales,
            cfg_schedules,
            tokens_per_target_intermediate_modalities
        )
    else:
        (
            target_domains,
            autoregression_schemes,
            decoding_steps,
            token_decoding_schedules,
            temps,
            temp_schedules,
            cfg_scales,
            cfg_schedules,
            tokens_per_target_intermediate_modalities,
            _
        ) = pop_conditioning_domain(
            cond_domains,
            target_domains,
            partial_conditioning_tokens,
            should_complete_partial_conditioned_modalities,
            autoregression_schemes,
            decoding_steps,
            token_decoding_schedules,
            temps,
            temp_schedules,
            cfg_scales,
            cfg_schedules,
            tokens_per_target_intermediate_modalities
        )
    # Generation parameters
    args.cond_domains = cond_domains
    args.target_domains = target_domains
    # change tokens per intermediate modalities, based on input tokens conditioning
    for single_conditioning_domain, single_conditioning_tokens in zip(args.cond_domains, partial_conditioning_tokens):
        if single_conditioning_tokens is not None and single_conditioning_domain not in ['det', 'caption', 'transcription', 'human_poses']:
            total_tokens_for_the_modality = tokens_per_target_intermediate_modalities[
                target_domains.index(single_conditioning_domain)]
            remaining_tokens_to_be_predicted = total_tokens_for_the_modality - single_conditioning_tokens
            tokens_per_target_intermediate_modalities[target_domains.index(single_conditioning_domain)] = remaining_tokens_to_be_predicted
        # otherwise just keep the same number as it is.

    args.tokens_per_target = tokens_per_target_intermediate_modalities
    args.autoregression_schemes = autoregression_schemes
    args.decoding_steps = decoding_steps
    args.token_decoding_schedules = token_decoding_schedules
    args.temps = temps
    args.temp_schedules = temp_schedules
    args.cfg_scales = cfg_scales
    args.cfg_schedules = cfg_schedules

    # also create the record for later saving
    # Create list of records
    # Get the length of lists (excluding conditioning domain)
    # Prepare data rows
    rows = []
    for i in range(len(my_custom_chain)):
        if i == 0:
            # First row: conditioning domain with None for other parameters
            row = {
                'domain': my_custom_chain[i],
                'decoding_steps': None,
                'temperature': None,
                'cfg_scale': None,
                'tokens_per_target': None,
                'top_p': args.top_p,
                'top_k': args.top_k,
                'autoregression_scheme': None,
                'token_decoding_schedule': None,
                'temp_schedule': None,
                'cfg_schedule': None
            }
        else:
            # Subsequent rows: target domains with corresponding hyperparameters
            idx = i - 1  # Adjust index for hyperparameter lists
            row = {
                'domain': my_custom_chain[i],
                'decoding_steps': args.decoding_steps[idx] if idx < len(args.decoding_steps) else None,
                'temperature': args.temps[idx] if idx < len(args.temps) else None,
                'cfg_scale': args.cfg_scales[idx] if idx < len(args.cfg_scales) else None,
                'tokens_per_target': args.tokens_per_target[idx] if idx < len(args.tokens_per_target) else None,
                'top_p': args.top_p,
                'top_k': args.top_k,
                'autoregression_scheme': args.autoregression_schemes[idx] if idx < len(
                    args.autoregression_schemes) else None,
                'token_decoding_schedule': args.token_decoding_schedules[idx] if idx < len(
                    args.token_decoding_schedules) else None,
                'temp_schedule': args.temp_schedules[idx] if idx < len(args.temp_schedules) else None,
                'cfg_schedule': args.cfg_schedules[idx] if idx < len(args.cfg_schedules) else None
            }
        rows.append(row)
        fieldnames = ['domain', 'decoding_steps', 'temperature', 'cfg_scale',
                      'tokens_per_target', 'top_p', 'top_k', 'autoregression_scheme',
                      'token_decoding_schedule', 'temp_schedule', 'cfg_schedule']

    # Load image tokenizers
    MODALITY_CONFIG = load_tokenizers(args, device)

    # Load model & define sampler
    # Setup data and model (same as before)
    modality_info, text_tokenizer = setup_data(args)
    model = get_model(args, modality_info).to(device).eval() # evaluation mode
    print("Loading weights from:", args.model_path)
    state_dict = torch.load(args.model_path, weights_only=False)["model"]
    state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}
    msg = model.load_state_dict(state_dict, strict=True)  # should throw an error if loading any other weights
    print(msg)
    gen_sampler= GenerationSampler(model)

    # Get dataset
    num_tasks = utils.get_world_size()
    global_rank = utils.get_rank()
    subset_raw_video_paths = get_eval_video_paths(args)
    # Setup detection transforms
    detection_transforms = VideoDetectionTransform(
        det_threshold=0.2,
        det_max_instances=None,
        bbox_order='dist_to_orig',
        coord_bins=1000,
        min_visibility=0.0
    )
    # Setup generation configuration (same as before)
    special_tokens_det_names = [f'[FRAME_{i}]' for i in range(1, 18)]
    special_tokens_transcription_names = ["[SEC_1]", "[SEC_2]", "[SEC_3]", "[SEC_4]"]
    mask_special_tokens = False
    dataset = create_dataloader(
        video_paths=subset_raw_video_paths,
        cond_domains=cond_domains,
        target_domains=target_domains,
        partial_conditioning_tokens=partial_conditioning_tokens,
        should_complete_partial_conditioned_modalities=should_complete_partial_conditioned_modalities,
        partial_conditioning=partial_conditioning,
        text_tokenizer=text_tokenizer,
        detection_transforms=detection_transforms,
        modality_info=modality_info,
        label_map_path=args.label_map_path,
        special_tokens_det_names=special_tokens_det_names,
        special_tokens_transcription_names=special_tokens_transcription_names,
        mask_special_tokens=mask_special_tokens,
    )
    # dataset = get_dataset(args, text_tokenizer)
    if args.dist_gen:
        if len(dataset) % num_tasks != 0:
            print('Warning: Enabling distributed evaluation with an eval dataset not divisible by process number. '
                'This will slightly alter validation results as extra duplicate entries are added to achieve '
                'equal num of samples per-process.')
        data_sampler = torch.utils.data.DistributedSampler(
            dataset, num_replicas=num_tasks, rank=global_rank, shuffle=False)
    else:
        data_sampler = torch.utils.data.SequentialSampler(dataset)
    data_loader = torch.utils.data.DataLoader(
        dataset, sampler=data_sampler,
        batch_size=args.batch_size, num_workers=args.num_workers,
        collate_fn=collate_multimodal_batch,
        pin_memory=args.pin_mem, drop_last=False,
    )

    # Logging
    if global_rank == 0 and args.log_wandb:
        # Edit run name and add tags
        args.wandb_tags = [args.data_name, args.name, args.wandb_run_name]
        if args.sr_name:
            args.wandb_tags.append(args.sr_name)
        args.wandb_run_name = f"{args.name}--{args.sr_name}--{args.data_name}--{args.wandb_run_name}"
        log_writer = utils.WandbLogger(args)
        log_writer.set_step(0)
    else:
        log_writer = None

    print('\nArguments:')
    print(args)
    print('')

    print('Starting generation...')
    start_time = time.time()
    print("CONDITIONING DOMAINS:", cond_domains)
    print("TARGET DOMAINS:", target_domains)
    # Measure generation statistics & save samples
    if args.calculate_metrics:
        assert "tok_video_rgb@128" in args.target_domains, "Evaluation metrics can only be calculated when target domain contains RGB"
    gen_stats = generate(gen_sampler, text_tokenizer, data_loader, device, dtype, args, target_domains, cond_domains, MODALITY_CONFIG)

    if gen_stats == {}: # means that rgb is not the final metric
        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print('Done! Total generation time {} on device {}'.format(total_time_str, device))
    else:
        if log_writer is not None:
            log_writer.update(gen_stats)

        if args.output_dir and utils.is_main_process():
            with open(os.path.join(args.output_dir, "log_eval.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(gen_stats) + "\n")
            # also save the csv file for hyper-parameters
            # Write to CSV file
            prefix = f"[{args.prefix}@{128}]/"
            fvd_key = prefix + "FVD"
            csv_path = os.path.join(args.output_dir, f"hyperparameters_FVD_{int(gen_stats[fvd_key])}.csv")

            # Check if file exists to determine if we need to write headers
            file_exists = os.path.exists(csv_path)
            with open(csv_path, mode="a", encoding="utf-8", newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)

                if not file_exists:
                    writer.writeheader()

                writer.writerows(rows)

        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print('Done! Total generation time {} on device {}'.format(total_time_str, device))
        torch.cuda.empty_cache()

def process_and_save_batch_outputs(
        out_dict: Dict,
        gt_dict: List[Dict],
        video_names: List[str],
        text_tokenizer,
        human_pose_tokenizer,
        target_domains: List[str],
        cond_domains: List[str],
        args,
        max_videos: Optional[int] = None,
) -> List[Tuple]:
    """
    Process batched model outputs and return list of results per sample

    Returns:
        List of tuples: (processed_outputs, gt_dict, video_name)
    """
    os.makedirs(os.path.join(args.output_dir, "metadata_visuals"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "raw_gt_rgb"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "text_based_modalities"), exist_ok=True)
    batch_size = len(video_names)
    if max_videos is not None:
        batch_size = min(batch_size, max_videos)

    # Decode text modalities
    dec_dict = decode_dict_text_modalities(
        out_dict, text_tokenizer, human_pose_tokenizer
    )
    full_order = []
    for domain in cond_domains + target_domains:
        if domain not in full_order:
            full_order.append(domain)

    for batch_idx in range(batch_size):
        video_name = video_names[batch_idx]
        # Process each target domain
        all_gt_tensors = []
        all_pred_tensors = []
        for domain in full_order:
            if domain not in ['caption', 'transcription'] and domain in out_dict:
                # for detection, we first create its video
                if domain == 'det':
                    # Handle detection visualization
                    predicted_detection_video = None
                    if 'det' in target_domains + cond_domains:
                        if isinstance(dec_dict['det'], list):
                            detection_text = dec_dict['det'][batch_idx]
                            detection_text_gt = gt_dict['det'][batch_idx]
                        else:
                            detection_text = dec_dict['det']
                            detection_text_gt = gt_dict['det']

                        predicted_detection_video = np.array(
                            np.concatenate(visualize_temporal_bboxes(None, detection_text), axis=0)
                        )
                        gt_detection_video = np.array(
                            np.concatenate(visualize_temporal_bboxes(None, detection_text_gt), axis=0)
                        )
                        modality_path_gt = os.path.join(args.output_dir, domain + "_gt")
                        modality_path_pred = os.path.join(args.output_dir, domain + "_pred")
                        os.makedirs(modality_path_gt, exist_ok=True)
                        os.makedirs(modality_path_pred, exist_ok=True)
                        save_video_with_imageio(
                            list((predicted_detection_video)),
                            os.path.join(modality_path_pred, video_name + ".mp4"),
                            4
                        )
                        save_video_with_imageio(
                            list((gt_detection_video)),
                            os.path.join(modality_path_gt, video_name + ".mp4"),
                            4
                        )
                        all_pred_tensors.append(predicted_detection_video)
                        all_gt_tensors.append(gt_detection_video)
                    # Also handle detection for the
                elif domain == 'class_condition':
                    # we will create a class video now
                    class_string = gt_dict[domain][batch_idx]
                    class_text = get_class_name_by_index(args.label_map_path, int(class_string)) \
                        if args.label_map_path else f"class index {class_string}"
                    gt_text_frame_action_label = create_text_frame(
                        text=class_text,
                        height=128,  # Match video height
                        width=128,
                        font_size=40
                    )
                    gt_class_action_video = np.stack([gt_text_frame_action_label] * 17, axis=0)
                    all_pred_tensors.append(gt_class_action_video)
                    all_gt_tensors.append(gt_class_action_video)
                else:
                    # Extract detokenized tensors for this sample
                    key_name = f"{domain}_detokenized"
                    single_modality_pred = out_dict[domain][key_name][batch_idx]
                    single_modality_gt = gt_dict[key_name][batch_idx]
                    # Define paths
                    # step 1, check if modality name folder already exists, it not, create one
                    modality_path_gt = os.path.join(args.output_dir, domain + "_gt")
                    modality_path_pred = os.path.join(args.output_dir, domain + "_pred")
                    os.makedirs(modality_path_gt, exist_ok=True)
                    os.makedirs(modality_path_pred, exist_ok=True)
                    save_video_with_imageio(
                        list((single_modality_pred)),
                        os.path.join(modality_path_pred, video_name + ".mp4"),
                        4
                    )
                    save_video_with_imageio(
                        list((single_modality_gt)),
                        os.path.join(modality_path_gt, video_name + ".mp4"),
                        4
                    )
                    all_pred_tensors.append(single_modality_pred)
                    all_gt_tensors.append(single_modality_gt)

        combined_video = [concat_videos_horizontally_np(*all_pred_tensors, gap=10)]
        combined_video_gt = [concat_videos_horizontally_np(*all_gt_tensors, gap=10)]
        # now create output folders
        # parent output_folder
        final_video = vertical_concat_videos_with_labels(
            combined_video_gt + combined_video,
            labels=['Original GT', 'Conditioned']
        )
        save_video_pairs_as_image(all_gt_tensors, all_pred_tensors,
                                  output_path=os.path.join(args.output_dir,
                                                           "metadata_visuals", video_name + ".png"))
        save_video_with_imageio(
            list(final_video),
            os.path.join(args.output_dir, "metadata_visuals", video_name + ".mp4"),
            4
        )
        # also save raw RGB
        raw_rgb_tensor = tensor_to_uint8(gt_dict['rgb'][batch_idx].permute(3, 0, 1, 2)).transpose(1, 2, 3, 0)
        save_video_with_imageio(
            list(np.array(raw_rgb_tensor)),
            os.path.join(args.output_dir, "raw_gt_rgb", video_name + ".mp4"),
            4
        )
        # Finally, save the caption and transcription if any
        # Save text outputs
        data_dict = {
            "GT caption": gt_dict.get('caption', ["None"] * batch_size)[batch_idx],
            "GT transcription": gt_dict.get('transcription', ["None"] * batch_size)[batch_idx],
            "Predicted caption": dec_dict.get('caption', ["None"] * batch_size)[batch_idx],
            "Predicted transcription": dec_dict.get('transcription', ["None"] * batch_size)[batch_idx],
        }

        with open(os.path.join(args.output_dir, "text_based_modalities", video_name + ".json"), "w") as f:
            json.dump(data_dict, f, indent=4)


@torch.no_grad()
def generate(gen_sampler, text_tokenizer, data_loader, device, dtype, args, target_domains, cond_domains,
             MODALITY_CONFIG):
    # Set up generation schedule
    schedule = build_chained_generation_schedules(
        cond_domains=args.cond_domains,
        target_domains=args.target_domains,
        tokens_per_target=args.tokens_per_target,
        autoregression_schemes=args.autoregression_schemes,
        decoding_steps=args.decoding_steps,
        token_decoding_schedules=args.token_decoding_schedules,
        temps=args.temps,
        temp_schedules=args.temp_schedules,
        cfg_scales=args.cfg_scales,
        cfg_schedules=args.cfg_schedules,
        cfg_grow_conditioning=args.cfg_grow_conditioning,
    )

    # Initialize metrics
    mse_metric = MeanSquaredError(
        squared=True, sync_on_compute=True, compute_on_cpu=False
    ).to(device)
    mae_metric = MeanAbsoluteError(sync_on_compute=True, compute_on_cpu=False).to(device)
    psnr_metric = PeakSignalNoiseRatio(
        data_range=1.0,
        reduction="elementwise_mean",
        sync_on_compute=True,
        compute_on_cpu=False,
    ).to(device)
    fvd_metric = FVDI3D(args.i3d_ckpt_path, reset_real_features=True, normalize=True).to(device)

    # Also setup VCLIP score metric
    device_str = str(device) if device.type == "cuda" else "cpu"
    if args.cond_domains_user == 'class':
        alignment_metric = UMTKineticsClassifier(
            num_classes=600,
            num_frames=16,
            ckpt_path=args.umt_ckpt_path,
            temporal_crop_mode=args.temporal_crop,
            spatial_resize_mode=args.spatial_resize_mode,
            model_device=device_str,
        ).to(device)
        alignment_metric_name_str = "Class-to-Video"
    elif args.cond_domains_user == 'caption':
        alignment_metric = ViCLIPScore(
            ckpt_path=None, # to be fetched online directly
            temporal_stride=args.temporal_stride,
            temporal_crop_mode=args.temporal_crop,
            spatial_resize_mode=args.spatial_resize_mode,
            model_device=device_str,
        ).to(device)
        alignment_metric_name_str = "Text-to-Video"
    else:
        alignment_metric = None
    metric_logger = utils.MetricLogger(delimiter="  ")

    logged_videos_count = 0
    config_main = MODALITY_CONFIG.get("tok_video_rgb@128")
    for sample_idx, (gt_dict, sample, video_names) in enumerate(metric_logger.log_every(data_loader, print_freq=1,
                                                                                 header=f"{args.prefix} Video metrics @{128}")):
        # Create PCA converters for this batch
        pca_converters = {
            'tok_video_vjepa@256': FeatureToPCAConverter(),
            'tok_video_dinov2@224': FeatureToPCAConverter(),
            'tok_video_siglipv2@224': FeatureToPCAConverter(),
        }
        # Sample to device
        sample = batch_to_device(sample, device)
        gt_rgb_tensors = gt_dict['rgb'].to(device, non_blocking=True).permute(0, 4, 1, 2, 3)
        batch_size = gt_rgb_tensors.shape[0]

        # Draw several samples using the same conditioning
        for i in range(args.num_variations):
            # with torch.cuda.amp.autocast(dtype=dtype, enabled=dtype != torch.float32):
            out_dict = gen_sampler.generate(
                sample, schedule, text_tokenizer=text_tokenizer, verbose=False,
                seed=utils.generate_seed(args.base_seed, i),  # Use base_seed for reproducibility
                top_p=args.top_p, top_k=args.top_k
            )

            if args.calculate_metrics:
                # detokenize the RGB predictions
                generated_tokens = out_dict['tok_video_rgb@128']['tensor']
                generated_tokens_gt = gt_dict['tok_video_rgb@128'].to(device, non_blocking=True)
                reshaped_tensor = rearrange(
                    torch.tensor(generated_tokens),
                    'b (t h w) -> b t h w',
                    b=batch_size,
                    t=5,
                    h=16,
                    w=16
                )
                reshaped_tensor_gt = rearrange(
                    torch.tensor(generated_tokens_gt),
                    'b (t h w) -> b t h w',
                    b=batch_size,
                    t=5,
                    h=16,
                    w=16
                )
                generated_tokens_all = torch.cat([reshaped_tensor_gt, reshaped_tensor], dim=0)
            with torch.no_grad(), torch.autocast(device_type='cuda'):
                if args.calculate_metrics:
                    latents = MODALITY_CONFIG['tok_video_rgb@128']['tokenizer'].regularization.indices_to_codes(
                        generated_tokens_all
                    )
                    disc_rec_x_tokenized_all = MODALITY_CONFIG['tok_video_rgb@128']['tokenizer'].decoder(latents) # this one is in -1 to 1 range
                    # split it back
                    detokenized_gt_rgb, detokenized_pred_rgb = torch.split(disc_rec_x_tokenized_all, batch_size, dim=0)
                    # lets convert into uint8 format
                    gt_dict[config_main['output_key']] = tensor_to_uint8(detokenized_gt_rgb).transpose(0, 2, 3, 4, 1)
                    out_dict['tok_video_rgb@128'][config_main['output_key']] = tensor_to_uint8(detokenized_pred_rgb).transpose(0, 2, 3, 4, 1)
                # Determine how many videos to save from this batch
                if args.save_all_visuals:
                    videos_to_save = batch_size
                elif utils.is_main_process() and logged_videos_count < int(args.num_log_videos):
                    videos_to_save = min(batch_size, int(args.num_log_videos) - logged_videos_count)
                else:
                    videos_to_save = 0
                
                if videos_to_save > 0:
                    logged_videos_count += videos_to_save
                    # we can decode other predicted modalities too,
                    for domain in out_dict.keys():
                        if domain != 'tok_video_rgb@128' and domain not in ['caption', 'det', 'transcription', 'human_poses', 'class_condition']:
                            config = MODALITY_CONFIG.get(domain)
                            generated_tokens = out_dict[domain]['tensor']
                            generated_tokens_gt = gt_dict[domain].to(device, non_blocking=True)
                            generated_tokens_all = torch.cat([generated_tokens_gt, generated_tokens], dim=0)
                            # Handle PCA-based modalities (vjepa, dinov2, siglipv2)
                            if config.get('requires_pca'):
                                modality_name = domain.split('_')[-1].split('@')[0]
                                predicted_tokens = load_and_decode_tokens_batched(
                                    generated_tokens_all,
                                    tokenizer_model=config['tokenizer'],
                                    device=device,
                                    original_len=config['frames'],
                                    modality=modality_name
                                )
                                predicted_pca = pca_converters[domain].convert_to_rgb(predicted_tokens)
                                predicted_uint8 = (predicted_pca.cpu().numpy() * 255).astype(np.uint8)
                                predicted_uint8 = torch.tensor(resize_and_duplicate_batched(predicted_uint8))
                                # lets splits the batch again
                                detokenized_gt, detokenized_pred = torch.split(predicted_uint8, batch_size, dim=0)
                                out_dict[domain][config['output_key']] = np.array(detokenized_pred)
                                gt_dict[config['output_key']] = np.array(detokenized_gt)

                            elif config.get('requires_decoding'):
                                reshaped_tensor = rearrange(
                                    torch.tensor(generated_tokens_all),
                                    'b (t h w) -> b t h w',
                                    b=batch_size * 2,
                                    t=config['frames'],
                                    h=16,
                                    w=16
                                )


                                latents = config['tokenizer'].regularization.indices_to_codes(
                                    reshaped_tensor.to(device))
                                disc_rec_x_tokenized = config['tokenizer'].decoder(latents)

                                # Convert to uint8
                                reshaped_reconstruction = rearrange(
                                    disc_rec_x_tokenized,
                                    "b c t h w -> b t c h w"
                                )
                                outputs_detokenized = tensor_to_uint8(reshaped_reconstruction)
                                detokenized_video_tensor = torch.tensor(outputs_detokenized).permute(0, 1, 3, 4, 2)

                                # Apply post-processing if needed (e.g., optical flow)
                                if 'post_process' in config:
                                    detokenized_video_tensor = config['post_process'](detokenized_video_tensor)
                                # now we need to separate them at this point,
                                detokenized_gt, detokenized_pred = torch.split(detokenized_video_tensor, batch_size, dim=0)
                                gt_dict[config['output_key']] = np.array(detokenized_gt)
                                out_dict[domain][config['output_key']] = np.array(detokenized_pred)

                    # now we need to properly save them:
                    process_and_save_batch_outputs(
                        out_dict=out_dict,
                        gt_dict=gt_dict,
                        video_names=video_names,
                        text_tokenizer=text_tokenizer,
                        human_pose_tokenizer=MODALITY_CONFIG['human_poses']['tokenizer'],
                        target_domains=target_domains,
                        cond_domains=cond_domains,
                        args=args,
                        max_videos=videos_to_save,
                    )

            if not args.calculate_metrics:
                continue
            # outputs_detokenized = tensor_to_uint8(reshaped_reconstruction)
            # detokenized_video_tensor = torch.tensor(outputs_detokenized).permute(0, 2, 3, 1)
            gt = denormalize_video(gt_rgb_tensors, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
            reconst = denormalize_video(detokenized_pred_rgb, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
            reconst[reconst.isnan()] = 1.0
            # also clamp the output to be in [0, 1]
            reconst = reconst.clamp(0, 1)
            # reshape for per-frame metrics
            gt_img_view = einops.rearrange(gt, "b c t h w -> (b t) c h w").contiguous()
            reconst_img_view = einops.rearrange(reconst, "b c t h w -> (b t) c h w").contiguous()
            reconst_img_view = reconst_img_view.clamp(0, 1)
            # Compute metrics
            mse_metric.update(reconst_img_view, gt_img_view)
            mae_metric.update(reconst_img_view, gt_img_view)
            psnr_metric.update(reconst_img_view, gt_img_view)
            if fvd_metric is not None:
                fvd_metric.update(gt, real=True)
                fvd_metric.update(reconst.float(), real=False)
            if alignment_metric is not None:
                # use captions if condition is a caption
                if args.cond_domains == ['caption']:
                    target_captions = [c for c in gt_dict['caption']]
                    alignment_metric.update(reconst, target_captions)
                else:
                    # use class names
                    target_classes = torch.tensor([int(class_string) for class_string in gt_dict['class_condition']]).to(device)
                    alignment_metric.update(reconst, target_classes)


    torch.cuda.empty_cache()
    if not args.calculate_metrics:
        return {}
    # Compute and log metrics
    results = {}
    prefix = f"[{args.prefix}@{128}]/"
    suffix = f""

    results[prefix + "MSE" + suffix] = mse_metric.compute().item()
    results[prefix + "MAE" + suffix] = mae_metric.compute().item()
    results[prefix + "PSNR" + suffix] = psnr_metric.compute().item()
    if fvd_metric is not None:
        results[prefix + "FVD" + suffix] = fvd_metric.compute().item()
    if alignment_metric is not None:
        all_alignment_metrics = alignment_metric.compute()
        if args.cond_domains_user == 'caption':
            results[prefix + alignment_metric_name_str + suffix] = all_alignment_metrics.item()
        else:
            for single_metric_key in all_alignment_metrics.keys():
                results[prefix + alignment_metric_name_str + f"-top{single_metric_key}"] = all_alignment_metrics[single_metric_key].item()
        alignment_metric.reset()
    # metric cleanup - delete and reset
    mse_metric.reset()
    mae_metric.reset()
    psnr_metric.reset()

    del mse_metric, mae_metric, psnr_metric, alignment_metric

    if fvd_metric is not None:
        fvd_metric.reset()
        del fvd_metric  # Explicitly delete FVD metric which can hold large feature tensors

    # Aggressive cleanup
    torch.cuda.empty_cache()


    metric_logger.update(**results)
    # Gather the stats from all processes (they should already be the same since we sync the torcheval metrics after every step)
    metric_logger.synchronize_between_processes()
    print("Generation results:", metric_logger)

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


if __name__ == '__main__':
    args = get_args()

    utils.setup_run_name(args)

    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    main(args)
