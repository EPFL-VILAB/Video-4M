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
"""Tokenizes the human-pose modality.

Unlike save_vq_tokens_video.py / save_vq_tokens_video_feature_maps.py, this script does NOT
crop, resize, or stringify anything -- that all happens later, at training time, inside
fourm.data.modality_transforms.VideoHumanPoseTransform.image_augment/postprocess, driven by
crop_settings/ the same way every other modality is. The only thing that genuinely needs a
GPU forward pass ahead of time is encoding each frame's body_pose parameters with the pose
VQVAE, so that's the only thing this script precomputes: it reads each clip's raw pseudo-label
JSON, adds a 'pose_tokenized' field to every frame that has human detections, adds a
'video_info' block (fps/height/width, read from the matching rgb/ video), and writes the
result back out -- still JSON, still one file per clip, just augmented in place. See
VideoHumanPoseTransform.load()/image_augment() in fourm/data/modality_transforms.py for the
exact schema this has to match, and README_TOKENIZATION.md for the expected raw layout.

Usage:
    OMP_NUM_THREADS=1 torchrun --nproc_per_node=1 tokenization_scripts/save_vq_tokens_video_human_poses.py \\
        --data_root /path/to/k600-mm --split train --verbose
"""
import argparse
import datetime
import glob
import json
import os
import time

import torch
from decord import VideoReader
from tqdm import tqdm

import fourm.utils as utils
from fourm.vq.vqvae import VQVAE
from tokenization_scripts import _common

POSE_TOKENIZER_HF_ID = 'EPFL-VILAB/4M_tokenizers_human-poses_1k_8'


def convert_dict_to_tensors(frame_data, device='cpu'):
    """Converts one frame's raw pseudo-label dict (plain JSON-loaded lists) into a dict of
    tensors, ready for the pose VQVAE. Mirrors the schema VideoHumanPoseTransform's own
    training-time tensor conversion expects: top-level bbox_xyxy/pred_cam plus a nested
    pred_smpl_params dict (betas/global_orient/body_pose)."""
    converted = {}
    for k, v in frame_data.items():
        if k == 'pred_smpl_params':
            converted[k] = {k2: torch.tensor(v2, device=device) for k2, v2 in v.items()}
        else:
            converted[k] = torch.tensor(v, device=device)
    return converted


def tokenize_clip_poses(frames, pose_tokenizer, device):
    """Adds a 'pose_tokenized' key (the VQVAE codes for that frame's body_pose instances) to
    every frame dict that has human detections; frames with none (raw {} entries, matching
    VideoHumanPoseTransform.convert_humanpose_instance's own `== {}` check) are left as-is.
    Mutates frames in place and also returns it."""
    for frame_data in frames.values():
        if frame_data == {}:
            continue
        tensors = convert_dict_to_tensors(frame_data, device=device)
        num_instances = tensors['pred_cam'].shape[0]
        # SMPL body pose: 23 joints x 3x3 rotation matrix = 207 values per instance. The VQVAE
        # treats that as a (C=207, H=1, W=1) "image", matching how it was trained.
        body_pose = tensors['pred_smpl_params']['body_pose'].reshape(num_instances, 207, 1, 1).float()
        with torch.no_grad():
            pose_tokenized = pose_tokenizer.tokenize(body_pose)
        frame_data['pose_tokenized'] = pose_tokenized.cpu().tolist()
    return frames


def get_video_info(rgb_path):
    """video_info (fps/height/width) is what VideoHumanPoseTransform.image_augment reads at
    training time to map crop_settings' (in-seconds) temporal windows onto frame indices --
    the raw pose pseudo-label JSON carries no such metadata of its own, so read it from the
    matching rgb/ video for the same clip, the same way save_vq_tokens_video.py's depth/normals
    path reads its fps from the matching rgb/ video."""
    vr = VideoReader(rgb_path)
    height, width, _ = vr[0].shape
    return {'fps': vr.get_avg_fps(), 'height': int(height), 'width': int(width)}


def main(args):
    utils.init_distributed_mode(args)
    device = torch.device(args.device)
    rank, world_size = utils.get_rank(), utils.get_world_size()

    pose_tokenizer = VQVAE.from_pretrained(POSE_TOKENIZER_HF_ID).eval().to(device)

    root = os.path.join(args.data_root, args.split)
    rgb_root = os.path.join(root, 'rgb')
    rgb_ext = _common.find_image_extension(rgb_root)
    raw_root = os.path.join(root, 'human_poses')
    out_root = os.path.join(root, f'human_poses_{args.folder_suffix}')

    raw_paths = sorted(glob.glob(os.path.join(raw_root, '*', '*.json')))
    my_paths = raw_paths[rank::world_size]  # simple round-robin sharding across ranks

    print(f"Starting tokenization")
    start_time = time.time()
    pbar = tqdm(my_paths) if args.verbose and rank == 0 else my_paths

    for raw_path in pbar:
        vol, filename = raw_path.split(os.sep)[-2:]
        clip_id = os.path.splitext(filename)[0]
        out_path = os.path.join(out_root, vol, f'{clip_id}.json')
        if os.path.exists(out_path):
            continue

        with open(raw_path) as f:
            raw = json.load(f)

        video_info = get_video_info(os.path.join(rgb_root, vol, clip_id + rgb_ext))
        frames = tokenize_clip_poses(raw['frames'], pose_tokenizer, device)

        if args.dryrun:
            print(f'Dryrun: rank {rank} -> {out_path}')
        else:
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with open(out_path, 'w') as f:
                json.dump({'video_info': video_info, 'frames': frames}, f)

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Tokenization time {}'.format(total_time_str))


def build_arg_parser():
    parser = argparse.ArgumentParser(prog="VQ token saver (human poses)")

    parser.add_argument(
        "--data_root", type=str, required=True,
        help="Path to dataset root, containing <split>/human_poses/vol_XX/<clip_id>.json (raw "
             "pseudo-labels) and <split>/rgb/vol_XX/<clip_id>.<ext> (used only to read fps/"
             "height/width) -- see README_TOKENIZATION.md#directory-structure."
    )
    parser.add_argument(
        "--split", type=str, default='train',
        help='train, val, or "" if your raw data isn\'t split into train/val yet'
    )
    parser.add_argument(
        "--folder_suffix", type=str, default='tokens',
        help="Suffix to add to the folder under which the tokenized poses are saved "
             "(<data_root>/<split>/human_poses_<folder_suffix>/)."
    )
    parser.add_argument(
        "--verbose", action='store_true', default=False,
        help="Set to enable progress bar"
    )
    parser.add_argument(
        "--dryrun", action='store_true', default=False,
        help="Set to compute tokens and print the paths without saving them to disk."
    )
    parser.add_argument('--device', default='cuda', help='Device to use for tokenization')
    parser.add_argument('--seed', default=0, type=int, help='Random seed')

    # Distributed parameters (used only to shard the file list across ranks/nodes)
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')

    return parser


if __name__ == '__main__':
    parser = build_arg_parser()
    args = parser.parse_args()
    main(args)
