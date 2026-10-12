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
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'third_party'))
from vidtok.scripts.inference_evaluate import load_model_from_config
from huggingface_hub import hf_hub_download
import datetime
import os
import random
import time
from typing import Optional
from decord import VideoReader
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import numpy as np
import torch
from einops import rearrange
from torch.utils.data import Dataset
from torchvision.datasets.folder import find_classes, make_dataset
from tqdm import tqdm

import fourm.utils as utils
from fourm.data import CenterCropImageAugmenter
from tokenization_scripts import _common

_VIDEO_EXTENSIONS_TAIL = [
    ".mov",  # Apple QuickTime Movie
    ".avi",  # Audio Video Interleave
    ".mkv",  # Matroska Video
    ".flv",  # Flash Video
    ".wmv",  # Windows Media Video
    ".webm",  # Web Media Video
    ".m4v",  # MPEG-4 Video (Apple variant)
    ".mpg",  # MPEG Video
    ".mpeg",  # MPEG Video
    ".3gp",  # 3GPP Multimedia File
    ".3g2",  # 3GPP2 Multimedia File
    ".vob",  # DVD Video Object
    ".ogv",  # Ogg Video
    ".rm",  # RealMedia
    ".rmvb",  # RealMedia Variable Bitrate
    ".asf",  # Advanced Systems Format
    ".mts",  # AVCHD Video
    ".m2ts",  # Blu-ray Disc Video
    ".ts",  # MPEG Transport Stream
    ".dv",  # Digital Video
    ".f4v",  # Flash MP4 Video
    ".mxf",  # Material Exchange Format
]
IMG_VIDEO_EXTENSIONS_VIDEO = [".mp4"] + _VIDEO_EXTENSIONS_TAIL
IMG_VIDEO_EXTENSIONS_NPZ = [".npz"] + _VIDEO_EXTENSIONS_TAIL

def build_arg_parser():
    """Builds this script's single argparse.ArgumentParser, covering both
    --save_crop_settings_only and real-tokenization runs -- nothing here depends on which
    mode you're in, so there's one parser and one set of defaults, not one built per mode."""
    parser = argparse.ArgumentParser(prog="VQ token saver")

    parser.add_argument(
        "--tokenizer_id", type=str, default='vidtok_fsq_causal_488_32768',
        help="ID of tokenizer to load (must have a matching tokenization_scripts/configs/<id>.yaml)."
    )
    parser.add_argument(
        "--ckpt_path", type=str, default=None,
        help="Path to the tokenizer checkpoint to load. If not set, the checkpoint for --task is "
             "downloaded automatically from the EPFL-VILAB/Video-4M-tokenizers Hub repo and cached "
             "locally -- set this only to override with your own weights. Not used when "
             "--save_crop_settings_only is set (no tokenizer is loaded then)."
    )
    parser.add_argument(
        "--data_root", type=str, required=True,
        help="Path to dataset root, containing <split>/<task>/vol_XX/... "
             "(see README_TOKENIZATION.md#expected-raw-data-layout)."
    )
    parser.add_argument(
        "--split", type=str, default='train',
        help='train, val, or "" if your raw data isn\'t split into train/val yet'
    )
    parser.add_argument(
        "--n_crops", type=int, default=7,
        help="Number of crops to save. If 1, only a center crop (from the start of the video) "
             "will be saved. If > 1, the first crop is from the start of the video, and the "
             "rest slide the temporal window."
    )
    parser.add_argument(
        "--min_crop_scale", type=float, default=0.8,
        help="Minimum crop scale (Only for n_crops > 1)"
    )
    parser.add_argument(
        "--input_size", type=int, default=128,
        help="Image size"
    )
    parser.add_argument(
        "--user_video_duration", type=int, default=4,
        help="How long video duration to cover (in seconds)"
    )
    parser.add_argument(
        "--fps", type=int, default=4,
        help="Frames per second to cover, by default we tokenize video with 4 frames per second"
    )
    parser.add_argument(
        "--causal", action=argparse.BooleanOptionalAction, default=True,
        help="Whether the tokenizer is causal (adds 1 extra frame to the extracted window for "
             "the causal first frame). Use --no-causal to disable."
    )
    parser.add_argument(
        "--task", type=str, default='rgb', choices=TASKS,
        help="Which modality to tokenize. Ignored when --save_crop_settings_only is set "
             "(crop settings are always computed from rgb/)."
    )
    parser.add_argument(
        "--corrupt_samples_log", type=str, default=None,
        help="Path to log file with corrupted samples from find_corrupted_pseudolabels.py. \
              If provided, only corrupted samples will be re-tokenized."
    )
    parser.add_argument(
        "--verbose", action='store_true', default=False,
        help="Set to enable progress bar"
    )
    parser.add_argument(
        "--dryrun", action='store_true', default=False,
        help="Set to do a dry run that creates the tokens and prints the paths without saving them to disk."
    )
    parser.add_argument('--device', default='cuda', help='Device to use for tokenization')
    parser.add_argument('--seed', default=0, type=int, help='Random seed')
    parser.add_argument(
        "--folder_suffix", type=str, default='tokens',
        help="Suffix to add to the folder under which the tokens are saved "
             "(<data_root>/<split>/<task>_<folder_suffix>/)."
    )
    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument('--batch_size_dataloader', default=24, type=int,
                        help='Dataloader batch size (default: %(default)s)')
    parser.add_argument('--batch_size', default=24, type=int,
                        help='Batch size per GPU (default: %(default)s)')

    # Distributed parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')

    parser.add_argument('--save_crop_settings_only', action='store_true', default=False,
                        help='Only compute and save crop settings -- no tokenizer is loaded, no tokens saved.')
    parser.add_argument('--force_load_crop', action='store_true',
                        help='Make sure to load crops locally, otherwise break the code.')

    return parser

def get_interval_using_index(index):
    intervals = [
        [1, 5],
        [2, 6],
        [3, 7],
        [4, 8],
        [5, 9],
        [6, 10]
    ]
    return intervals[index]


def extract_frames_with_fps(vr, crop_settings, fps, num_frames_to_extract, transform, is_normals=False):
    required_frames = []
    indices_per_crop = []

    for single_crop in crop_settings:
        start_t, end_t, i, j, h, w, h_flip = single_crop
        frame_indices = np.linspace(
            start_t * fps, end_t * fps, num_frames_to_extract, dtype=np.int32
        )
        frame_indices[-1] -= 1
        indices_per_crop.append(frame_indices)
        required_frames.extend(frame_indices)

    indices = sorted(set(required_frames))
    if is_normals:
        batch = torch.tensor(vr[indices])  # (T, H, W, C)
    else:
        batch = torch.tensor(vr[indices]).unsqueeze(-1).repeat(1, 1, 1, 3)  # (T, H, W, C)

    frames = batch.permute(0, 3, 1, 2)  # (T, C, H, W)
    top, left, h, w = crop_settings[0][2:6]
    frames = TF.crop(frames, int(top), int(left), int(h), int(w)) / 255.0

    frames = transform(frames)
    return frames, indices, indices_per_crop


class SaveVQDataset(Dataset):
    def __init__(self,
                 root: str,
                 tokens_dir: str,
                 crop_settings_dir: str,
                 task: str,
                 n_crops: int = 10,
                 min_crop_scale: float = 0.2,
                 input_size: int = 224,
                 corrupt_samples_log: Optional[str] = None,
                 dryrun: bool = False,
                 force_load_crop: bool = False,
                 fps_given=4,
                 video_duration=4,
                 causal: bool = True,
                 save_crop_settings_only: bool = False):
        super().__init__()

        self.user_video_duration = video_duration
        self.data_root = root
        self.tokens_root = os.path.join(root, tokens_dir)
        self.crop_settings_root = os.path.join(root, crop_settings_dir)
        self.n_crops = n_crops
        self.input_size = input_size
        self.task = task
        self.causal = causal
        self.force_load_crop = force_load_crop
        self.user_fps = fps_given
        self.dryrun = dryrun
        self.save_crop_settings_only = save_crop_settings_only

        is_video_source = save_crop_settings_only or task == 'rgb'

        if task in ('depth', 'normals'):
            self.rgb_root = os.path.join(root, 'rgb')
            self.rgb_ext = _common.find_image_extension(self.rgb_root)

        self.resize_transform = T.Compose([
                T.Resize((self.input_size, self.input_size)),
                T.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),  # for -1 to 1, following vidtok
            ])

        img_extensions = IMG_VIDEO_EXTENSIONS_VIDEO if is_video_source else IMG_VIDEO_EXTENSIONS_NPZ

        _, self.class_to_idx = find_classes(os.path.join(root, task))
        if corrupt_samples_log is not None:
            task_ext = _common.find_image_extension(os.path.join(root, task))
            self.samples = self.get_corrupt_samples(corrupt_samples_log, task_ext)
        else:
            self.samples = make_dataset(os.path.join(root, task), self.class_to_idx, img_extensions, None)

        self.center_crop_augmenter = CenterCropImageAugmenter(
            target_size=self.input_size, hflip=0.0, main_domain=task
        )

    def get_corrupt_samples(self, corrupt_samples_log, task_ext):
        return _common.get_corrupt_samples(
            corrupt_samples_log, task_ext, self.data_root, self.task, self.class_to_idx
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, _ = self.samples[index]

        if self.save_crop_settings_only:
            return self._getitem_crop_settings_only(path)
        return self._getitem_tokenize(path)

    def _load_common(self, path):
        class_id, file_id = path.split('/')[-2:]
        file_id = file_id.split('.')[0]

        tokens_path = os.path.join(self.tokens_root, class_id, f'{file_id}.npy')
        if not self.dryrun:
            os.makedirs(os.path.dirname(tokens_path), exist_ok=True)

        crop_settings_path = os.path.join(self.crop_settings_root, class_id, f'{file_id}.npy')

        settings = None
        if os.path.exists(crop_settings_path) or self.force_load_crop:
            try:
                settings = np.load(crop_settings_path)
            except:
                raise FileNotFoundError(
                    f"Could not load crop settings from {crop_settings_path}. Run this script with "
                    f"--save_crop_settings_only first to generate crop_settings/ before tokenizing."
                )

        return class_id, file_id, tokens_path, crop_settings_path, settings

    def _getitem_crop_settings_only(self, path):
        class_id, file_id, tokens_path, crop_settings_path, settings = self._load_common(path)

        if settings is not None:
            return False  # crop settings already cached -- nothing to do

        video_frames = VideoReader(path, )  # or gpu() if using GPU
        if len(video_frames) == 0:
            raise ValueError(f"Empty video file: {path}")
        num_frames = len(video_frames)
        original_video_fps = video_frames.get_avg_fps()
        full_video_duration = num_frames / original_video_fps  # in seconds

        settings = []

        # First crop is always from the start of the video
        starting_second_of_video = 0
        end_second_of_video = self.user_video_duration
        if end_second_of_video > full_video_duration:
            print(f"Warning: Found a video whose duration is shorter than {self.user_video_duration} seconds")
            print(path)
            return self.__getitem__(np.random.choice(self.__len__()))
        # now extract the frames only for that part in the video
        temporal_coords = (starting_second_of_video, end_second_of_video)
        spatial_coords, _, _, _, _ = self.center_crop_augmenter(
            {'rgb': T.ToPILImage()(torch.tensor(video_frames[0].asnumpy()).permute(2, 0, 1))}, None)
        settings.append((*temporal_coords, *spatial_coords, 0))

        # subsequent crops are obtained by sliding the temporal window but still center crop spatial
        for index in range(1, self.n_crops):
            # random temporal crop
            my_interval = get_interval_using_index(index-1)
            starting_second_of_video = my_interval[0]
            end_second_of_video = my_interval[1]

            temporal_coords = (starting_second_of_video, end_second_of_video)
            # we will not use the random crop, and instead reuse the center crop calculated earlier
            settings.append((*temporal_coords, *spatial_coords, 0))

        settings = np.array(settings)
        if not self.dryrun:
            os.makedirs(os.path.dirname(crop_settings_path), exist_ok=True)
            np.save(crop_settings_path, settings)

        is_crop_setting_changed = False
        potential_new_crop_settings = []
        for starting_time, ending_time, i, j, h, w, h_flip in settings:
            # before obtaining indices, lets make sure the ending_time is less or equal to full_video_duration
            if ending_time > full_video_duration:
                # make sure the difference is only 1 at max...
                if ending_time - full_video_duration > 1.0:
                    # we shall skip this crop, and duplicate it with the first crop which is always valid,
                    # we can keep the spatial dimension from it, which would be useful...
                    starting_time, ending_time = settings[0][0], settings[0][1]
                    is_crop_setting_changed = True
                else:
                    ending_time = full_video_duration
                    is_crop_setting_changed = True
            potential_new_crop_settings.append([starting_time, ending_time, i, j, h, w, h_flip])
        if is_crop_setting_changed and not self.dryrun:
            np.save(crop_settings_path, np.array(potential_new_crop_settings))

        return True

    def _load_video_frames(self, path):
        """The one thing that genuinely differs about how each tokenize-mode task gets
        its raw array off disk: rgb reads the original video via decord; depth, normals,
        and opticalflow instead each read a pre-computed pseudo-label array out of an
        .npz, under three different keys (depth_video_raw / normal_video_raw / frames).
        NOTE: the original save_vq_tokens_video_depth_normals_modality.py this was ported
        from read 'depth_video_raw' for both depth AND normals -- normals never had its
        own key. Fixed here to read 'normal_video_raw' for normals."""
        if self.task == 'rgb':
            video_frames = VideoReader(path,)  # or gpu() if using GPU
        elif self.task == 'depth':
            video_frames = np.load(path)['depth_video_raw']
        elif self.task == 'normals':
            video_frames = np.load(path)['normal_video_raw']
        elif self.task == 'opticalflow':
            video_frames = np.load(path)['frames']
        else:
            raise ValueError(f"Unsupported task: {self.task}")

        if len(video_frames) == 0:
            raise ValueError(f"Empty video file: {path}")
        return video_frames

    def _get_rgb_fps(self, class_id, file_id):
        """depth/normals path: open the matching rgb/ video for this same sample just to
        read its fps, since the depth/normals .npz array itself carries no fps metadata."""
        rgb_path = os.path.join(self.rgb_root, class_id, file_id + self.rgb_ext)
        return VideoReader(rgb_path).get_avg_fps()

    def _getitem_tokenize(self, path):
        video_frames = self._load_video_frames(path)
        class_id, file_id, tokens_path, _, settings = self._load_common(path)
        total_frames_to_be_extracted = (self.user_video_duration * self.user_fps) + self.causal

        if self.task == 'rgb':
            original_video_fps = video_frames.get_avg_fps()

            # Now here, we have the temporal crop settings, as well as the spatial crop settings
            video_clips = []
            for starting_time, ending_time, i, j, h, w, h_flip in settings:
                selected_frame_indices = np.linspace(
                    starting_time * original_video_fps,
                    ending_time * original_video_fps,
                    total_frames_to_be_extracted,
                    dtype=np.int32
                )
                # remove the last one due to indexing rules
                selected_frame_indices[-1] = selected_frame_indices[-1] - 1
                # sample frames from the given window
                sampled_frames = torch.tensor(video_frames.get_batch(selected_frame_indices)).permute(0, 3, 1, 2)
                # perform crop and resizing based on crop setting
                img_mod = TF.crop(sampled_frames, int(i), int(j), int(h), int(w))
                img_mod = img_mod.float() / 255.0
                img_mod = self.resize_transform(img_mod)

                video_clips.append(img_mod)

        elif self.task in ('depth', 'normals'):
            is_normals = 'normals' in self.task
            final_frames, indices, indices_per_crop = extract_frames_with_fps(
                video_frames, settings, fps=self._get_rgb_fps(class_id, file_id),
                num_frames_to_extract=total_frames_to_be_extracted,
                transform=self.resize_transform, is_normals=is_normals
            )

            video_clips = []
            for idx, crop_indices in enumerate(indices_per_crop):
                required_indices = [indices.index(x) for x in crop_indices]
                x_input = final_frames[required_indices]
                video_clips.append(x_input)

        else:
            video_clips = []
            for idx in range(len(settings)):
                selected_frames = video_frames[idx]
                final_frames = torch.tensor(selected_frames).float() / 255.0
                final_frames = self.resize_transform(final_frames.permute(0, 3, 1, 2))
                video_clips.append(final_frames)

        video_clips = torch.stack(video_clips)
        return video_clips, tokens_path


TASKS = ('rgb', 'depth', 'normals', 'opticalflow')

# --task -> subfolder in the EPFL-VILAB/Video-4M-tokenizers Hub repo (each holding one ckpt.ckpt).
# 'normals' is the one task name that doesn't match its Hub subfolder name 1:1.
TASK_TO_TOKENIZERS_HUB_SUBFOLDER = {
    'rgb': 'rgb',
    'depth': 'depth',
    'normals': 'surface-normals',
    'opticalflow': 'opticalflow',
}


def main(args):
    utils.init_distributed_mode(args)
    device = torch.device(args.device)

    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    num_tasks = utils.get_world_size()
    args.num_tasks = num_tasks
    global_rank = utils.get_rank()
    sampler_rank = global_rank

    if args.save_crop_settings_only:
        model = None
    else:
        # we get the video tokenizer
        cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", f"{args.tokenizer_id}.yaml")
        ckpt_path = args.ckpt_path
        if ckpt_path is None:
            ckpt_path = hf_hub_download(
                repo_id="EPFL-VILAB/Video-4M-tokenizers",
                filename=f"{TASK_TO_TOKENIZERS_HUB_SUBFOLDER[args.task]}/ckpt.ckpt",
            )
        model = load_model_from_config(cfg_path, ckpt_path)
        model.to(device).eval()

    loader_task = args.task
    dataset = SaveVQDataset(root=os.path.join(args.data_root, args.split), crop_settings_dir='crop_settings',
                            tokens_dir=f'{args.task}_{args.folder_suffix}', task=loader_task,
                            min_crop_scale=args.min_crop_scale, n_crops=args.n_crops,
                            input_size=args.input_size, corrupt_samples_log=args.corrupt_samples_log,
                            force_load_crop=args.force_load_crop, fps_given=args.fps,
                            video_duration=args.user_video_duration, causal=args.causal,
                            save_crop_settings_only=args.save_crop_settings_only)

    sampler = torch.utils.data.DistributedSampler(dataset, num_replicas=num_tasks, rank=sampler_rank, shuffle=False)
    data_loader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=args.batch_size_dataloader,
                                              num_workers=args.num_workers, drop_last=False)

    print(f"Starting tokenization")
    start_time = time.time()

    if global_rank == 0 and args.verbose and not args.dryrun:
        pbar = tqdm(total=len(data_loader))
    else:
        pbar = None

    if args.save_crop_settings_only:
        num_computed, num_cached = 0, 0
        for computed_flags in data_loader:
            num_computed += int(computed_flags.sum())
            num_cached += int((~computed_flags).sum())
            if pbar is not None:
                pbar.update(1)
        print(f"Computed crop settings for {num_computed} samples ({num_cached} already cached).")
    else:
        for imgs_batch, tokens_paths in data_loader:

            # Filter out already saved images
            imgs_batch_filtered, tokens_paths_filtered = [], []
            for imgs, tokens_path in zip(imgs_batch, tokens_paths):
                if not os.path.exists(tokens_path) or args.corrupt_samples_log is not None:
                    imgs_batch_filtered.append(imgs)
                    tokens_paths_filtered.append(tokens_path)
            if len(imgs_batch_filtered) == 0:
                if pbar is not None:
                    pbar.update(1)
                continue
            imgs_batch = torch.stack(imgs_batch_filtered)
            tokens_paths = tokens_paths_filtered

            # Merge batch and number of augmentation dimensions
            imgs_batch = rearrange(imgs_batch, 'b n t c h w -> (b n) t c h w')

            # For efficiency, process images with batch size that might be different from loader batch size or num augmentations
            sub_batches = imgs_batch.split(args.batch_size, dim=0)

            all_tokens = []

            for sub_batch in sub_batches:
                sub_batch = sub_batch.to(device).permute(0, 2, 1, 3, 4)

                with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
                    # vidtok expects the tokens as follows: B, C, T, H, W
                    z, reg_log = model.encode(sub_batch, return_reg_log=True)
                    token_indices = reg_log['indices']  # B, T, H, W
                    if token_indices.size(-1) == 1:  # For the global embedding tokens, squeeze the last dimension
                        token_indices = token_indices.squeeze(2)
                    # flatten the tokens
                    tokens = rearrange(token_indices, "b t h w -> b (t h w)")

                tokens = tokens.detach().cpu().numpy().astype(np.int16)
                all_tokens.append(tokens)

            all_tokens = np.concatenate(all_tokens)
            all_tokens = rearrange(all_tokens, '(b n) d -> b n d', n=args.n_crops)

            for tokens, tokens_path in zip(all_tokens, tokens_paths):
                if args.dryrun:
                    print(f'Dryrun: rank {global_rank} -> {tokens_path}')
                else:
                    np.save(tokens_path, tokens)

            if pbar is not None:
                pbar.update(1)

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Tokenization time {}'.format(total_time_str))


if __name__ == '__main__':
    parser = build_arg_parser()
    args = parser.parse_args()
    print("Force loading existing crop settings: {}".format(args.force_load_crop))
    main(args)
