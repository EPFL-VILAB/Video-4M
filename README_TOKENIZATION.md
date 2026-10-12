# Tokenization

Video-4M is trained on discrete tokens, where each modality is mapped to a sequence of tokens by its own dedicated tokenizer. This README covers the tokenization steps we used to prepare the K600-MM dataset.

## Table of contents
- [Directory structure](#directory-structure)
- [Running the tokenization scripts](#running-the-tokenization-scripts)
    - [1. Crop settings](#1-crop-settings)
    - [2. RGB, depth, surface normals, and optical flow](#2-rgb-depth-surface-normals-and-optical-flow)
    - [3. Feature-map modalities (DINOv2 / SigLIP 2 / V-JEPA 2)](#3-feature-map-modalities-dinov2--siglip-2--v-jepa-2)
    - [4. Human poses](#4-human-poses)
- [Information on script arguments](#information-on-script-arguments)
- [Modalities tokenized on the fly](#modalities-tokenized-on-the-fly)

Tokenizer checkpoints are hosted at [🤗 EPFL-VILAB/Video-4M-tokenizers](https://huggingface.co/EPFL-VILAB/Video-4M-tokenizers). The tokenization scripts below download the matching tokenizer checkpoint automatically and cache it locally, so you don't need to download them manually. You only need to pass `--ckpt_path` if you want to use your own weights instead.

## Directory structure

RGB and the other modalities (obtained via pseudo labeling) should follow the directory structure below.
```
<data_root>/<split>/
├── rgb/
│   ├── vol_00/
│   │   ├── <clip_id>.mp4
│   │   └── ...
│   ├── vol_01/
│   └── ...
├── depth/
│   ├── vol_00/
│   │   ├── <clip_id>.npz
│   │   └── ...
│   └── ...
├── normals/
│   ├── vol_00/
│   │   ├── <clip_id>.npz
│   │   └── ...
│   └── ...
├── opticalflow/
│   ├── vol_00/
│   │   ├── <clip_id>.npz
│   │   └── ...
│   └── ...
└── human_poses/
    ├── vol_00/
    │   ├── <clip_id>.json
    │   └── ...
    └── ...
```

What each `.npz` is expected to contain:

| Modality | Key | Shape | Pre-cropped?                                                                          |
|---|---|---|---------------------------------------------------------------------------------------|
| Depth | `depth_video_raw` | `(N, H, W)` | No (whole video clip, one raw array)                                                  |
| Surface normals | `normal_video_raw` | `(N, H, W, 3)` | No (whole video clip, one raw array)                                                           |
| Optical flow | `frames` | `(n_crops, 17, H, W, 3)` | Yes -- already split into `n_crops` crops of 17 frames each, matching `crop_settings` |

Since spatial cropping affects optical flow maps, optical flow pseudo labeling has to run *after* the [crop settings](#1-crop-settings) exist for a clip (it needs to know the crop windows to pre-crop into).

Unlike the above modalities, we do not precompute feature-map modalities. They are computed on the fly from RGB videos during the tokenization process.

<details>
<summary>Human pose raw format</summary>

`human_poses/<vol>/<clip_id>.json` is the raw [TokenHMR](https://github.com/saidwivedi/TokenHMR) pseudo-labeling output for that clip -- one entry per source video frame, keyed by frame index as a string:

```json
{
  "frames": {
    "0": {
      "bbox_xyxy": [[...], ...],
      "pred_cam": [[...], ...],
      "pred_smpl_params": {
        "betas": [[...], ...],
        "global_orient": [[...], ...],
        "body_pose": [[...], ...]
      }
    },
    "1": {},
    "2": {"bbox_xyxy": [...], "...": "..."},
    "...": "..."
  }
}
```

Each top-level list is one entry per detected person in that frame (so a frame with 2 people has `bbox_xyxy` of length 2, etc.); a frame with no detections is an empty object `{}`. No `video_info` block is needed in the raw file -- [step 4](#4-human-poses) reads fps/height/width from the matching `rgb/` clip instead.

</details>

## Running the tokenization scripts

Let's now run the commands below to tokenize the different modalities. Note that you will need to run each command twice: once for `--split train`, and once for `--split test`.

### 1. Crop settings

As a first step, we generate `crop_settings/<vol>/<clip_id>.npy` for every RGB clip that doesn't already have one. It provides the spatial and temporal crop information for different views of the same video, and no tokenizer is loaded in this step.
For each video sample, we compute 7 crops that span different temporal windows of the video. We treat them as augmentations of the same video, and crops are randomly selected during pretraining.

```bash
OMP_NUM_THREADS=1 torchrun --nproc_per_node=1 tokenization_scripts/save_vq_tokens_video.py \
    --save_crop_settings_only \
    --data_root /path/to/k600-mm \
    --split train \
    --n_crops 7 \
    --verbose
```

### 2. RGB, depth, surface normals, and optical flow

We use the same script as before, but now specify the task. The matching tokenizer checkpoint is downloaded automatically from the Hub.

```bash
# --task rgb can change to depth, normals, opticalflow
OMP_NUM_THREADS=1 torchrun --nproc_per_node=1 tokenization_scripts/save_vq_tokens_video.py \
    --task rgb \
    --data_root /path/to/k600-mm \
    --split train \
    --n_crops 7 \
    --verbose
```

### 3. Feature-map modalities (DINOv2 / SigLIP 2 / V-JEPA 2)

For tokenizing feature maps, we use a separate tokenization script, which loads the feature-map tokenizer models through `vidtok_v2` modules.

`--tokenizer_id`, `--ckpt_path`, and `--input_size` are all derived automatically from `--task` (input resolution defaults to 224 for DINOv2/SigLIP 2 and 256 for V-JEPA 2, and the checkpoint is downloaded from the Hub).

```bash
# --task dinov2 can change to siglip2, vjepa2
OMP_NUM_THREADS=1 torchrun --nproc_per_node=1 tokenization_scripts/save_vq_tokens_video_feature_maps.py \
    --task dinov2 \
    --data_root /path/to/k600-mm \
    --split train \
    --n_crops 7 \
    --verbose
```

### 4. Human poses

For tokenizing 3D human poses, run the following command:
```bash
OMP_NUM_THREADS=1 torchrun --nproc_per_node=1 tokenization_scripts/save_vq_tokens_video_human_poses.py \
    --data_root /path/to/k600-mm \
    --split train \
    --verbose
```

## Information on script arguments

`--data_root`/`--split`/`--folder_suffix`/`--dryrun`/`--verbose` are common to all three scripts. `save_vq_tokens_video_human_poses.py` does not use the remaining arguments in the table below.

| Flag | Meaning |
|---|---|
| `--data_root` | Root containing `<split>/<modality>/vol_XX/...` (see [layout](#directory-structure)) |
| `--split` | `train`, `val`, or `""` if your data isn't split yet |
| `--n_crops` | Crops per clip (7 for K600-MM: one center crop + six others, 4s at 4 FPS each) |
| `--min_crop_scale` | Minimum spatial crop scale for the non-center crops |
| `--input_size` | Output token-grid input resolution (feature-map script only; auto-derived from `--task` if not set) |
| `--folder_suffix` | Output tokens are written to `<data_root>/<split>/<task>_<folder_suffix>/` -- set this to something meaningful, the default is a placeholder |
| `--force_load_crop` | Require `crop_settings` to already exist rather than computing them on the fly |
| `--corrupt_samples_log` | Path to a log from `find_corrupted_pseudolabels.py` -- if set, only re-tokenizes the listed (corrupted) samples |
| `--num_workers`, `--batch_size_dataloader`, `--batch_size` | Standard dataloading/batching knobs |
| `--dryrun` | Print what would be saved without writing any files |
| `--verbose` | Show a progress bar |

`save_vq_tokens_video_human_poses.py` does not use the above arguments.

## Modalities tokenized on the fly

Caption, transcription, and detection are tokenized on the fly at training time through the shared WordPiece text tokenizer. Class condition is a raw integer label that is used as an input modality only, through an input embedding layer that is trained as part of the Video-4M model.

Human poses are partially tokenized on the fly: the crop/resize and final string tokenization happen at training time too (using `crop_settings`), while the body poses are pre-encoded with the pose VQ-VAE tokenizer in [step 4](#4-human-poses).
