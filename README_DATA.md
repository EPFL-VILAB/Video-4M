# Data

This README covers how to get started with the K600-MM dataset. We also provide instructions on how K600-MM can be constructed from scratch.

## Table of contents
- [Using K600-MM](#using-k600-mm)
    - [Downloading Tokenized data](#tokenized-data)
    - [Dataset structure](#dataset-structure)
    - [Downloading raw RGB videos](#raw-rgb-videos)
- [Notes on constructing K600-MM from scratch](#notes-on-constructing-k600-mm-from-scratch)
    - [Pseudo labeling](#pseudo-labeling)
    - [Tokenization](#tokenization)


## Using K600-MM

We release K600-MM, the multimodal dataset used to pretrain Video-4M. K600-MM is based on [**Kinetics-600 (K600)**](https://www.deepmind.com/open-source/kinetics), a video action classification dataset that consists of RGB videos with class-category annotations only. It contains ~392K training and ~30K validation videos.


### Tokenized data
You can download the tokenized K600-MM dataset directly using the Hugging Face CLI:

```bash
hf download EPFL-VILAB/K600-MM --repo-type dataset --local-dir /path/to/k600-mm
```

You can also download individual modalities, without pulling the whole dataset:

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="EPFL-VILAB/K600-MM", repo_type="dataset", local_dir="/path/to/k600-mm",
    allow_patterns=["train/caption/*", "train/tok_video_rgb@128/*"],
)
```

You will also find a **`crop_settings`** folder, which stores each sample's temporal and spatial crop coordinates across different views of the video. Every ~10s source clip has **7** crop settings (7 crops of 4 seconds at 4 FPS, 17 frames each).

We use `train/` directly as `.tar` shards. For `test/`, we use the non-tar format, so please extract each `test/<modality>/vol_XX.tar` after downloading.

### Dataset structure

The final structure of the dataset folder looks like the following:

```
k600-mm/
├── train/
│   ├── caption/
│   │   ├── vol_00.tar
│   │   ├── vol_01.tar
│   │   ├── ...
│   │   └── vol_63.tar
│   ├── tok_video_rgb@128/
│   │   ├── vol_00.tar
│   │   ├── ...
│   │   └── vol_63.tar
│   ├── crop_settings/
│   │   ├── vol_00.tar
│   │   ├── ...
│   │   └── vol_63.tar
│   └── ...
└── test/
    ├── caption/
    │   ├── vol_00/
    │   │   ├── <clip_id>.txt
    │   │   └── ...
    │   ├── vol_01/
    │   ├── ...
    │   └── vol_63/
    ├── tok_video_rgb@128/
    │   ├── vol_00/
    │   ├── ...
    │   └── vol_63/
    └── ...
```

### Raw RGB videos

Kinetics-600's license doesn't allow redistributing the source videos. You can download them by following the instructions at [mmaction2's Kinetics-600](https://mmaction2.readthedocs.io/en/latest/dataset_zoo/kinetics.html).

Once downloaded, the directory structure should look like this, with `.mp4` files in each `vol_XX` sub-directory:

```
videos_train/
├── vol_00/
│   ├── <ytid>_<start>_<end>.mp4
│   └── ...
├── vol_01/
├── vol_02/
├── ...
└── vol_63/
```

Run `tools/split_kinetics600_raw_video.py` to align the raw videos to K600-MM's train/test split, using the annotation lists at [🤗 `EPFL-VILAB/K600-MM/annotations/`](https://huggingface.co/datasets/EPFL-VILAB/K600-MM/tree/main/annotations):

```bash
python tools/split_kinetics600_raw_video.py \
    --videos-train-dir /path/to/kinetics600/videos_train \
    --videos-val-dir /path/to/kinetics600/videos_val \
    --train-annotations kinetics600_train_list_videos.txt \
    --val-annotations kinetics600_val_list_videos.txt \
    --out-root /path/to/k600-mm
```
This will create `rgb` folders for both the train and test splits.
Next, remove any videos that aren't part of K600-MM (we filtered out clips shorter than 4 seconds) by checking against the `crop_settings` modality you've already downloaded:

```bash
python tools/filter_raw_rgb_to_tokenized_subset.py --k600mm-root /path/to/k600-mm
```

## Notes on constructing K600-MM from scratch

Here we additionally provide instructions on creating K600-MM dataset from scratch. Video-4M's training data is built from raw video in two steps: pseudo labeling to generate the additional modalities, then tokenization.

### Pseudo labeling

Starting from raw K600 clips, we use pseudo labeling to generate additional modalities. For this purpose, we use off-the-shelf specialist models, as listed in the table below.

| Modality | Pseudo labeler       | Homepage |
|---|---------------------------|---|
| RGB | NA (ground-truth)         | [link](https://www.deepmind.com/open-source/kinetics) |
| **Geometric modalities** |                           | |
| Depth | Video-Depth-Anything (v2) | [link](https://github.com/DepthAnything/Video-Depth-Anything) |
| Surface normal | NormalCrafter             | [link](https://github.com/Binyr/NormalCrafter) |
| 3D human pose | TokenHMR                  | [link](https://github.com/saidwivedi/TokenHMR) |
| **Motion modality** |                           | |
| Optical flow | DPFlow                    | [link](https://github.com/hmorimitsu/ptlflow) |
| **Semantic modalities** |                           | |
| SigLIP 2 | SigLIP 2                  | [link](https://github.com/google-research/big_vision/blob/main/big_vision/configs/proj/image_text/README_siglip2.md) |
| DINOv2 | DINOv2                    | [link](https://github.com/facebookresearch/dinov2) |
| V-JEPA 2 | V-JEPA 2                  | [link](https://github.com/facebookresearch/vjepa2) |
| Detection | Grounding DINO            | [link](https://github.com/IDEA-Research/GroundingDINO) |
| **1D / high-level modalities** |                           | |
| Caption | Gemini 2.0 Flash          | [link](https://ai.google.dev/gemini-api/docs/video-understanding) |
| Class category | NA (Kinetics ground-truth) | -- |
| Transcription | Gemini 2.0 Flash          | [link](https://ai.google.dev/gemini-api/docs/video-understanding) |

Each video clip (~10s) is split into 7 crops covering 4 seconds at 4 FPS (17 frames per crop).

### Tokenization

During training, all modalities are mapped to sets or sequences of discrete tokens using modality-specific tokenizers. See [README_TOKENIZATION.md](README_TOKENIZATION.md) for how to run the tokenization scripts yourself, e.g. on your own video dataset.
