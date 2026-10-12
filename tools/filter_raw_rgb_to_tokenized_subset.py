#!/usr/bin/env python3
"""Removes raw RGB videos that aren't actually part of K600-MM's tokenized
data, so your local rgb/ folder exactly matches what every other modality
was built from.

Not every raw Kinetics-600 clip made it into K600-MM (e.g. some failed
pseudo-labeling, or the source video was unavailable at processing time).
`crop_settings` -- one of K600-MM's tokenized modalities, downloaded from
the Hub like any other -- mirrors the same train/test + vol_XX directory
structure as rgb, but stores one `.npy` file per clip (the same filename
stem, `.npy` instead of `.mp4`) recording that clip's temporal and spatial
crop coordinates. It's the definitive list of which clips are actually in
K600-MM, so this script uses it as the filter: for each rgb/<split>/vol_XX/
folder, delete any .mp4 whose stem has no matching crop_settings/<split>/vol_XX
entry.

crop_settings is downloaded from the Hub as WebDataset shards
(crop_settings/<split>/vol_XX.tar, one per shard) -- this script reads each
shard's member list directly (via the tarfile index, not by extracting
every file) rather than requiring you to unpack them all first.

Usage:
    python filter_raw_rgb_to_tokenized_subset.py \\
        --k600mm-root /path/to/k600-mm \\
        --splits train test
"""
import argparse
import tarfile
from pathlib import Path


def valid_stems_for_vol(crop_settings_tar_path):
    """Returns the set of clip stems (filename without extension) actually
    present in this crop_settings shard."""
    with tarfile.open(crop_settings_tar_path) as tf:
        return {Path(name).stem for name in tf.getnames() if name.endswith(".npy")}


def filter_split(k600mm_root, split):
    rgb_dir = k600mm_root / split / "rgb"
    crop_settings_dir = k600mm_root / split / "crop_settings"

    if not rgb_dir.is_dir():
        print(f"Skipping {split}: {rgb_dir} not found")
        return
    if not crop_settings_dir.is_dir():
        print(f"Skipping {split}: {crop_settings_dir} not found -- download the "
              f"crop_settings modality from EPFL-VILAB/K600-MM first")
        return

    n_removed, n_kept = 0, 0
    for vol_dir in sorted(rgb_dir.glob("vol_*")):
        vol = vol_dir.name
        crop_settings_tar = crop_settings_dir / f"{vol}.tar"
        if not crop_settings_tar.is_file():
            print(f"WARNING: {crop_settings_tar} not found, skipping {vol_dir} entirely (nothing removed)")
            continue

        valid_stems = valid_stems_for_vol(crop_settings_tar)
        for video_path in vol_dir.glob("*.mp4"):
            if video_path.stem in valid_stems:
                n_kept += 1
            else:
                video_path.unlink()
                n_removed += 1

    print(f"{split}: kept {n_kept} videos, removed {n_removed} not present in crop_settings")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k600mm-root", required=True, type=Path,
                         help="Directory containing train/ and test/ (both rgb/ and the downloaded crop_settings/)")
    parser.add_argument("--splits", nargs="+", default=["train", "test"], choices=["train", "test"])
    args = parser.parse_args()

    for split in args.splits:
        filter_split(args.k600mm_root, split)


if __name__ == "__main__":
    main()
