#!/usr/bin/env python3
"""Organizes raw Kinetics-600 videos (downloaded via mmaction2's official
downloader, https://mmaction2.readthedocs.io/en/latest/dataset_zoo/kinetics.html)
into K600-MM's train/test, vol_XX-sharded layout.

mmaction2's downloader produces:
    videos_train/<class_name>/<ytid>_<start>_<end>.mp4
    videos_val/<class_name>/<ytid>_<start>_<end>.mp4

K600-MM's annotation lists (uploaded to the EPFL-VILAB/K600-MM Hub repo under
annotations/, also included in this repo at kinetics600_train_list_videos.txt
/ kinetics600_val_list_videos.txt) instead record, one video per line:

    vol_XX/<ytid>_<start>_<end>.mp4 <label>

This script looks up each annotation-list filename inside your downloaded
videos_train/ or videos_val/ tree (searching across all class-name
subfolders, since class name doesn't matter here) and moves it to:

    <out_root>/train/rgb/vol_XX/<ytid>_<start>_<end>.mp4
    <out_root>/test/rgb/vol_XX/<ytid>_<start>_<end>.mp4

(val -> "test", matching K600-MM's own split naming.)

Files listed in the annotations but missing from your download (e.g. videos
that have since been taken down from YouTube) are skipped, with a count
printed at the end -- this is normal for Kinetics and not a bug.

Usage:
    python split_kinetics600_raw_video.py \\
        --videos-train-dir /path/to/kinetics600/videos_train \\
        --videos-val-dir /path/to/kinetics600/videos_val \\
        --train-annotations kinetics600_train_list_videos.txt \\
        --val-annotations kinetics600_val_list_videos.txt \\
        --out-root /path/to/k600-mm
"""
import argparse
import shutil
from pathlib import Path


def index_videos(videos_dir):
    """Walks videos_dir once and returns {filename: full_path}, so per-annotation
    lookups below are O(1) instead of re-walking the tree per file."""
    index = {}
    for p in Path(videos_dir).rglob("*.mp4"):
        index[p.name] = p
    return index


def parse_annotations(annotations_path):
    """Yields (vol, filename) for each line, e.g. 'vol_18/xyz_000004_000014.mp4 501'."""
    with open(annotations_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rel_path = line.split()[0]  # drop the trailing label index
            vol, filename = rel_path.split("/", 1)
            yield vol, filename


def move_split(videos_dir, annotations_path, out_split_dir, copy=False):
    index = index_videos(videos_dir)
    print(f"Indexed {len(index)} videos under {videos_dir}")

    n_moved, n_missing = 0, 0
    for vol, filename in parse_annotations(annotations_path):
        src = index.get(filename)
        if src is None:
            n_missing += 1
            continue
        dest_dir = out_split_dir / "rgb" / vol
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / filename
        if dest.exists():
            continue
        if copy:
            shutil.copy2(src, dest)
        else:
            shutil.move(str(src), str(dest))
        n_moved += 1

    print(f"{out_split_dir.name}: {n_moved} videos placed, {n_missing} listed in "
          f"annotations but not found under {videos_dir} (likely no longer available on YouTube)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--videos-train-dir", required=True, type=Path,
                         help="mmaction2's downloaded videos_train/ directory")
    parser.add_argument("--videos-val-dir", required=True, type=Path,
                         help="mmaction2's downloaded videos_val/ directory")
    parser.add_argument("--train-annotations", default="kinetics600_train_list_videos.txt", type=Path)
    parser.add_argument("--val-annotations", default="kinetics600_val_list_videos.txt", type=Path)
    parser.add_argument("--out-root", required=True, type=Path,
                         help="Where to create train/rgb/ and test/rgb/ (e.g. your K600-MM download directory)")
    parser.add_argument("--copy", action="store_true",
                         help="Copy instead of move (default: move, to avoid duplicating large video files)")
    args = parser.parse_args()

    move_split(args.videos_train_dir, args.train_annotations, args.out_root / "train", copy=args.copy)
    move_split(args.videos_val_dir, args.val_annotations, args.out_root / "test", copy=args.copy)

    print("Done. Next: run filter_raw_rgb_to_tokenized_subset.py to drop any videos "
          "not actually present in K600-MM's tokenized data (e.g. ones that failed pseudo-labeling).")


if __name__ == "__main__":
    main()
