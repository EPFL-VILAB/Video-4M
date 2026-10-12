"""
Reusable inference pipeline for the Video-4M notebooks.

This is a thin, notebook-friendly wrapper around code that already lives on
this branch: run_generation.py's model/tokenizer loaders (get_model,
setup_modality_info, load_tokenizers), fourm/models/generate.py's
GenerationSampler, and dataset_visualization/helper_functions.py's decoding
utilities. Nothing here reimplements the generation logic -- it just gives
that logic an explicit, notebook-friendly shape instead of the
argparse/dataset-loader-driven CLI shape run_generation.py needs for batch
evaluation.

load_tokenizers() and load_model() return plain Tokenizers/Model objects --
hold onto them as notebook variables and pass them explicitly to every
function below that needs them (build_batched_sample(), run_generation(),
decode_results(), ...), the same way batched_sample/schedule/target_domains
get threaded through. Nothing is read from hidden global state.

Model and tokenizer checkpoints are downloaded from the public Hugging Face
Hub repos the first time they're needed (or read from the FOURM_LOCAL_*
env vars below, for local/cluster testing without network access). Curated
example clips come from the public EPFL-VILAB/Video-4M-examples dataset repo
the same way.
"""
import os
import io
import sys
import json
import contextlib
from pathlib import Path
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from tokenizers import Tokenizer
from einops import rearrange
from huggingface_hub import hf_hub_download
from decord import VideoReader, cpu
import torchvision.transforms.functional as TF
import torchvision.transforms as T

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# fourm/utils/plotting_utils.py tries to load an old, superseded HMR2-based
# pose renderer at import time (module-level try/except) and prints a long
# "Human pose dependencies are not installed..." warning when that fails --
# harmless here since human_poses rendering goes through our own TokenHMR
# setup below instead, but worth muting so it doesn't look like a real error.
with contextlib.redirect_stdout(io.StringIO()):
    import run_generation as rg  # noqa: E402 -- reuses get_model / setup_modality_info / load_tokenizers as-is
    from fourm.models.generate import (  # noqa: E402
        GenerationSampler,
        build_chained_generation_schedules,
        init_empty_target_modality,
    )
    from fourm.data.modality_transforms import VideoDetectionTransform  # noqa: E402
    from fourm.utils.plotting_utils import visualize_temporal_bboxes, decode_dict_text_modalities  # noqa: E402
    from dataset_visualization.helper_functions import (  # noqa: E402
        image_mask_first_frame_conditional,
        pop_conditioning_domain,
        FeatureToPCAConverter,
        load_and_decode_tokens,
        tensor_to_uint8,
        resize_and_duplicate,
        convert_raw_optical_flow,
        save_video_with_imageio,
        concat_videos_horizontally_np,
        merge_tokens_with_frames,
        merge_detection_tokens_with_sentinel_tokens,
        transform_tensor_with_markers,
        create_frame_ids,
        convert_dict_to_tensors,
    )

# TokenHMR renders human_poses' decoded SMPL parameters into a mesh overlay
# video. It's a separate, non-commercial-research-licensed package that
# isn't vendored in this repo (see https://github.com/saidwivedi/TokenHMR),
# so it's entirely optional: if it's not importable, human_poses generation
# still runs and its tokens still get decoded into pose parameters -- see
# _summarize_human_poses -- just without the mesh-overlay video, which needs
# TokenHMR's SMPL layer and renderer to produce.
#
# If you've cloned it locally, it's picked up automatically -- no manual
# PYTHONPATH edits or copying its checkpoint into this repo needed. Checked
# in order: the TOKENHMR_PATH env var (if set), a sibling of this repo
# (../TokenHMR), then inside this repo (TokenHMR/, gitignored). Whichever is
# found first is used both for sys.path (below) and, later, as the base
# directory TOKHMR_CHECKPOINT_PATH etc. look for TokenHMR's own
# data/checkpoints/ under -- so `git clone` the checkpoint's usual
# data/checkpoints/ folder straight into the clone and nothing else is
# needed.
def _find_tokenhmr_root():
    for candidate in (
        os.environ.get("TOKENHMR_PATH"),
        REPO_ROOT.parent / "TokenHMR",
        REPO_ROOT / "TokenHMR",
    ):
        if not candidate:
            continue
        candidate = Path(candidate)
        if (candidate / "tokenhmr").is_dir():
            return candidate
    return None


TOKENHMR_ROOT = _find_tokenhmr_root()
if TOKENHMR_ROOT is not None and str(TOKENHMR_ROOT) not in sys.path:
    sys.path.insert(0, str(TOKENHMR_ROOT))

try:
    from tokenhmr.lib.models import load_tokenhmr  # noqa: E402
    from tokenhmr.lib.utils.renderer import Renderer, cam_crop_to_full  # noqa: E402
    TOKENHMR_AVAILABLE = True
except ImportError:
    TOKENHMR_AVAILABLE = False

FPS = 4.0

# (domain, autoregression_scheme, decoding_steps, token_decoding_schedule,
#  tokens_per_target, temperature, cfg_scale) -- same values run_generation.py
# uses for its own CONFIGS dict (main.py's tuned generation hyperparameters).
DETECTION_SIZE = 750
# human_poses' token budget for a full 17-frame clip (like 'det', a
# variable-length text sequence, not a fixed spatial token grid).
HUMAN_POSE_SIZE = 4675
CONFIGS = {
    "siglip": ("tok_video_siglipv2@224", "roar", 50, "linear", 980, 1.0, 2.0),
    "dinov2": ("tok_video_dinov2@224", "roar", 20, "linear", 1280, 3.0, 3.0),
    "vjepa": ("tok_video_vjepa@256", "roar", 20, "linear", 1024, 5.0, 1.0),
    "caption": ("caption", "autoregressive", None, None, 256, 3.0, 1.0),
    "transcription": ("transcription", "autoregressive", None, None, 450, 3.0, 1.0),
    "det": ("det", "autoregressive", None, None, DETECTION_SIZE, 2.0, 1.0),
    "depth": ("tok_video_depth@128", "roar", 30, "linear", 1280, 0.5, 2.0),
    "normal": ("tok_video_normal@128", "roar", 30, "linear", 1280, 0.5, 2.0),
    "opticalflow": ("tok_video_opticalflow@128", "roar", 30, "linear", 1280, 0.2, 2.0),
    "rgb": ("tok_video_rgb@128", "roar", 100, "linear", 1280, 0.1, 2.0),
    "human_poses": ("human_poses", "autoregressive", None, None, HUMAN_POSE_SIZE, 0.001, 2.0),
}

# Display-only metadata for notebook use (e.g. the tokenizer overview
# table) -- both keyed by CONFIGS' modality keys. MODALITY_NAME gives each
# one a human-readable label; TOKENIZER_FAMILY names which tokenizer
# produces its tokens.
MODALITY_NAME = {
    "rgb": "RGB",
    "depth": "Depth",
    "normal": "Surface Normals",
    "opticalflow": "Optical Flow",
    "siglip": "SigLIP 2",
    "dinov2": "DINOv2",
    "vjepa": "VJEPA 2",
    "caption": "Caption",
    "transcription": "Transcription",
    "det": "Bounding Boxes",
    "human_poses": "Human Poses",
    "class": "Class Condition",
}


def pretty_label(label):
    """Turns a video_grid cell label into its human-readable display name.
    label can be a bare modality key ("rgb") or a modality key followed by a
    parenthesized suffix ("rgb (input)", 'det ("camel")') -- the suffix is
    kept as-is, only the modality name itself is replaced. Labels that don't
    start with a known modality key (e.g. "your video") pass through
    unchanged.
    """
    for modality_key in sorted(MODALITY_NAME, key=len, reverse=True):
        if label == modality_key or label.startswith(modality_key + " ("):
            return MODALITY_NAME[modality_key] + label[len(modality_key):]
    return label
TOKENIZER_FAMILY = {
    "rgb": "VidTok (causal, FSQ)",
    "depth": "VidTok (causal, FSQ)",
    "normal": "VidTok (causal, FSQ)",
    "opticalflow": "VidTok (causal, FSQ)",
    "siglip": "SigLIP2 encoder + adapted VidTok (causal, FSQ)",
    "dinov2": "DINOv2 encoder + adapted VidTok (causal, FSQ)",
    "vjepa": "V-JEPA2 encoder + adapted VidTok (causal, FSQ)",
    "caption": "WordPiece",
    "transcription": "WordPiece",
    "det": "WordPiece with special tokens",
    "human_poses": "WordPiece with special tokens + pose VQVAE",
    "class": "Embedding lookup table (600 action categories), learned during pretraining",
}

CHAIN_PRESETS = {
    "rgb_to_others": {
        "chain": ["depth", "normal", "siglip", "det", "caption", "transcription", "dinov2", "vjepa", "opticalflow"],
    },
    "text_to_rgb": {
        "chain": ["transcription", "siglip", "det", "depth", "rgb"],
    },
}

SPECIAL_TOKENS_DET_NAMES = [f"[FRAME_{i}]" for i in range(1, 18)]
# transcription is split into up to 4 quarter-clip segments at training time
# (see fourm/data/masking.py), each tagged with one of these sentinels.
SPECIAL_TOKENS_TRANSCRIPTION_NAMES = ["[SEC_1]", "[SEC_2]", "[SEC_3]", "[SEC_4]"]

# --- Future (forecasting) prediction -----------------------------------------
# Rather than giving a modality's tokens in full (as generate() does above),
# only its first `seed_tokens` tokens are given -- the model completes the
# rest of that same modality's video (temporal extrapolation) alongside every
# other modality in the chain.
FUTURE_CHAIN = ["caption", "transcription", "siglip", "vjepa", "dinov2", "det", "depth", "normal", "opticalflow", "rgb"]

# rgb/depth/normal/opticalflow share VidTok's causal frame layout (1280
# tokens = 5 causal blocks -- block 0 is 1 frame, each subsequent block is 4
# frames), which is what makes the 256/512-seed-token "first frame" /
# "first 5 frames" framing correct for them. siglip/dinov2/vjepa use a
# different per-frame tokenizer layout and aren't supported as forecasting
# seeds here (vjepa's tokenizer is non-causal, so partial conditioning isn't
# well-defined for it at all). 'det' is supported too, via a different
# mechanism (see _build_det_partial_conditioning) since it's a
# variable-length text sequence, not a fixed spatial token grid.
FUTURE_SEED_MODALITIES = ["rgb", "depth", "normal", "opticalflow", "det"]
# seed_tokens -> raw frames actually given: 256 tokens = 1 frame (block 0
# alone), 512 tokens = 5 frames (block 0 + one 4-frame block). Also reused as
# a frame count for 'det' (see SEED_TOKENS_TO_FRAMES).
FUTURE_SEED_TOKEN_OPTIONS = {"first_frame": 256, "first_5_frames": 512}
SEED_TOKENS_TO_FRAMES = {256: 1, 512: 5}

# --- det partial (future-prediction seed) conditioning -----------------------
# Unlike image_mask_first_frame_conditional's fixed-token-count prefix (used
# for rgb/depth/normal/opticalflow above), det's seed is a *frame count*:
# find where the (n_frames+1)-th frame's sentinel token starts in the
# tokenized sequence, and give everything before that as input context.
DET_SENTINEL_TOKENS = [f"[S_{i}]" for i in range(1, 22)]
DET_S1_VOCAB_ID = 5  # [S_1]'s fixed vocab id in the shared text tokenizer
# frame count n -> vocab id of the sentinel marking the START of frame n+1
# (the boundary to slice at for "first n frames given").
DET_SENTINEL_VOCAB_MAPPING = {i: i + 5 for i in range(1, 18)}

# Video-4M is released at a few model sizes, each with its own pretraining
# config (same architecture, different width/depth) -- pick one by name.
# Video-4M_Pred_L is a variant of Video-4M_L (identical architecture, see
# both configs' `model:` field) whose pretraining input-output mixture is
# biased toward predicting video from sparse modalities (caption/
# transcription) and toward forecasting tasks; its config only differs from
# Video-4M_L's in which data_config/alphas_config it points at.
# Video-4M_L and Video-4M_Pred_L have published checkpoints on the Hub;
# the other sizes' configs are here for reference (e.g. for training your own).
MODEL_CONFIGS = {
    "Video-4M_B": REPO_ROOT / "cfgs/default/video-4m/models/main/Video-4M_B_pretraining_config.yaml",
    "Video-4M_L": REPO_ROOT / "cfgs/default/video-4m/models/main/Video-4M_L_pretraining_config.yaml",
    "Video-4M_Pred_L": REPO_ROOT / "cfgs/default/video-4m/models/main/Video-4M_Pred_L_pretraining_config.yaml",
    "Video-4M_XL": REPO_ROOT / "cfgs/default/video-4m/models/main/Video-4M_XL_pretraining_config.yaml",
}
DEFAULT_MODEL_NAME = "Video-4M_L"
VIDTOK_TOKENIZER_ID = "vidtok_fsq_causal_488_32768"
VJEPA_CONFIG_PATH = REPO_ROOT / "tokenization_scripts/configs/vjepa_l1_176_211_16807.yaml"
DINOV2_CONFIG_PATH = REPO_ROOT / "tokenization_scripts/configs/dinov2_l1_176_411_16807.yaml"
SIGLIPV2_CONFIG_PATH = REPO_ROOT / "tokenization_scripts/configs/siglip_ens_176_411_16807.yaml"
HUMAN_POSES_TOKENIZER_ID = "EPFL-VILAB/4M_tokenizers_human-poses_1k_8"

# --- Hugging Face Hub distribution -------------------------------------------
# Same public repos used elsewhere in this project (e.g. the Gradio Space) --
# not something specific to this pipeline, just where the checkpoints live.
MODEL_REPO = os.environ.get("FOURM_MODEL_REPO", "EPFL-VILAB/Video-4M-models")
TOKENIZERS_REPO = os.environ.get("FOURM_TOKENIZERS_REPO", "EPFL-VILAB/Video-4M-tokenizers")
EXAMPLES_REPO = os.environ.get("FOURM_EXAMPLES_REPO", "EPFL-VILAB/Video-4M-examples")
_LOCAL_EXAMPLES_DIR = os.environ.get("FOURM_LOCAL_EXAMPLES_DIR")

# model_name -> checkpoint path within MODEL_REPO. Only the entries listed
# here have a checkpoint actually published on the Hub; requesting another
# entry of MODEL_CONFIGS raises a clear error instead of a 404 deep in
# hf_hub_download. Video-4M_L used to point at Video-4M-Pred-L.pth as a
# stopgap (Video-4M-L.pth wasn't uploaded yet) -- now that both exist on
# the Hub, each model_name maps to its own real checkpoint.
MODEL_CHECKPOINT_FILES = {
    "Video-4M_L": "main_model/Video-4M-L.pth",
    "Video-4M_Pred_L": "main_model/Video-4M-Pred-L.pth",
}
TOKENIZER_WEIGHT_FILES = {
    "vidtok_rgb": "rgb/ckpt.ckpt",
    "vidtok_normal": "surface-normals/ckpt.ckpt",
    "vidtok_depth": "depth/ckpt.ckpt",
    "vidtok_opticalflow": "opticalflow/ckpt.ckpt",
    "vjepa": "v-jepa-2/ckpt.ckpt",
    "dinov2": "dinov2/ckpt.ckpt",
    "siglipv2": "siglip-2/ckpt.ckpt",
}
# Set these to point straight at local checkpoints (cluster/offline testing)
# instead of downloading from the Hub.
_LOCAL_ENV_VARS = {
    "main_model": "FOURM_LOCAL_MODEL_PATH",
    "vidtok_rgb": "FOURM_LOCAL_VIDTOK_RGB",
    "vidtok_normal": "FOURM_LOCAL_VIDTOK_NORMAL",
    "vidtok_depth": "FOURM_LOCAL_VIDTOK_DEPTH",
    "vidtok_opticalflow": "FOURM_LOCAL_VIDTOK_OPTICALFLOW",
    "vjepa": "FOURM_LOCAL_VJEPA",
    "dinov2": "FOURM_LOCAL_DINOV2",
    "siglipv2": "FOURM_LOCAL_SIGLIPV2",
}


def _download(name, model_name=None):
    local_path = os.environ.get(_LOCAL_ENV_VARS[name])
    if local_path:
        return local_path
    if name == "main_model":
        if model_name not in MODEL_CHECKPOINT_FILES:
            raise ValueError(
                f"No checkpoint published for {model_name!r} on {MODEL_REPO} -- "
                f"available sizes: {list(MODEL_CHECKPOINT_FILES)}"
            )
        return hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_CHECKPOINT_FILES[model_name])
    return hf_hub_download(repo_id=TOKENIZERS_REPO, filename=TOKENIZER_WEIGHT_FILES[name])


# --- Curated example clips ---------------------------------------------------
# One HF *dataset* repo, laid out one subfolder per modality, files named by
# a shared "stem" per clip -- same layout as the pretraining tar shards.
_EXAMPLE_SUBFOLDERS = {
    "rgb": ("tok_video_rgb@128", ".npy"),
    "depth": ("tok_video_depth@128", ".npy"),
    "normal": ("tok_video_normal@128", ".npy"),
    "opticalflow": ("tok_video_opticalflow@128", ".npy"),
    "siglip": ("tok_video_siglipv2@224", ".npy"),
    "dinov2": ("tok_video_dinov2@224", ".npy"),
    "vjepa": ("tok_video_vjepa@256", ".npy"),
    "det": ("det", ".json"),
    "caption": ("caption", ".json"),
    "transcription": ("transcription", ".json"),
    "crop_settings": ("crop_settings", ".npy"),
}


def _example_file(key, stem):
    subfolder, ext = _EXAMPLE_SUBFOLDERS[key]
    path_in_repo = f"{subfolder}/{stem}{ext}"
    if _LOCAL_EXAMPLES_DIR:
        return os.path.join(_LOCAL_EXAMPLES_DIR, path_in_repo)
    return hf_hub_download(repo_id=EXAMPLES_REPO, filename=path_in_repo, repo_type="dataset")


def list_examples():
    """Returns the list of curated example clip stems available to generate from."""
    if _LOCAL_EXAMPLES_DIR:
        manifest_path = os.path.join(_LOCAL_EXAMPLES_DIR, "examples.json")
    else:
        manifest_path = hf_hub_download(repo_id=EXAMPLES_REPO, filename="examples.json", repo_type="dataset")
    with open(manifest_path) as f:
        return json.load(f)["examples"]


def load_example(stem):
    """Loads one curated example clip's pre-tokenized data for every modality."""
    return {
        "rgb": np.load(_example_file("rgb", stem))[0],
        "depth": np.load(_example_file("depth", stem))[0],
        "normal": np.load(_example_file("normal", stem))[0],
        "opticalflow": np.load(_example_file("opticalflow", stem))[0],
        "siglip": np.load(_example_file("siglip", stem))[0],
        "dinov2": np.load(_example_file("dinov2", stem))[0],
        "vjepa": np.load(_example_file("vjepa", stem))[0],
        "crop_settings": np.load(_example_file("crop_settings", stem)),
        "detection_dict": json.load(open(_example_file("det", stem), "rb")),
        "caption": json.load(open(_example_file("caption", stem), "rb"))[0],
        "transcription": json.load(open(_example_file("transcription", stem), "rb"))[0],
    }


# --- Pipeline loading ---------------------------------------------------------

@dataclass
class Tokenizers:
    """Every modality's tokenizer, bundled together by load_tokenizers().
    Hold onto the returned object and pass it explicitly to every function
    below that needs to turn a modality into tokens or back --
    build_batched_sample(), decode_results(), decode_example_modality(),
    tokenize_raw_video(), etc.
    """
    text_tokenizer: Tokenizer
    modality_config: dict
    modality_info: dict
    args: SimpleNamespace
    device: str


@dataclass
class Model:
    """Video-4M's transformer + sampler, bundled together by load_model().
    Hold onto the returned object and pass it explicitly to
    run_generation() -- the only step that actually needs the model itself,
    as opposed to its tokenizers.
    """
    model: torch.nn.Module
    sampler: GenerationSampler
    model_name: str


_TOKENIZERS_CACHE = None
_MODEL_CACHE = None


def _build_args(model_name):
    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model_name {model_name!r} -- available: {list(MODEL_CONFIGS)}")
    with open(MODEL_CONFIGS[model_name]) as f:
        cfg = yaml.safe_load(f)
    args = SimpleNamespace(**cfg)
    args.num_register_tokens = 0
    args.text_tokenizer_path = str(REPO_ROOT / cfg["tokenizer_path"])

    data_config_path = REPO_ROOT / args.data_config
    with open(data_config_path) as f:
        data_config = yaml.safe_load(f)
    train_config = data_config["train"]["datasets"]
    args.in_domains = sorted(set.union(*[set(c["in_domains"].split("-")) for c in train_config.values()]))
    args.out_domains = sorted(set.union(*[set(c["out_domains"].split("-")) for c in train_config.values()]))
    args.all_domains = sorted(set(args.in_domains) | set(args.out_domains))
    return args


@contextlib.contextmanager
def _quiet_tokenizer_loading():
    """vidtok's autoencoder/LPIPS/loss modules print a few routine lines per
    checkpoint while loading (checkpoint path, LPIPS weights, loss-dims
    info) -- not useful for notebook use, and loud enough across 4
    tokenizers to be worth silencing.

    They print via rich's shared global console rather than plain print(),
    so muting that console directly (Console.quiet) is what reliably
    silences them -- some Jupyter frontends wrap sys.stdout in ways a plain
    contextlib.redirect_stdout doesn't consistently catch, but rich resolves
    its console's quiet flag itself regardless of what sys.stdout is.
    """
    from rich import get_console
    console = get_console()
    was_quiet = console.quiet
    console.quiet = True
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            yield
    finally:
        console.quiet = was_quiet


def load_tokenizers(device=None):
    """Downloads and loads the shared text tokenizer plus every modality's
    dedicated tokenizer (VidTok for rgb/depth/normal/opticalflow, the
    SigLIP2/DINOv2/V-JEPA2 encoder+quantizer stacks) into a Tokenizers
    object.

    These are the same checkpoints regardless of which Video-4M size you
    load with load_model() -- MODEL_CONFIGS' yaml files only differ in the
    `model` (transformer architecture) field, so DEFAULT_MODEL_NAME's is
    read here purely as a convenient, size-independent source for the
    shared data/tokenizer config.

    Safe to call repeatedly -- only does the (slow) loading work on the
    first call.
    """
    global _TOKENIZERS_CACHE
    if _TOKENIZERS_CACHE is not None:
        return _TOKENIZERS_CACHE

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    args = _build_args(DEFAULT_MODEL_NAME)
    args.device = device

    args.vidtok_tokenizer_id = VIDTOK_TOKENIZER_ID
    args.rgb_ckpt_path = _download("vidtok_rgb")
    args.normal_ckpt_path = _download("vidtok_normal")
    args.opticalflow_ckpt_path = _download("vidtok_opticalflow")
    args.depth_ckpt_path = _download("vidtok_depth")
    args.human_poses_tokenizer_id = HUMAN_POSES_TOKENIZER_ID
    args.dinov2_config_path = str(DINOV2_CONFIG_PATH)
    args.dinov2_ckpt_path = _download("dinov2")
    args.vjepa2_config_path = str(VJEPA_CONFIG_PATH)
    args.vjepa2_ckpt_path = _download("vjepa")
    args.siglip2_config_path = str(SIGLIPV2_CONFIG_PATH)
    args.siglip2_ckpt_path = _download("siglipv2")

    text_tokenizer = Tokenizer.from_file(args.text_tokenizer_path)
    modality_info = rg.setup_modality_info(args)
    # Reuses run_generation.py's load_tokenizers as-is: loads every VQ
    # tokenizer and returns a ready {domain: {tokenizer, frames, ...}} dict
    # for decoding generated tokens back into videos.
    with _quiet_tokenizer_loading():
        modality_config = rg.load_tokenizers(args, device)

    _TOKENIZERS_CACHE = Tokenizers(
        text_tokenizer=text_tokenizer,
        modality_config=modality_config,
        modality_info=modality_info,
        args=args,
        device=device,
    )

    # human_poses' VQVAE tokenizer is already loaded above (part of
    # modality_config); TokenHMR, the separate package that renders its
    # decoded pose parameters into a mesh-overlay video, is checked here so
    # its availability is visible up front instead of only being discovered
    # the first time a human_poses generation quietly falls back to text.
    _, tokhmr_message = human_pose_rendering_status()
    print(tokhmr_message)

    return _TOKENIZERS_CACHE


def load_model(tokenizers, model_name=None):
    """Initializes Video-4M's transformer into a Model object -- picks the
    architecture matching `model_name` (one of MODEL_CONFIGS, e.g.
    "Video-4M_B" / "Video-4M_L" / "Video-4M_XL"), then downloads and loads
    that size's checkpoint from the Hub. Requires a Tokenizers object from
    load_tokenizers() first, since building the model needs its
    modality_info.

    model_name=None reuses whichever model is already loaded (loading
    DEFAULT_MODEL_NAME if none is). Pass model_name explicitly to pick a
    size or switch to a different one.

    Safe to call repeatedly -- only does the (slow) loading work again if
    model_name is given and differs from what's already loaded.
    """
    global _MODEL_CACHE

    if model_name is None:
        if _MODEL_CACHE is not None:
            return _MODEL_CACHE
        model_name = DEFAULT_MODEL_NAME
    elif _MODEL_CACHE is not None and _MODEL_CACHE.model_name == model_name:
        return _MODEL_CACHE

    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model_name {model_name!r} -- available: {list(MODEL_CONFIGS)}")
    with open(MODEL_CONFIGS[model_name]) as f:
        model_arch = yaml.safe_load(f)["model"]

    args = tokenizers.args
    args.model = model_arch  # the only field that actually varies by size -- see load_tokenizers' docstring
    model = rg.get_model(args, tokenizers.modality_info).to(tokenizers.device)

    state_dict = torch.load(_download("main_model", model_name), map_location="cpu", weights_only=False)["model"]
    state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    _MODEL_CACHE = Model(model=model, sampler=GenerationSampler(model), model_name=model_name)
    return _MODEL_CACHE


# --- Conditioning setup -------------------------------------------------------

def _process_example_detections(example):
    """Runs an example's ground-truth detections through the same crop-aware
    preprocessing used at training/tokenization time. Returns (tokens,
    per_frame_instance_counts), shared by the two text-sequence builders below.
    """
    detection_transforms = VideoDetectionTransform(
        det_threshold=0.2, det_max_instances=None, bbox_order="dist_to_orig", coord_bins=1000, min_visibility=0.0
    )
    starting_time, ending_time, i, j, h, w, h_flip = example["crop_settings"][0]
    processed = detection_transforms.image_augment(
        example["detection_dict"], (starting_time, ending_time, i, j, h, w), False, None, (None, None), None, None
    )
    return detection_transforms.postprocess(processed)


def _build_det_sequence(example):
    """Builds the '[FRAME_i] token token ... [EOS] [FRAME_i+1] ...' text
    sequence for an example's ground-truth detections -- used both to
    tokenize det as full conditioning (_set_full_conditioning) and to render
    it as a preview video (decode_example_modality).
    """
    gt_processed, per_frame_counts = _process_example_detections(example)
    return merge_tokens_with_frames(gt_processed, SPECIAL_TOKENS_DET_NAMES, per_frame_counts)


def _det_sequence(example):
    """example["det"], if already a string, is a pre-built
    '[FRAME_i] ... [EOS] ...' sequence -- e.g. hand-edited detection labels,
    the same idea as overriding example["caption"] with a custom caption --
    and is used as-is instead of being derived from ground-truth detections.
    """
    if isinstance(example.get("det"), str):
        return example["det"]
    return _build_det_sequence(example)


def _build_det_sentinel_sequence(example):
    """Same detection preprocessing as _build_det_sequence, but tagged with
    [S_i] sentinel tokens instead of [FRAME_i] -- only used for det partial
    (future-prediction seed) conditioning, see _build_det_partial_conditioning.
    """
    gt_processed, per_frame_counts = _process_example_detections(example)
    return merge_detection_tokens_with_sentinel_tokens(gt_processed, DET_SENTINEL_TOKENS, per_frame_counts)


def _build_transcription_sequence(example):
    """Builds the '[SEC_1] text [EOS] [SEC_2] text [EOS] ...' text sequence
    for an example's per-quarter-clip transcription segments -- the same
    [SEC_i]-tagged format used at training time (fourm/data/masking.py),
    used both to tokenize transcription as full conditioning
    (_set_full_conditioning) and to render it as a preview
    (decode_example_modality).
    """
    return " ".join(
        f"{token} {text} [EOS]" for token, text in zip(SPECIAL_TOKENS_TRANSCRIPTION_NAMES, example["transcription"])
    )


def _set_full_conditioning(batched_sample, modality_key, example, text_tokenizer, device):
    """Fills in batched_sample[domain] with modality_key given as full
    (complete, non-partial) conditioning -- i.e. every one of its tokens is
    given as input, none of it is a generation target.

    human_poses isn't handled here -- it's generation-only for now, since the
    curated EPFL-VILAB/Video-4M-examples clips don't include ground-truth
    poses to condition on.
    """
    eos_id = text_tokenizer.token_to_id("[EOS]")

    if modality_key == "caption":
        seq_ids = text_tokenizer.encode(example["caption"]).ids + [eos_id]
        tensor = torch.tensor(seq_ids).unsqueeze(0).to(device)
        input_mask = torch.zeros(len(seq_ids), dtype=torch.bool).unsqueeze(0).to(device)
        target_mask = torch.ones(len(seq_ids), dtype=torch.bool).unsqueeze(0).to(device)
        batched_sample["caption"] = {
            "tensor": tensor, "input_mask": input_mask, "target_mask": target_mask,
            "decoder_attention_mask": input_mask,
        }

    elif modality_key == "transcription":
        transcription_text = _build_transcription_sequence(example)
        seq_ids = text_tokenizer.encode(transcription_text).ids
        tensor = torch.tensor(seq_ids).unsqueeze(0).to(device)
        input_mask = torch.zeros(len(seq_ids), dtype=torch.bool).unsqueeze(0).to(device)
        target_mask = torch.ones(len(seq_ids), dtype=torch.bool).unsqueeze(0).to(device)
        batched_sample["transcription"] = {
            "tensor": tensor, "input_mask": input_mask, "target_mask": target_mask,
            "decoder_attention_mask": input_mask,
        }

    elif modality_key == "det":
        sequence = _det_sequence(example)
        seq_ids = text_tokenizer.encode(sequence).ids
        tensor = torch.tensor(seq_ids).unsqueeze(0).to(device)
        input_mask = torch.zeros(len(seq_ids), dtype=torch.bool).unsqueeze(0).to(device)
        target_mask = torch.ones(len(seq_ids), dtype=torch.bool).unsqueeze(0).to(device)
        batched_sample["det"] = {
            "tensor": tensor,
            "input_mask": input_mask,
            "tensor_frame_ids": create_frame_ids(tensor),
            "target_mask": target_mask,
            "decoder_attention_mask": torch.zeros(target_mask.shape, dtype=torch.bool, device=device),
        }

    elif modality_key in ("rgb", "depth", "normal", "opticalflow", "dinov2"):
        domain = CONFIGS[modality_key][0]
        batched_sample[domain] = image_mask_first_frame_conditional(example[modality_key], 1280, 1280, 0, device=device)

    elif modality_key == "siglip":
        domain = CONFIGS[modality_key][0]
        batched_sample[domain] = image_mask_first_frame_conditional(example["siglip"], 980, 980, 0, device=device)

    elif modality_key == "vjepa":
        domain = CONFIGS[modality_key][0]
        vjepa_tokens = CONFIGS["vjepa"][4]
        batched_sample[domain] = image_mask_first_frame_conditional(
            example["vjepa"], vjepa_tokens, vjepa_tokens, 0, device=device
        )

    else:
        raise ValueError(f"Unsupported input modality: {modality_key}")


def _build_schedule(chain, cond_domains_user, overrides=None):
    """cond_domains_user: modality keys given as full conditioning input --
    a single-element list for Sections 1/2 (["rgb"] or ["caption"]), two
    elements for Section 3 (["caption", "det"]).

    overrides: optional {modality_key: {"temp": float, "cfg": float,
    "decoding_steps": int}}, layered on top of the CONFIGS defaults.
    """
    overrides = overrides or {}
    cond_domains = [CONFIGS[k][0] for k in cond_domains_user]
    chain = list(dict.fromkeys(cond_domains_user + chain))
    target_domains = [CONFIGS[k][0] for k in chain]
    autoregression_schemes = [CONFIGS[k][1] for k in chain]
    decoding_steps = [
        overrides.get(k, {}).get("decoding_steps", CONFIGS[k][2]) if CONFIGS[k][2] is not None else None
        for k in chain
    ]
    token_decoding_schedules = [CONFIGS[k][3] for k in chain]
    tokens_per_target = [CONFIGS[k][4] for k in chain]
    temps = [float(overrides.get(k, {}).get("temp", CONFIGS[k][5])) for k in chain]
    cfg_scales = [float(overrides.get(k, {}).get("cfg", CONFIGS[k][6])) for k in chain]
    temp_schedules = ["constant"] * len(target_domains)
    cfg_schedules = ["constant"] * len(target_domains)

    (target_domains, autoregression_schemes, decoding_steps, token_decoding_schedules,
     temps, temp_schedules, cfg_scales, cfg_schedules, tokens_per_target, _) = pop_conditioning_domain(
        cond_domains, target_domains, [None] * len(cond_domains_user), False,
        autoregression_schemes, decoding_steps, token_decoding_schedules,
        temps, temp_schedules, cfg_scales, cfg_schedules, tokens_per_target,
    )

    schedule = build_chained_generation_schedules(
        cond_domains=cond_domains, target_domains=target_domains,
        tokens_per_target=tokens_per_target,
        autoregression_schemes=autoregression_schemes,
        decoding_steps=decoding_steps, token_decoding_schedules=token_decoding_schedules,
        temps=temps, temp_schedules=temp_schedules,
        cfg_scales=cfg_scales, cfg_schedules=cfg_schedules,
        cfg_grow_conditioning=True,
    )
    return schedule, target_domains, tokens_per_target


# --- Decoding outputs ----------------------------------------------------------

def _fresh_pca_converters():
    """Fresh per generate() call -- PCA converters fit themselves on first
    use, so they must not be reused across calls.
    """
    return {
        "tok_video_vjepa@256": FeatureToPCAConverter(),
        "tok_video_dinov2@224": FeatureToPCAConverter(),
        "tok_video_siglipv2@224": FeatureToPCAConverter(),
    }


def _decode_visual_domain(domain, tokens, modality_config, pca_converters, device):
    config = modality_config[domain]
    tokens = torch.as_tensor(tokens)
    tokens_batched = tokens.unsqueeze(0) if tokens.dim() == 1 else tokens

    if config.get("requires_pca"):
        predicted_tokens = load_and_decode_tokens(
            tokens_batched.squeeze(0), config["tokenizer"], device, config["frames"],
            modality="vjepa" if domain == "tok_video_vjepa@256" else "other",
        )
        predicted_pca = pca_converters[domain].convert_to_rgb(predicted_tokens)
        predicted_uint8 = (predicted_pca[0].cpu().numpy() * 255).astype(np.uint8)
        return resize_and_duplicate(predicted_uint8)

    reshaped_tensor = rearrange(tokens_batched, "1 (t h w) -> 1 t h w", t=config["frames"], h=16, w=16)
    with torch.no_grad(), torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu"):
        latents = config["tokenizer"].regularization.indices_to_codes(reshaped_tensor.to(device))
        disc_rec = config["tokenizer"].decoder(latents)
    reshaped_rec = rearrange(disc_rec.squeeze(0), "c t h w -> t c h w")
    video = torch.tensor(tensor_to_uint8(reshaped_rec)).permute(0, 2, 3, 1)
    if "post_process" in config:
        video = config["post_process"](video)
    return np.array(video)


# --- Human pose rendering (optional -- see the TOKENHMR_AVAILABLE import guard) ---
# LIGHT_BLUE / _render_human_pose_frame are ported as-is from
# dataset_visualization/visualize_multimodal_pretraining_data_13_modalities.py's
# visualize_human_poses_custom, which already has the "TokenHMR not available
# -> return the frame unmodified" fallback built in.
LIGHT_BLUE = (0.65098039, 0.74117647, 0.85882353)

_TOKHMR_CACHE = None

# TokenHMR's own release download unpacks a data/checkpoints/ folder
# (tokenhmr_model_latest.ckpt, model_config.yaml, tokenizer.pth) straight
# into wherever you cloned TokenHMR -- so that's where we look for it too,
# no copying into this repo needed. Falls back to this repo's own
# data/checkpoints/ (gitignored) only if TokenHMR itself wasn't found at all.
TOKHMR_BASE_DIR = TOKENHMR_ROOT if TOKENHMR_ROOT is not None else REPO_ROOT
TOKHMR_CHECKPOINT_PATH = TOKHMR_BASE_DIR / "data/checkpoints/tokenhmr_model_latest.ckpt"
TOKHMR_CONFIG_PATH = TOKHMR_BASE_DIR / "data/checkpoints/model_config.yaml"
# TokenHMR's own model_config.yaml hardcodes this as a path *relative to the
# process's cwd* (TOKENIZER_CHECKPOINT_PATH: data/checkpoints/tokenizer.pth),
# not relative to checkpoint_path/model_cfg above -- so it has to actually
# sit here, and _load_tokhmr has to actually run with TOKHMR_BASE_DIR as cwd
# for that relative path to resolve. See _load_tokhmr's use of _cwd(...).
TOKHMR_TOKENIZER_PATH = TOKHMR_BASE_DIR / "data/checkpoints/tokenizer.pth"


def human_pose_rendering_status():
    """Cheaply checks whether TokenHMR mesh rendering for human_poses will
    work this session -- just an import check plus a checkpoint file check,
    no model loading (that stays lazy, see _load_tokhmr). Returns
    (available, message): message explains what's missing and how to fix
    it whenever available is False.
    """
    if not TOKENHMR_AVAILABLE:
        return False, (
            "Human pose mesh rendering: NOT available this session -- TokenHMR isn't "
            "importable, so human_poses will decode to pose parameters but won't "
            "render as a mesh-overlay video (a short text summary will show "
            "instead). To enable it: git clone "
            "https://github.com/saidwivedi/TokenHMR.git (it's licensed for "
            "non-commercial research use only, so it isn't vendored in this repo), "
            f"then either set the TOKENHMR_PATH env var to point at the clone, or "
            f"place it at {REPO_ROOT.parent / 'TokenHMR'} or {REPO_ROOT / 'TokenHMR'} "
            "-- any of these are picked up automatically, no PYTHONPATH edits needed."
        )

    missing = [
        str(p) for p in (TOKHMR_CHECKPOINT_PATH, TOKHMR_CONFIG_PATH, TOKHMR_TOKENIZER_PATH) if not p.exists()
    ]
    if missing:
        return False, (
            "Human pose mesh rendering: NOT available this session -- TokenHMR is "
            "importable, but these files weren't found: "
            + ", ".join(missing) + " (tokenhmr_model_latest.ckpt, model_config.yaml, "
            "and tokenizer.pth ship together in TokenHMR's own release download -- "
            f"unpack it into {TOKHMR_BASE_DIR}/data/checkpoints/, TokenHMR's own "
            "download layout, and nothing needs copying into this repo). human_poses "
            "will decode to pose parameters but won't render as a mesh-overlay video "
            "(a short text summary will show instead) until they're in place."
        )

    return True, "Human pose mesh rendering: available (TokenHMR found)."


_TOKHMR_LOAD_ERROR = None  # set if a load was actually attempted and failed -- see _load_tokhmr


@contextlib.contextmanager
def _cwd(path):
    """Temporarily changes the process's working directory. TokenHMR's own
    config resolves at least one path (its pose tokenizer checkpoint)
    relative to cwd rather than to the paths passed into load_tokenhmr(), so
    cwd has to actually be TOKHMR_BASE_DIR for that to find data/checkpoints/.
    """
    previous = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


@contextlib.contextmanager
def _legacy_torch_load():
    """TokenHMR's checkpoint loading calls torch.load() without
    weights_only=False, so PyTorch >=2.6 (which switched weights_only's
    default to True) refuses to unpickle the yacs.config.CfgNode its
    checkpoint stores alongside the weights. Temporarily default
    weights_only to False for calls made in this block -- safe here since
    the checkpoint comes from TokenHMR's own official release download, not
    an untrusted source.
    """
    original_load = torch.load

    def patched_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_load(*args, **kwargs)

    torch.load = patched_load
    try:
        yield
    finally:
        torch.load = original_load


def _load_tokhmr(device):
    """Lazily loads TokenHMR's SMPL-mesh renderer once and caches it.

    Returns (model_tokhmr, model_cfg, renderer), all None if TokenHMR isn't
    importable, its checkpoint files aren't present locally, or loading them
    raised an error (see _TOKHMR_LOAD_ERROR for which, and why -- it's a
    separate, non-commercial-research-licensed package, see the import guard
    at the top of this file for how it's found).
    """
    global _TOKHMR_CACHE, _TOKHMR_LOAD_ERROR
    if _TOKHMR_CACHE is not None:
        return _TOKHMR_CACHE

    model_tokhmr, model_cfg, renderer = None, None, None
    if TOKENHMR_AVAILABLE:
        try:
            with _cwd(TOKHMR_BASE_DIR), _legacy_torch_load():
                model_tokhmr, model_cfg = load_tokenhmr(
                    checkpoint_path=str(TOKHMR_CHECKPOINT_PATH),
                    model_cfg=str(TOKHMR_CONFIG_PATH),
                    is_train_state=False, is_demo=True,
                )
            model_tokhmr = model_tokhmr.to(device).eval()
            renderer = Renderer(model_cfg, faces=model_tokhmr.smpl.faces)
        except Exception as e:
            _TOKHMR_LOAD_ERROR = f"{type(e).__name__}: {e}"
            # print(), not warnings.warn() -- warnings are easy to lose in
            # Jupyter (filtered, shown once globally, or not shown inline at
            # all depending on the frontend), and this is the one place that
            # can explain why human_pose_rendering_status() said "available"
            # at load time but the mesh video isn't showing up later.
            print(
                "TokenHMR is importable and its checkpoint files were found, but "
                f"loading it failed -- human pose mesh rendering will be skipped "
                f"this session. Error: {_TOKHMR_LOAD_ERROR}"
            )
            model_tokhmr, model_cfg, renderer = None, None, None

    _TOKHMR_CACHE = (model_tokhmr, model_cfg, renderer)
    return _TOKHMR_CACHE


def _render_human_pose_frame(converted_dict, background_frame, model_cfg, model_tokhmr, renderer):
    if "pred_cam" not in converted_dict:
        return background_frame
    try:
        pred_cam = converted_dict["pred_cam"]
        box_center = converted_dict["box_center"].float()
        box_size = converted_dict["box_size"].float()
        img_size = converted_dict["img_size"].float()
        scaled_focal_length = model_cfg.EXTRA.FOCAL_LENGTH / model_cfg.MODEL.IMAGE_SIZE * img_size.max()
        if len(box_size.shape) == 2:
            box_size = box_size.reshape(-1)
        pred_cam_t_full = cam_crop_to_full(
            pred_cam, box_center, box_size, img_size, scaled_focal_length
        ).detach().cpu().numpy()
        pred_smpl_params = converted_dict["pred_smpl_params"]
        smpl_output = model_tokhmr.smpl(**pred_smpl_params, pose2rot=False)
        all_verts = [smpl_output.vertices[n].detach().cpu().numpy() for n in range(smpl_output.vertices.size(0))]
        all_cam_t = [pred_cam_t_full[n] for n in range(smpl_output.vertices.size(0))]
        if not all_verts:
            return background_frame
        misc_args = dict(mesh_base_color=LIGHT_BLUE, scene_bg_color=(1, 1, 1), focal_length=scaled_focal_length)
        cam_view = renderer.render_rgba_multiple(all_verts, cam_t=all_cam_t, render_res=img_size[-1], **misc_args)
        input_img = np.array(background_frame).astype(np.float32) / 255.0
        input_img = np.concatenate([input_img, np.ones_like(input_img[:, :, :1])], axis=2)
        overlay = input_img[:, :, :3] * 0.4 * (1 - cam_view[:, :, 3:]) + cam_view[:, :, :3] * cam_view[:, :, 3:]
        return (255 * overlay).astype(np.uint8)
    except Exception as e:
        print("Error rendering a human pose frame, showing the plain frame instead:", e)
        return background_frame


def _summarize_human_poses(dec_human_poses, background_video, device):
    """dec_human_poses: {frame_idx: pose_param_dict_or_{}}, already decoded
    from generated tokens via the human-pose VQVAE tokenizer (this part
    always runs, no TokenHMR needed -- the tokens are predicted and decoded
    either way). Renders an SMPL mesh-overlay video if TokenHMR is available;
    otherwise returns a short text summary instead of a video.
    """
    model_tokhmr, model_cfg, renderer = _load_tokhmr(device)
    n_frames = len(dec_human_poses)
    n_with_poses = sum(1 for pose in dec_human_poses.values() if pose)

    if model_tokhmr is None:
        reason = (
            f"loading TokenHMR failed ({_TOKHMR_LOAD_ERROR}) -- see the error printed "
            "when this ran" if _TOKHMR_LOAD_ERROR else
            "TokenHMR isn't installed/configured -- see pipeline.human_pose_rendering_status()"
        )
        return (
            f"{n_with_poses}/{n_frames} frames decoded with pose parameters (SMPL "
            f"pose/shape + camera) -- mesh rendering skipped, {reason}."
        )

    size = background_video.shape[1] if background_video is not None else 128
    frames = []
    for idx in range(n_frames):
        background_frame = background_video[idx] if background_video is not None else np.full(
            (size, size, 3), 200, dtype=np.uint8
        )
        pose = dec_human_poses.get(idx, {})
        if not pose:
            frames.append(background_frame)
            continue
        converted = convert_dict_to_tensors(pose, device=device)
        frames.append(_render_human_pose_frame(converted, background_frame, model_cfg, model_tokhmr, renderer))
    return np.stack(frames, axis=0)


def _decode_all_outputs(out_dict, target_domains, tokenizers, device):
    """Decodes every generated target domain into a results dict: numpy
    uint8 videos for visual modalities, strings for caption/transcription,
    a bbox-rendered video for det, a mesh-overlay video (or text summary --
    see _summarize_human_poses) for human_poses.

    Builds `results` in a single pass over target_domains, so its key order
    always matches the chain's generation order -- callers (video_grid) rely
    on that to display chained generations in the order they were produced.
    """
    modality_config = tokenizers.modality_config
    pca_converters = _fresh_pca_converters()
    human_pose_tokenizer = modality_config.get("human_poses", {}).get("tokenizer")
    dec_dict = decode_dict_text_modalities(out_dict, tokenizers.text_tokenizer, human_pose_tokenizer)

    results = {}
    for domain in target_domains:
        if domain not in out_dict:
            continue
        name = _DOMAIN_TO_NAME.get(domain, domain)

        if domain == "caption" and "caption" in dec_dict:
            caption = dec_dict["caption"]
            results["caption"] = caption[0] if isinstance(caption, list) else caption
        elif domain == "transcription" and "transcription" in dec_dict:
            transcription = dec_dict["transcription"]
            results["transcription"] = transcription[0] if isinstance(transcription, list) else transcription
        elif domain == "det" and "det" in dec_dict:
            # visualize_temporal_bboxes(None, ...) makes its blank background
            # frames int32, not uint8 -- cast here rather than in fourm/.
            results["det"] = np.concatenate(visualize_temporal_bboxes(None, dec_dict["det"][0]), axis=0).astype(np.uint8)
        elif domain == "human_poses" and "human_poses" in dec_dict:
            rgb_domain = CONFIGS["rgb"][0]
            background_video = None
            if rgb_domain in out_dict and rgb_domain in modality_config:
                background_video = _decode_visual_domain(
                    rgb_domain, out_dict[rgb_domain]["tensor"], modality_config, pca_converters, device
                )
            results["human_poses"] = _summarize_human_poses(dec_dict["human_poses"], background_video, device)
        elif domain in modality_config:
            results[name] = _decode_visual_domain(domain, out_dict[domain]["tensor"], modality_config, pca_converters, device)

    return results


_DOMAIN_TO_NAME = {v[0]: k for k, v in CONFIGS.items()}


# --- Public generation API ------------------------------------------------------

def build_batched_sample(example, input_modalities, chain, tokenizers, overrides=None):
    """Builds the batched_sample dict + generation schedule for
    {input_modalities} -> {chain} chained generation, without running any
    generation yet.

    batched_sample is keyed by domain id (e.g. "tok_video_rgb@128",
    "caption", "det", ...); each entry is the literal dict the model
    consumes for that domain: 'tensor' (token ids -- target positions are
    still placeholders at this point), 'input_mask' (True at positions NOT
    given as input, i.e. still to be predicted), 'target_mask' (True at
    positions that are a generation target), 'decoder_attention_mask'.

    input_modalities: list of modality keys given as full conditioning (e.g.
    ["rgb"], ["caption"], or ["caption", "det"] to condition on both at once).
    chain: which modalities to generate, in order.
    tokenizers: a Tokenizers object from load_tokenizers().
    overrides: optional per-modality {"temp": float, "cfg": float,
    "decoding_steps": int} dict, layered on top of the CONFIGS defaults.

    Returns (batched_sample, schedule, target_domains) -- pass schedule and
    target_domains straight through to run_generation() and decode_results().
    """
    schedule, target_domains, tokens_per_target = _build_schedule(chain, input_modalities, overrides=overrides)

    batched_sample = {}
    for target_mod, ntoks in zip(target_domains, tokens_per_target):
        batched_sample = init_empty_target_modality(
            batched_sample, tokenizers.modality_info, target_mod, 1, ntoks, tokenizers.device, False
        )
    for modality_key in input_modalities:
        _set_full_conditioning(batched_sample, modality_key, example, tokenizers.text_tokenizer, tokenizers.device)

    return batched_sample, schedule, target_domains


def run_generation(batched_sample, schedule, target_domains, model, tokenizers, seed=0, top_p=0.8, top_k=0.0):
    """Runs the actual sampling loop: fills in every target domain's
    placeholder tokens in batched_sample according to schedule. Returns
    out_dict -- the same structure as batched_sample, with target positions
    now holding generated token ids -- pass straight to decode_results().

    model: a Model object from load_model(). tokenizers: a Tokenizers object
    from load_tokenizers() -- only its text_tokenizer is used here (for
    autoregressive text-modality decoding).

    human_poses' 4675-token budget is long enough that it needs decomposed
    (context-offloaded) inference plus windowed prediction to generate
    correctly. Every other chain keeps the previous settings.
    """
    use_decomposed_inference = "human_poses" in target_domains
    with torch.no_grad():
        out_dict = model.sampler.generate(
            batched_sample, schedule, text_tokenizer=tokenizers.text_tokenizer,
            verbose=True, seed=seed, top_p=top_p, top_k=top_k,
            prediction_window_size=3 if use_decomposed_inference else 13,
            perform_windowed_prediction=use_decomposed_inference,
            use_decomposed_inference=use_decomposed_inference,
            decomposed_inference_modalities=["human_poses"] if use_decomposed_inference else [],
        )
    return out_dict


def decode_results(out_dict, target_domains, tokenizers):
    """Decodes a run_generation() output into the notebook-friendly results
    dict: numpy uint8 videos for visual modalities, strings for
    caption/transcription, a bbox-rendered video for det, a mesh-overlay
    video (or text summary -- see _summarize_human_poses) for human_poses.

    tokenizers: a Tokenizers object from load_tokenizers().
    """
    return _decode_all_outputs(out_dict, target_domains, tokenizers, tokenizers.device)


def generate(example, input_modalities, chain, tokenizers, model, overrides=None, seed=0, top_p=0.8, top_k=0.0):
    """Runs {input_modalities} -> {chain} chained generation for one curated
    example (as returned by load_example). Convenience wrapper around
    build_batched_sample() + run_generation() + decode_results() -- see
    those for the individual steps.

    tokenizers: a Tokenizers object from load_tokenizers(). model: a Model
    object from load_model().
    input_modalities: list of modality keys given as full conditioning (e.g.
    ["rgb"], ["caption"], or ["caption", "det"] to condition on both at once).
    chain: which modalities to generate, in order.
    overrides: optional per-modality {"temp": float, "cfg": float,
    "decoding_steps": int} dict, layered on top of the CONFIGS defaults.

    Returns a dict: {modality_name: numpy uint8 video [T,H,W,3]} for visual
    modalities, plus {"caption": str, "transcription": str} for text
    modalities when they're in the chain.
    """
    batched_sample, schedule, target_domains = build_batched_sample(
        example, input_modalities, chain, tokenizers, overrides=overrides
    )
    out_dict = run_generation(batched_sample, schedule, target_domains, model, tokenizers, seed=seed, top_p=top_p, top_k=top_k)
    return decode_results(out_dict, target_domains, tokenizers)


def decode_example_modality(example, modality_key, tokenizers):
    """Decodes one modality straight from a loaded example's ground truth
    (not a generation output) -- for previewing what was given as input.

    tokenizers: a Tokenizers object from load_tokenizers().

    Returns a numpy uint8 video [T, H, W, 3] for visual modalities, or a
    string for caption/transcription/det.
    """
    if modality_key == "caption":
        return example["caption"]
    if modality_key == "transcription":
        return _build_transcription_sequence(example)
    if modality_key == "det":
        sequence = _det_sequence(example)
        # visualize_temporal_bboxes(None, ...) makes its blank background
        # frames int32, not uint8 -- cast here rather than in fourm/.
        return np.concatenate(visualize_temporal_bboxes(None, sequence), axis=0).astype(np.uint8)

    domain = CONFIGS[modality_key][0]
    return _decode_visual_domain(
        domain, example[modality_key], tokenizers.modality_config, _fresh_pca_converters(), tokenizers.device
    )


def decord_frames_to_numpy(batch):
    """decord.VideoReader.get_batch()'s return type follows decord's global
    bridge setting, which some of this repo's own vidtok modules
    (third_party/vidtok/data/video_read.py) set to 'torch' as an import
    side effect -- so .asnumpy() isn't guaranteed to exist on what it
    returns by the time this runs. Handles both rather than assuming which
    bridge is active.
    """
    return batch.asnumpy() if hasattr(batch, "asnumpy") else batch.cpu().numpy()


def tokenize_raw_video(video_path, tokenizers):
    """Loads a raw video file (any format decord can read) and encodes it
    with the RGB VidTok tokenizer -- the same preprocessing the curated
    examples went through (center-crop to square, resize to 128x128, 17
    frames over the first 4 seconds), so the result is a drop-in
    {"rgb": tokens} example for generate(input_modalities=["rgb"]).

    The crop/resize steps are matched to
    tokenization_scripts/save_vq_tokens_video_rgb_modality.py -- the script
    that actually produced the curated examples' tok_video_rgb@128 tokens --
    rather than to a generic torchvision recipe: center-crop uses the same
    floor-division offset as fourm/data/image_augmenter.py's
    CenterCropImageAugmenter (which is what crop_settings/*.npy actually
    store; torchvision's own TF.center_crop rounds instead, which agrees
    with this whenever height-width is even -- true for virtually every
    real video -- but can differ by 1px when it's odd), and frames are
    converted to a [0, 1] float tensor *before* resizing, not after.

    tokenizers: a Tokenizers object from load_tokenizers().

    Returns (tokens, preview_video): tokens is a flat int array [1280]
    (CONFIGS["rgb"]'s token budget); preview_video is the resized/cropped
    frames actually given to the model, as a [T, H, W, 3] uint8 array, for
    showing what was used as input alongside the generated outputs.
    """
    device = tokenizers.device
    model_tokenizer_rgb = tokenizers.modality_config["tok_video_rgb@128"]["tokenizer"]

    vr = VideoReader(str(video_path), ctx=cpu())
    starting_time, ending_time = 0, 4
    fps = vr.get_avg_fps()
    frame_indices = np.linspace(starting_time * fps, ending_time * fps, 17, dtype=np.int32)
    frame_indices[-1] = frame_indices[-1] - 1
    frame_indices = np.clip(frame_indices, 0, len(vr) - 1)

    raw_frames = torch.tensor(decord_frames_to_numpy(vr.get_batch(frame_indices))).permute(0, 3, 1, 2)  # T C H W

    h, w = raw_frames.shape[-2:]
    if h > w:
        crop_h = crop_w = w
        top, left = (h - w) // 2, 0
    else:
        crop_h = crop_w = h
        top, left = 0, (w - h) // 2
    cropped_frames = TF.crop(raw_frames, top, left, crop_h, crop_w).float() / 255.0
    resized_frames = T.Resize((128, 128), antialias=True)(cropped_frames)
    preview_video = (resized_frames.clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)  # T H W C

    normalize = T.Normalize(mean=[0.5] * 3, std=[0.5] * 3)
    x_input = normalize(resized_frames).unsqueeze(0).permute(0, 2, 1, 3, 4).to(device)

    with torch.no_grad(), torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu"):
        _, reg_log = model_tokenizer_rgb.encode(x_input, return_reg_log=True)
    tokens = reg_log["indices"].reshape(-1).cpu().numpy()

    return tokens, preview_video


def _build_det_partial_conditioning(example, n_frames, text_tokenizer, device):
    """Given only the first n_frames frames' worth of ground-truth
    detections, builds det's batched_sample entry so the model completes the
    rest (up to DETECTION_SIZE tokens).
    """
    sequence = _build_det_sentinel_sequence(example)
    seq_ids = text_tokenizer.encode(sequence).ids
    index_gt_sequence = seq_ids.index(DET_SENTINEL_VOCAB_MAPPING[n_frames])
    partial_gt_token_tensor = torch.tensor(seq_ids[0:index_gt_sequence]).to(device).unsqueeze(0)

    max_length = (DETECTION_SIZE + 1) * 2
    tensor = torch.zeros(max_length, dtype=torch.int)
    target_mask = torch.ones(max_length, dtype=torch.bool)
    input_mask = torch.ones(max_length, dtype=torch.bool)
    decoder_attention_mask = torch.ones(max_length, dtype=torch.int)

    input_seq_ids = transform_tensor_with_markers(partial_gt_token_tensor).squeeze(0)
    tensor[:len(input_seq_ids)] = input_seq_ids.to(dtype=torch.int)
    input_mask[:len(input_seq_ids)] = 0
    tensor[len(input_seq_ids)] = DET_S1_VOCAB_ID
    target_mask[len(input_seq_ids):len(input_seq_ids) + DETECTION_SIZE] = 0
    # Last target position must be the "stop" sentinel so the model knows
    # where to end generation.
    tensor[len(input_seq_ids) + DETECTION_SIZE - 1] = 22 - n_frames
    decoder_attention_mask[len(input_seq_ids):len(input_seq_ids) + DETECTION_SIZE] = 0

    return {
        "tensor": tensor.unsqueeze(0).to(device),
        "input_mask": input_mask.unsqueeze(0).to(device),
        "target_mask": target_mask.unsqueeze(0).to(device),
        "decoder_attention_mask": decoder_attention_mask.unsqueeze(0).to(device),
    }


def _build_future_schedule(chain, seed_modality, seed_tokens, extra_cond_modality=None, overrides=None):
    """chain: the fixed FUTURE_CHAIN (or a subset/reordering of it), which
    must already include seed_modality (and extra_cond_modality, if any) --
    this function does not reorder it, since seed_modality's position in the
    chain determines how much the other modalities get to condition on it.

    overrides: see generate()'s docstring.
    """
    overrides = overrides or {}
    assert seed_modality in chain, "seed_modality must be present in chain"
    if extra_cond_modality:
        assert extra_cond_modality in chain, "extra_cond_modality must be present in chain"

    cond_domains_user = [seed_modality] + ([extra_cond_modality] if extra_cond_modality else [])
    cond_domains = [CONFIGS[k][0] for k in cond_domains_user]

    target_domains = [CONFIGS[k][0] for k in chain]
    autoregression_schemes = [CONFIGS[k][1] for k in chain]
    decoding_steps = [
        overrides.get(k, {}).get("decoding_steps", CONFIGS[k][2]) if CONFIGS[k][2] is not None else None
        for k in chain
    ]
    token_decoding_schedules = [CONFIGS[k][3] for k in chain]
    tokens_per_target = [CONFIGS[k][4] for k in chain]
    temps = [float(overrides.get(k, {}).get("temp", CONFIGS[k][5])) for k in chain]
    cfg_scales = [float(overrides.get(k, {}).get("cfg", CONFIGS[k][6])) for k in chain]
    temp_schedules = ["constant"] * len(target_domains)
    cfg_schedules = ["constant"] * len(target_domains)

    # seed_modality is partial (partial_tokens != None, complete=True) -> stays
    # in target_domains, to be completed. extra_cond_modality (if any) is
    # fully given (partial_tokens=None) -> popped, nothing to complete.
    partial_conditioning_tokens = [seed_tokens] + ([None] if extra_cond_modality else [])
    (target_domains, autoregression_schemes, decoding_steps, token_decoding_schedules,
     temps, temp_schedules, cfg_scales, cfg_schedules, tokens_per_target, _) = pop_conditioning_domain(
        cond_domains, target_domains, partial_conditioning_tokens, True,
        autoregression_schemes, decoding_steps, token_decoding_schedules,
        temps, temp_schedules, cfg_scales, cfg_schedules, tokens_per_target,
    )
    # seed_modality's target token budget is the completion budget (GT minus
    # the seed), not its full per-modality budget -- except 'det', whose
    # CONFIGS budget (DETECTION_SIZE) is already exactly the completion span
    # regardless of how many frames were given (the variable-length prefix
    # sits before it, not carved out of a shared token pool).
    if seed_modality != "det":
        seed_domain = CONFIGS[seed_modality][0]
        seed_gt_tokens = CONFIGS[seed_modality][4]
        tokens_per_target[target_domains.index(seed_domain)] = seed_gt_tokens - seed_tokens

    schedule = build_chained_generation_schedules(
        cond_domains=cond_domains, target_domains=target_domains,
        tokens_per_target=tokens_per_target,
        autoregression_schemes=autoregression_schemes,
        decoding_steps=decoding_steps, token_decoding_schedules=token_decoding_schedules,
        temps=temps, temp_schedules=temp_schedules,
        cfg_scales=cfg_scales, cfg_schedules=cfg_schedules,
        cfg_grow_conditioning=True,
    )
    return schedule, target_domains, tokens_per_target


def build_future_batched_sample(example, seed_modality, seed_tokens, tokenizers, chain=None, extra_cond_modality=None, overrides=None):
    """Builds the batched_sample dict + generation schedule for forecasting:
    only the first seed_tokens tokens (256 = first frame, 512 = first 5
    frames; for 'det' this maps to a frame count via SEED_TOKENS_TO_FRAMES
    instead) of seed_modality's ground truth are given -- so unlike
    build_batched_sample()'s full-conditioning inputs, seed_modality stays
    in the schedule as a target to be *completed* (temporal extrapolation),
    alongside every other modality in chain. Optionally also fully
    conditions on one extra modality (e.g. a caption) to steer the
    predicted trajectory.

    seed_modality must be one of FUTURE_SEED_MODALITIES. chain defaults to
    FUTURE_CHAIN, and must include seed_modality and extra_cond_modality if
    given (see _build_future_schedule). tokenizers: a Tokenizers object from
    load_tokenizers().

    Returns (batched_sample, schedule, target_domains) -- pass to
    run_generation() and decode_results(), same as build_batched_sample().
    """
    assert seed_modality in FUTURE_SEED_MODALITIES, f"{seed_modality} is not a supported forecasting seed modality"
    chain = chain or FUTURE_CHAIN
    device = tokenizers.device

    schedule, target_domains, tokens_per_target = _build_future_schedule(
        chain, seed_modality, seed_tokens, extra_cond_modality, overrides=overrides
    )

    batched_sample = {}
    for target_mod, ntoks in zip(target_domains, tokens_per_target):
        batched_sample = init_empty_target_modality(
            batched_sample, tokenizers.modality_info, target_mod, 1, ntoks, device, False
        )

    if seed_modality == "det":
        n_frames = SEED_TOKENS_TO_FRAMES[seed_tokens]
        batched_sample["det"] = _build_det_partial_conditioning(example, n_frames, tokenizers.text_tokenizer, device)
    else:
        seed_domain = CONFIGS[seed_modality][0]
        seed_gt_tokens = CONFIGS[seed_modality][4]
        batched_sample[seed_domain] = image_mask_first_frame_conditional(
            example[seed_modality], seed_gt_tokens, seed_tokens, seed_gt_tokens - seed_tokens, device=device
        )
    if extra_cond_modality:
        _set_full_conditioning(batched_sample, extra_cond_modality, example, tokenizers.text_tokenizer, device)

    return batched_sample, schedule, target_domains


def generate_future_prediction(
    example, seed_modality, seed_tokens, tokenizers, model, chain=None, extra_cond_modality=None,
    overrides=None, seed=0, top_p=0.8, top_k=0.0,
):
    """Given only the first seed_tokens tokens of seed_modality's ground
    truth, predicts the rest of that same modality (temporal extrapolation)
    plus every other modality in chain, optionally also fully conditioned
    on one extra modality (e.g. a caption) to steer the predicted
    trajectory. Convenience wrapper around build_future_batched_sample() +
    run_generation() + decode_results() -- see those for the individual
    steps.

    tokenizers: a Tokenizers object from load_tokenizers(). model: a Model
    object from load_model().

    Returns a dict: {modality_name: numpy uint8 video / str} for every
    modality in chain -- seed_modality's own entry already contains the
    given seed frames plus the predicted future frames combined.
    """
    batched_sample, schedule, target_domains = build_future_batched_sample(
        example, seed_modality, seed_tokens, tokenizers, chain=chain, extra_cond_modality=extra_cond_modality, overrides=overrides
    )
    out_dict = run_generation(batched_sample, schedule, target_domains, model, tokenizers, seed=seed, top_p=top_p, top_k=top_k)
    return decode_results(out_dict, target_domains, tokenizers)
