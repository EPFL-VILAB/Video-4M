"""Visualizes K600-MM pretraining clips across every modality: for each sampled clip, decodes
the precomputed VQ tokens back to pixel space ("detokenized") and, when the raw pseudo-labels are
also present under --data_root, additionally crops/renders the original ("raw") data for
comparison. See README.md's "Visualizing K600-MM" section for usage.

Tokenizer checkpoints are downloaded automatically from the EPFL-VILAB/Video-4M-tokenizers Hugging
Face Hub repo the first time they're needed -- pass a --*_ckpt_path explicitly only to override
with your own weights.
"""
import argparse
import contextlib
import json
import os
import random
import resource
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from decord import VideoReader, cpu
from einops import rearrange
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "third_party") not in sys.path:
    sys.path.append(str(REPO_ROOT / "third_party"))

from dataset_visualization.helper_functions import (
    FeatureToPCAConverter,
    convert_dict_to_tensors,
    convert_raw_optical_flow,
    create_text_frame,
    crop_and_resize_detections,
    draw_boxes_on_blank,
    filter_dict_by_crop,
    get_class_name_by_index,
    load_and_decode_tokens,
    merge_tokens_with_frames,
    only_extract_indices,
    order_bboxes_by_dist_to_orig,
    resize_and_duplicate,
    save_video_pairs_as_image,
    save_video_with_imageio,
    scale_bbox_dict_with_crop,
    tensor_to_uint8,
    to_cuda_recursive,
)
from fourm.data.modality_transforms import VideoDetectionTransform, VideoHumanPoseTransform
from fourm.utils.plotting_utils import visualize_temporal_bboxes, decode_human_poses
from fourm.vq.vqvae import VQVAE
from vidtok.scripts.inference_evaluate import load_model_from_config
from vidtok_v2.scripts.inference_evaluate_m import load_model_from_config_m

try:
    from tokenhmr.lib.models import load_tokenhmr
    from tokenhmr.lib.utils.renderer import Renderer, cam_crop_to_full
    TOKENHMR_AVAILABLE = True
except ImportError:
    warnings.warn(
        "tokenhmr not found on the path - human-mesh pose rendering will be skipped. "
        "See README for how to install it separately (it's licensed for non-commercial "
        "research use only, so it's not vendored in this repo): "
        "git clone https://github.com/saidwivedi/TokenHMR.git and add it to PYTHONPATH."
    )
    TOKENHMR_AVAILABLE = False

LIGHT_BLUE = (0.65098039, 0.74117647, 0.85882353)
TOKENIZERS_REPO = "EPFL-VILAB/Video-4M-tokenizers"
VIDTOK_HUB_SUBFOLDER = {"rgb": "rgb", "depth": "depth", "normals": "surface-normals", "opticalflow": "opticalflow"}
FEATUREMAP_TOKENIZER_ID = {
    "dinov2": "dinov2_l1_176_411_16807",
    "siglip2": "siglip_ens_176_411_16807",
    "vjepa2": "vjepa_l1_176_211_16807",
}
FEATUREMAP_HUB_SUBFOLDER = {"dinov2": "dinov2", "siglip2": "siglip-2", "vjepa2": "v-jepa-2"}
# <task> -> tokenized-output subfolder name, matching how K600-MM is actually laid out on the Hub
# (see README_DATA.md#dataset-structure) -- not tokenization_scripts' own <task>_<folder_suffix>
# convention, which is only for a dataset you tokenize yourself from scratch.
TOKEN_FOLDER = {
    "rgb": "tok_video_rgb@128", "depth": "tok_video_depth@128", "normals": "tok_video_normal@128",
    "opticalflow": "tok_video_opticalflow@128",
    "dinov2": "tok_video_dinov2@224", "siglip2": "tok_video_siglipv2@224", "vjepa2": "tok_video_vjepa@256",
}
SPECIAL_TOKENS_DET_NAMES = [f"[FRAME_{i}]" for i in range(1, 18)]
TARGET_FPS = 4  # K600-MM clips are always sampled at 4 FPS, 17 frames per crop.


def decord_frames_to_numpy(batch):
    """decord.VideoReader.get_batch()'s return type follows decord's global bridge setting,
    which some of this repo's own vidtok modules (third_party/vidtok/data/video_read.py) set to
    'torch' as an import side effect -- so .asnumpy() isn't guaranteed to exist on what it
    returns by the time this runs. Handles both rather than assuming which bridge is active."""
    return batch.asnumpy() if hasattr(batch, "asnumpy") else batch.cpu().numpy()


def _find_tokenhmr_root():
    """TokenHMR's release download unpacks a data/checkpoints/ folder straight into wherever
    it was cloned -- checked in order: the TOKENHMR_PATH env var, a sibling of this repo
    (../TokenHMR), then inside this repo (TokenHMR/, gitignored)."""
    for candidate in (os.environ.get("TOKENHMR_PATH"), REPO_ROOT.parent / "TokenHMR", REPO_ROOT / "TokenHMR"):
        if not candidate:
            continue
        candidate = Path(candidate)
        if (candidate / "tokenhmr").is_dir():
            return candidate
    return None


@contextlib.contextmanager
def _cwd(path):
    """Temporarily changes the process's working directory. TokenHMR's own config resolves at
    least one path (its pose tokenizer checkpoint) relative to cwd rather than to the paths passed
    into load_tokenhmr(), so cwd has to actually be the TokenHMR root for that to be found."""
    previous = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


@contextlib.contextmanager
def _legacy_torch_load():
    """TokenHMR's checkpoint loading calls torch.load() without weights_only=False, so PyTorch
    >=2.6 (which switched weights_only's default to True) refuses to unpickle the yacs.config.CfgNode
    its checkpoint stores alongside the weights. Temporarily default weights_only to False for calls
    made in this block -- safe here since the checkpoint comes from TokenHMR's own official release
    download, not an untrusted source."""
    original_load = torch.load

    def patched_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_load(*args, **kwargs)

    torch.load = patched_load
    try:
        yield
    finally:
        torch.load = original_load


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--data_root", type=str, required=True,
        help="Root of a K600-MM-layout dataset: <split>/tok_video_<task>@<res>/vol_XX/<clip_id>.npy for "
             "tokenized output (see README_DATA.md#dataset-structure), plus optionally the matching raw "
             "pseudo-labels under <split>/<modality>/vol_XX/... (see README_TOKENIZATION.md#directory-structure)."
    )
    parser.add_argument("--split", type=str, default="train", help="train, val, or \"\" if your data isn't split yet.")
    parser.add_argument(
        "--num_samples", type=int, default=20, help="Number of clips to sample and visualize (default: %(default)s)."
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed for sampling which clips to visualize.")
    parser.add_argument(
        "--crop_index", type=int, default=0,
        help="Which of the n_crops crop windows in crop_settings to visualize (default: %(default)s)."
    )
    parser.add_argument("--output_dir", type=str, default="./dataset_visualization_output", help="Where to save visualizations.")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--rlimit", type=int, default=4096, help="Raise the open-file-descriptor limit to this value.")

    parser.add_argument(
        "--vidtok_tokenizer_id", type=str, default="vidtok_fsq_causal_488_32768",
        help="Config name (under tokenization_scripts/configs/) shared by the rgb/depth/normal/opticalflow "
             "tokenizers (default: %(default)s)."
    )
    for task in ("rgb", "depth", "normal", "opticalflow"):
        parser.add_argument(
            f"--{task}_ckpt_path", type=str, default=None,
            help=f"{task.capitalize()} tokenizer checkpoint. If not set, downloaded automatically from "
                 f"{TOKENIZERS_REPO} on the Hub."
        )
    for task in ("dinov2", "siglip2", "vjepa2"):
        parser.add_argument(
            f"--{task}_ckpt_path", type=str, default=None,
            help=f"{task} feature-map tokenizer checkpoint. If not set, downloaded automatically from "
                 f"{TOKENIZERS_REPO} on the Hub."
        )
    parser.add_argument(
        "--human_poses_tokenizer_id", type=str, default="EPFL-VILAB/4M_tokenizers_human-poses_1k_8",
        help="Hugging Face Hub ID for the human-poses tokenizer (default: %(default)s)."
    )
    parser.add_argument(
        "--text_tokenizer_path", type=str,
        default="fourm/utils/tokenizer/trained/text_tokenizer_4m_wordpiece_30k_video_2500_sentinel_tokens.json",
        help="Path to the trained text tokenizer (needed to decode human-pose tokens)."
    )
    parser.add_argument(
        "--label_map_path", type=str, default=str(REPO_ROOT / "assets" / "label_map_600.txt"),
        help="Path to a text file mapping Kinetics-600 class index (line number) to class name. If not set, "
             "the class_condition modality is rendered with its raw integer index instead of a class name."
    )
    return parser


def visualize_human_poses_custom(converted_dict, gt_frame_cv2, model_cfg, model_tokhmr, renderer):
    if model_tokhmr is None or renderer is None:
        # tokenhmr isn't installed (see the import at the top of this file) - skip the
        # mesh overlay and plot the frame as-is.
        return gt_frame_cv2
    if 'pred_cam' not in converted_dict:
        return gt_frame_cv2
    try:
        pred_cam = converted_dict['pred_cam']
        box_center = converted_dict["box_center"].float()
        box_size = converted_dict["box_size"].float()
        img_size = converted_dict["img_size"].float()
        scaled_focal_length = model_cfg.EXTRA.FOCAL_LENGTH / model_cfg.MODEL.IMAGE_SIZE * img_size.max()
        if len(box_size.shape) == 2:
            box_size = box_size.reshape(-1)
        pred_cam_t_full = cam_crop_to_full(pred_cam, box_center, box_size, img_size,
                                           scaled_focal_length).detach().cpu().numpy()
        pred_smpl_params = converted_dict['pred_smpl_params']
        smpl_output = model_tokhmr.smpl(**{k: v for k, v in pred_smpl_params.items()}, pose2rot=False)
        all_verts, all_cam_t = [], []
        for n in range(smpl_output.vertices.size(0)):
            all_verts.append(smpl_output.vertices[n].detach().cpu().numpy())
            all_cam_t.append(pred_cam_t_full[n])
        if len(all_verts) > 0:
            misc_args = dict(mesh_base_color=LIGHT_BLUE, scene_bg_color=(1, 1, 1), focal_length=scaled_focal_length)
            cam_view = renderer.render_rgba_multiple(all_verts, cam_t=all_cam_t, render_res=img_size[n], **misc_args)
            input_img = np.array(gt_frame_cv2).astype(np.float32) / 255.0
            input_img = np.concatenate([input_img, np.ones_like(input_img[:, :, :1])], axis=2)
            input_img_overlay = input_img[:, :, :3] * 0.4 * (1 - cam_view[:, :, 3:]) + cam_view[:, :, :3] * cam_view[:, :, 3:]
        return 255 * input_img_overlay
    except Exception as e:
        print("error in decoding human poses:", e)
        return gt_frame_cv2


def sibling_path(data_root, split, folder, rel_path, ext=None):
    """rel_path is the path of a clip's rgb-token .npy file relative to its tok_video_rgb@128/ root
    (e.g. 'vol_00/clip123.npy') -- returns the same clip's file under a different modality folder,
    optionally swapping the extension."""
    if ext is not None:
        rel_path = os.path.splitext(rel_path)[0] + ext
    return os.path.join(data_root, split, folder, rel_path)


def load_tokenizers(args, device):
    def download(hub_subfolder, explicit_path):
        return explicit_path or hf_hub_download(repo_id=TOKENIZERS_REPO, filename=f"{hub_subfolder}/ckpt.ckpt")

    vidtok_cfg_path = REPO_ROOT / "tokenization_scripts" / "configs" / f"{args.vidtok_tokenizer_id}.yaml"
    vidtok = {}
    for task, ckpt_arg in (("rgb", args.rgb_ckpt_path), ("depth", args.depth_ckpt_path),
                            ("normals", args.normal_ckpt_path), ("opticalflow", args.opticalflow_ckpt_path)):
        ckpt_path = download(VIDTOK_HUB_SUBFOLDER[task], ckpt_arg)
        vidtok[task] = load_model_from_config(str(vidtok_cfg_path), ckpt_path).to(device).eval()

    featuremap = {}
    for task, ckpt_arg in (("dinov2", args.dinov2_ckpt_path), ("siglip2", args.siglip2_ckpt_path),
                            ("vjepa2", args.vjepa2_ckpt_path)):
        cfg_path = REPO_ROOT / "tokenization_scripts" / "configs" / f"{FEATUREMAP_TOKENIZER_ID[task]}.yaml"
        ckpt_path = download(FEATUREMAP_HUB_SUBFOLDER[task], ckpt_arg)
        featuremap[task] = load_model_from_config_m(str(cfg_path), ckpt_path).to(device).eval()

    human_pose_tokenizer = VQVAE.from_pretrained(args.human_poses_tokenizer_id).eval().to(device)
    text_tokenizer = Tokenizer.from_file(args.text_tokenizer_path)

    # Loading TokenHMR is best-effort: if it's not cloned, its checkpoint files aren't in place,
    # or loading them fails for any other reason, we warn and fall back to model_tokhmr=None rather
    # than crash the whole run -- visualize_human_poses_custom() already renders the raw frame
    # unmodified (no mesh overlay) whenever model_tokhmr/renderer is None.
    model_tokhmr, model_cfg_tokhmr, renderer = None, None, None
    if TOKENHMR_AVAILABLE:
        tokenhmr_root = _find_tokenhmr_root()
        if tokenhmr_root is None:
            warnings.warn(
                "tokenhmr is importable, but its data/checkpoints/ folder wasn't found under "
                f"{REPO_ROOT.parent / 'TokenHMR'} or {REPO_ROOT / 'TokenHMR'} (or $TOKENHMR_PATH) -- "
                "human-mesh pose rendering will be skipped this session."
            )
        else:
            ckpt_path = tokenhmr_root / "data/checkpoints/tokenhmr_model_latest.ckpt"
            cfg_path = tokenhmr_root / "data/checkpoints/model_config.yaml"
            tokenizer_path = tokenhmr_root / "data/checkpoints/tokenizer.pth"
            missing = [str(p) for p in (ckpt_path, cfg_path, tokenizer_path) if not p.exists()]
            if missing:
                warnings.warn(
                    "tokenhmr is importable, but these checkpoint files weren't found: "
                    + ", ".join(missing) + " -- human-mesh pose rendering will be skipped this "
                    "session. They ship together in TokenHMR's own release download; unpack it "
                    f"into {tokenhmr_root}/data/checkpoints/."
                )
            else:
                try:
                    with _cwd(tokenhmr_root), _legacy_torch_load():
                        model_tokhmr, model_cfg_tokhmr = load_tokenhmr(
                            checkpoint_path=str(ckpt_path), model_cfg=str(cfg_path),
                            is_train_state=False, is_demo=True,
                        )
                    model_tokhmr = model_tokhmr.to(device).eval()
                    renderer = Renderer(model_cfg_tokhmr, faces=model_tokhmr.smpl.faces)
                except Exception as e:
                    warnings.warn(
                        f"tokenhmr's checkpoint files were found, but loading failed "
                        f"({type(e).__name__}: {e}) -- human-mesh pose rendering will be skipped "
                        f"this session."
                    )
                    model_tokhmr, model_cfg_tokhmr, renderer = None, None, None

    return vidtok, featuremap, human_pose_tokenizer, text_tokenizer, model_tokhmr, model_cfg_tokhmr, renderer


def decode_tokenized_modalities(rel, args, vidtok, featuremap, device, pca_converters):
    """Loads each modality's precomputed VQ tokens for this clip and decodes them back to pixel
    space. Doesn't touch anything under the raw pseudo-label folders (rgb/, depth/, ...).

    pca_converters: one FeatureToPCAConverter per feature-map task, shared with
    process_raw_modalities() -- when raw is available it's called first and fits each PCA basis on
    the raw features, so the reconstruction here is projected through that same basis instead of
    fitting its own independent one (which would give visually incomparable, unrelated colors)."""
    reshaped = lambda tokens: rearrange(torch.tensor(np.expand_dims(tokens, 0)), '1 (t h w) -> 1 t h w', t=5, h=16, w=16)

    gt_rgb_tokens = np.load(sibling_path(args.data_root, args.split, TOKEN_FOLDER["rgb"], rel))[0]
    gt_depth_tokens = np.load(sibling_path(args.data_root, args.split, TOKEN_FOLDER["depth"], rel))[0]
    gt_normal_tokens = np.load(sibling_path(args.data_root, args.split, TOKEN_FOLDER["normals"], rel))[0]
    gt_opticalflow_tokens = np.load(sibling_path(args.data_root, args.split, TOKEN_FOLDER["opticalflow"], rel))[0]

    with torch.no_grad(), torch.autocast(device_type=device.type):
        latents = vidtok["rgb"].regularization.indices_to_codes(reshaped(gt_rgb_tokens).to(device))
        rgb_detok = tensor_to_uint8(rearrange(vidtok["rgb"].decoder(latents).squeeze(0), "c t h w -> t c h w"))
        latents = vidtok["depth"].regularization.indices_to_codes(reshaped(gt_depth_tokens).to(device))
        depth_detok = tensor_to_uint8(rearrange(vidtok["depth"].decoder(latents).squeeze(0), "c t h w -> t c h w"))
        latents = vidtok["normals"].regularization.indices_to_codes(reshaped(gt_normal_tokens).to(device))
        normal_detok = tensor_to_uint8(rearrange(vidtok["normals"].decoder(latents).squeeze(0), "c t h w -> t c h w"))
        latents = vidtok["opticalflow"].regularization.indices_to_codes(reshaped(gt_opticalflow_tokens).to(device))
        opticalflow_detok = tensor_to_uint8(rearrange(vidtok["opticalflow"].decoder(latents).squeeze(0), "c t h w -> t c h w"))

    modality_to_video_detokenized = {
        "tok_video_rgb": torch.tensor(rgb_detok).permute(0, 2, 3, 1),
        "tok_video_depth": torch.tensor(depth_detok).permute(0, 2, 3, 1),
        "tok_video_normal": torch.tensor(normal_detok).permute(0, 2, 3, 1),
        "tok_video_opticalflow": convert_raw_optical_flow(
            np.array(torch.tensor(opticalflow_detok).permute(0, 2, 3, 1)), bound=20
        ),
    }

    # load_and_decode_tokens special-cases modality == "vjepa" (temporal compression differs from
    # dinov2/siglip2) -- pass its literal expected string, not the --task name "vjepa2".
    for task, n_recon_frames, decode_modality in (("dinov2", 17, "dinov2"), ("siglip2", 17, "siglipv2"), ("vjepa2", 17 // 2, "vjepa")):
        tokens = np.load(sibling_path(args.data_root, args.split, TOKEN_FOLDER[task], rel))[0]
        reconstructed = load_and_decode_tokens(tokens, featuremap[task], device.type, n_recon_frames, modality=decode_modality)
        rgb = (pca_converters[task].convert_to_rgb(reconstructed)[0].cpu().numpy() * 255).astype(np.uint8)
        modality_to_video_detokenized[f"tok_video_{task}"] = resize_and_duplicate(rgb)

    return modality_to_video_detokenized


def process_raw_modalities(rel, args, device, featuremap, pca_converters, human_pose_tokenizer, text_tokenizer, model_tokhmr, model_cfg_tokhmr, renderer):
    """Crops/renders every modality straight from its raw pseudo-label file, plus (for det and
    human_poses, which this script doesn't load precomputed tokens for) the tokenize/detokenize
    round trip that stands in for their "detokenized" view.

    pca_converters: one FeatureToPCAConverter per feature-map task, shared with
    decode_tokenized_modalities() -- called first here so each PCA basis gets fit on the raw
    features, then decode_tokenized_modalities() reuses that same basis for the reconstruction
    instead of fitting its own (which would give visually incomparable, unrelated colors)."""
    crop_settings = np.load(sibling_path(args.data_root, args.split, "crop_settings", rel))
    starting_time, ending_time, i, j, h, w, h_flip = crop_settings[args.crop_index]
    top, left, h, w = i, j, h, w

    vr = VideoReader(sibling_path(args.data_root, args.split, "rgb", rel, ".mp4"), ctx=cpu())
    original_video_fps = vr.get_avg_fps()
    selected_frame_indices = np.linspace(starting_time * original_video_fps, ending_time * original_video_fps, 17, dtype=np.int32)
    selected_frame_indices[-1] -= 1
    raw_frames = torch.tensor(decord_frames_to_numpy(vr.get_batch(selected_frame_indices))).permute(0, 3, 1, 2)
    single_crop_video = TF.crop(raw_frames, int(top), int(left), int(h), int(w))  # uint8, C T H W, pre-resize

    resize_128 = T.Resize((128, 128), antialias=True)
    single_crop_video_rgb = resize_128(single_crop_video).permute(0, 2, 3, 1)

    # feature-map modalities: extract fresh features from the raw cropped video (not decoded from
    # tokens) with the same backbone the tokenizer wraps, for comparison against the detokenized view.
    resize_224 = T.Resize((224, 224), antialias=True)
    resize_256 = T.Resize((256, 256), antialias=True)
    video_input_224 = (resize_224(single_crop_video).float() / 255.0).unsqueeze(0).permute(0, 2, 1, 3, 4).to(device)
    video_input_256 = (resize_256(single_crop_video).float() / 255.0).unsqueeze(0).permute(0, 2, 1, 3, 4).to(device)
    with torch.no_grad():
        feature_video_dinov2 = featuremap["dinov2"].get_input_nobatch(video_input_224)
        feature_video_siglip2 = featuremap["siglip2"].get_input_nobatch(video_input_224)
        feature_video_vjepa2 = featuremap["vjepa2"].get_input_nobatch(video_input_256)
    featuremap_raw = {}
    for task, feature_video in (("dinov2", feature_video_dinov2), ("siglip2", feature_video_siglip2), ("vjepa2", feature_video_vjepa2)):
        rgb = (pca_converters[task].convert_to_rgb(feature_video)[0].cpu().numpy() * 255).astype(np.uint8)
        featuremap_raw[f"tok_video_{task}"] = resize_and_duplicate(rgb)

    # depth (not pre-cropped: whole raw clip, one array per README_TOKENIZATION.md)
    raw_depth = np.load(sibling_path(args.data_root, args.split, "depth", rel, ".npz"))["depth_video_raw"]
    if len(raw_depth) != len(vr):
        raise ValueError(f"{rel}: depth raw array length doesn't match the rgb video's frame count")
    single_crop_video_depth = torch.tensor(raw_depth[selected_frame_indices]).unsqueeze(-1).repeat(1, 1, 1, 3).permute(0, 3, 1, 2)
    single_crop_video_depth = resize_128(TF.crop(single_crop_video_depth, int(top), int(left), int(h), int(w))).permute(0, 2, 3, 1)

    # normals: raw storage format varies -- either pre-cropped into n_crops crops already (5D array,
    # like opticalflow below), or one framewise array. In the framewise case, either every raw frame
    # was kept (same length as the rgb video, handled the same way as depth above) or only the frames
    # needed by any crop were kept, in which case this crop's frame indices need remapping into the
    # pruned array's index space via only_extract_indices.
    raw_normal_npz = np.load(sibling_path(args.data_root, args.split, "normals_npz_pseudolabels", rel, ".npz"))["normal_video_raw"]
    if len(raw_normal_npz.shape) == 5:
        single_crop_video_normal = torch.tensor(raw_normal_npz[args.crop_index]).permute(0, 3, 1, 2)
    elif len(raw_normal_npz) != len(vr):
        frame_indices, indices_per_crop = only_extract_indices(crop_settings)
        required_frame_indices = [frame_indices.index(idx) for idx in indices_per_crop[args.crop_index]]
        single_crop_video_normal = torch.tensor(raw_normal_npz[required_frame_indices]).permute(0, 3, 1, 2)
    else:
        single_crop_video_normal = torch.tensor(raw_normal_npz[selected_frame_indices]).permute(0, 3, 1, 2)
    single_crop_video_normal = resize_128(TF.crop(single_crop_video_normal, int(top), int(left), int(h), int(w))).permute(0, 2, 3, 1)

    # optical flow (already split into n_crops crops of 17 frames each, matching crop_settings)
    raw_opticalflow = np.load(sibling_path(args.data_root, args.split, "opticalflow", rel, ".npz"))["frames"]
    single_crop_video_opticalflow = torch.tensor(raw_opticalflow)[args.crop_index].permute(0, 3, 1, 2)
    single_crop_video_opticalflow = resize_128(single_crop_video_opticalflow).permute(0, 2, 3, 1)
    opticalflow_raw_colorized = convert_raw_optical_flow(np.array(single_crop_video_opticalflow), bound=20)

    # detections: raw crop, plus the tokenize/detokenize round trip as its "detokenized" view
    with open(sibling_path(args.data_root, args.split, "det", rel, ".json")) as f:
        detection_dict = json.load(f)
    det_transform = VideoDetectionTransform(det_threshold=0.2, det_max_instances=None, bbox_order='dist_to_orig',
                                            coord_bins=1000, min_visibility=0.0)
    processed = det_transform.image_augment(detection_dict, (starting_time, ending_time, i, j, h, w), False, None, (None, None), None, None)
    gt_processed_det, per_frame_counts = det_transform.postprocess(processed)
    gt_processed_det = merge_tokens_with_frames(gt_processed_det, SPECIAL_TOKENS_DET_NAMES, per_frame_counts)
    det_detokenized = torch.tensor(np.concatenate(visualize_temporal_bboxes(None, gt_processed_det), axis=0))

    video_w, video_h = detection_dict["video_info"]["width"], detection_dict["video_info"]["height"]
    det_raw = []
    for idx in selected_frame_indices:
        detections = detection_dict['detections'][f"frame{idx}"]
        filtered = crop_and_resize_detections(detections, (top, left, h, w), (video_h, video_w), (128, 128))
        filtered = order_bboxes_by_dist_to_orig(filtered, 0.2, 6)
        det_raw.append(draw_boxes_on_blank((128, 128), filtered, color=(255, 0, 0), bg_color=(255, 255, 255)))
    det_raw = np.stack(det_raw, axis=0)

    # class condition
    with open(sibling_path(args.data_root, args.split, "class_condition", rel, ".txt"), encoding="utf-8") as f:
        class_index = f.read().strip()
    class_text = get_class_name_by_index(args.label_map_path, int(class_index)) if args.label_map_path else f"class index {class_index}"
    class_action_video = np.stack([create_text_frame(text=class_text, height=128, width=128, font_size=40)] * 17, axis=0)

    # caption / transcription (text only, not rendered as video)
    with open(sibling_path(args.data_root, args.split, "caption", rel, ".json")) as f:
        gt_caption = json.load(f)[0]
    with open(sibling_path(args.data_root, args.split, "transcription", rel, ".json")) as f:
        gt_transcription = json.load(f)[0]

    # human poses: raw pose params -> crop/resize/stringify (as done on the fly at training time)
    # -> tokenize/detokenize round trip, for both the raw frame's own poses and the crop-space ones.
    with open(sibling_path(args.data_root, args.split, "human_poses", rel, ".json")) as f:
        poses_dict = json.load(f)
    original_height, original_width, _ = vr[0].shape  # human_poses/*.json carries no video_info -- read it from rgb/ instead
    video_info = {'fps': original_video_fps, 'height': int(original_height), 'width': int(original_width)}
    human_pose_transform = VideoHumanPoseTransform()
    processed_poses = human_pose_transform.image_augment(
        {'video_info': video_info, 'frames': poses_dict['frames']}, (starting_time, ending_time, i, j, h, w),
        False, None, (None, None), None, None
    )
    gt_processed_poses, per_frame_counts_poses = human_pose_transform.postprocess(processed_poses)
    gt_processed_poses = merge_tokens_with_frames(gt_processed_poses, SPECIAL_TOKENS_DET_NAMES, per_frame_counts_poses)
    gt_human_pose_dict = decode_human_poses(gt_processed_poses, human_pose_tokenizer, text_tokenizer, first_decode_to_text=False)

    poses_detokenized, poses_raw = [], []
    raw_pose_frames = poses_dict.get('frames', {})
    for idx, (single_frame_poses, gt_frame_cv2) in enumerate(zip(gt_human_pose_dict.values(), single_crop_video_rgb)):
        gt_frame_np = np.array(gt_frame_cv2)
        gt_frame_dimmed = (gt_frame_np * 0.4).astype(np.uint8)
        if single_frame_poses == {}:
            poses_detokenized.append(gt_frame_dimmed)
        else:
            converted = convert_dict_to_tensors(single_frame_poses, device=str(device))
            poses_detokenized.append(visualize_human_poses_custom(converted, gt_frame_np, model_cfg_tokhmr, model_tokhmr, renderer))

        frame_idx = str(selected_frame_indices[idx])
        if frame_idx in raw_pose_frames and raw_pose_frames[frame_idx]:
            converted_raw = convert_dict_to_tensors(raw_pose_frames[frame_idx], device=str(device))
            filtered_raw = filter_dict_by_crop(converted_raw, (int(top), int(left), int(h), int(w)), original_width, original_height)
            if filtered_raw is not None:
                scaled_raw = scale_bbox_dict_with_crop(filtered_raw, (original_width, original_height), (128, 128),
                                                        crop_coords=(int(top), int(left), int(h), int(w)))
                scaled_raw = to_cuda_recursive(scaled_raw)
                poses_raw.append(visualize_human_poses_custom(scaled_raw, gt_frame_np, model_cfg_tokhmr, model_tokhmr, renderer))
            else:
                poses_raw.append(gt_frame_dimmed)
        else:
            poses_raw.append(gt_frame_dimmed)

    modality_to_video_raw = {
        'det': det_raw,
        'class_condition': torch.tensor(class_action_video),
        'tok_video_rgb': single_crop_video_rgb,
        'tok_video_depth': single_crop_video_depth,
        'tok_video_normal': single_crop_video_normal,
        'tok_video_opticalflow': opticalflow_raw_colorized,
        **featuremap_raw,
        'human_poses': torch.tensor(np.stack(poses_raw, axis=0)),
    }
    raw_derived_detokenized = {
        'det': det_detokenized,
        'class_condition': torch.tensor(class_action_video),
        'human_poses': torch.tensor(np.stack(poses_detokenized, axis=0)),
    }
    text_modalities = {"GT caption": gt_caption, "GT transcription": gt_transcription}
    return modality_to_video_raw, raw_derived_detokenized, text_modalities


def main(args):
    cudnn.benchmark = True
    device = torch.device(args.device)

    vidtok, featuremap, human_pose_tokenizer, text_tokenizer, model_tokhmr, model_cfg_tokhmr, renderer = \
        load_tokenizers(args, device)

    rgb_tokens_root = os.path.join(args.data_root, args.split, TOKEN_FOLDER["rgb"])
    all_rel_paths = []
    for dirpath, _, filenames in os.walk(rgb_tokens_root):
        for filename in filenames:
            if filename.endswith(".npy"):
                all_rel_paths.append(os.path.relpath(os.path.join(dirpath, filename), rgb_tokens_root))
    if not all_rel_paths:
        raise FileNotFoundError(
            f"No tokenized rgb clips found under {rgb_tokens_root} -- download K600-MM (see README_DATA.md) "
            f"into --data_root, or point --data_root at your own dataset laid out the same way "
            f"(<split>/tok_video_<task>@<res>/vol_XX/<clip_id>.npy)."
        )
    sampled_rel_paths = random.Random(args.seed).sample(all_rel_paths, min(args.num_samples, len(all_rel_paths)))

    raw_available = os.path.isdir(os.path.join(args.data_root, args.split, "rgb"))
    print(f"Raw pseudo-labels {'found' if raw_available else 'NOT found'} under "
          f"{os.path.join(args.data_root, args.split, 'rgb')} -- "
          f"{'showing raw + detokenized' if raw_available else 'showing detokenized only'} visuals.")

    os.makedirs(args.output_dir, exist_ok=True)
    for rel in sampled_rel_paths:
        clip_id = os.path.splitext(os.path.basename(rel))[0]
        # Shared across the raw and detokenized feature-map PCA calls below, so both are projected
        # through the same basis and are actually visually comparable (see the docstrings on
        # process_raw_modalities/decode_tokenized_modalities).
        pca_converters = {task: FeatureToPCAConverter() for task in ("dinov2", "siglip2", "vjepa2")}

        if raw_available:
            # Called first so each PCA basis is fit on the raw features, not the reconstruction.
            modality_to_video_raw, raw_derived_detokenized, text_modalities = process_raw_modalities(
                rel, args, device, featuremap, pca_converters, human_pose_tokenizer, text_tokenizer,
                model_tokhmr, model_cfg_tokhmr, renderer
            )
            modality_to_video_detokenized = decode_tokenized_modalities(rel, args, vidtok, featuremap, device, pca_converters)
            modality_to_video_detokenized.update(raw_derived_detokenized)

            os.makedirs(os.path.join(args.output_dir, "text_based_modalities"), exist_ok=True)
            with open(os.path.join(args.output_dir, "text_based_modalities", clip_id + ".json"), "w") as f:
                json.dump(text_modalities, f, indent=4)

            os.makedirs(os.path.join(args.output_dir, "metadata_visuals"), exist_ok=True)
            raw_list = [modality_to_video_raw[mod] for mod in modality_to_video_raw]
            detokenized_list = [modality_to_video_detokenized[mod] for mod in modality_to_video_raw]
            save_video_pairs_as_image(raw_list, detokenized_list,
                                      output_path=os.path.join(args.output_dir, "metadata_visuals", clip_id + ".png"))

            for mod, raw_video, detokenized_video in zip(modality_to_video_raw, raw_list, detokenized_list):
                raw_dir = os.path.join(args.output_dir, mod + "_raw")
                detokenized_dir = os.path.join(args.output_dir, mod + "_detokenized")
                os.makedirs(raw_dir, exist_ok=True)
                os.makedirs(detokenized_dir, exist_ok=True)
                save_video_with_imageio(list(np.array(raw_video)), os.path.join(raw_dir, clip_id + ".mp4"), TARGET_FPS)
                save_video_with_imageio(list(np.array(detokenized_video)), os.path.join(detokenized_dir, clip_id + ".mp4"), TARGET_FPS)
        else:
            modality_to_video_detokenized = decode_tokenized_modalities(rel, args, vidtok, featuremap, device, pca_converters)
            for mod, video in modality_to_video_detokenized.items():
                detokenized_dir = os.path.join(args.output_dir, mod + "_detokenized")
                os.makedirs(detokenized_dir, exist_ok=True)
                save_video_with_imageio(list(np.array(video)), os.path.join(detokenized_dir, clip_id + ".mp4"), TARGET_FPS)

        print(f"[{clip_id}] done.")


if __name__ == '__main__':
    args = build_arg_parser().parse_args()

    rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (args.rlimit, rlimit[1]))

    main(args)
