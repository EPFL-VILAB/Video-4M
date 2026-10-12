"""
pipeline_past.py -- "past prediction" companion to notebooks/pipeline.py.

Mirror of the forward (future-prediction) helpers, but conditioning on the
LAST few frames and generating the earlier ones. Import alongside `pipeline`;
reuses pipeline.run_generation / pipeline.decode_results / display helpers.

Two conditioning builders differ from the forward code:
  * dense (rgb, depth, ...): condition on the LAST tokens via
    image_mask_first_last_frame_conditional (past=0, future=seed_tokens).
  * det (sequence): give the last `future_frames` frames their real markers,
    scaffold earlier frames as empty (marker + sentinel) slots. Uses the
    realid transform so given frames keep true ids and land at the END.

NOTE: verify image_mask_first_last_frame_conditional's argument order matches
your helper_functions version -- see the call in build_past_batched_sample.
"""

import torch

import pipeline
from pipeline import (
    CONFIGS,
    DETECTION_SIZE,
    DET_S1_VOCAB_ID,
    FUTURE_CHAIN,
    FUTURE_SEED_MODALITIES,
    init_empty_target_modality,
    _build_det_sentinel_sequence,
    _set_full_conditioning,
    _build_future_schedule,
)
from dataset_visualization.helper_functions import image_mask_first_last_frame_conditional


PAST_SEED_TOKEN_OPTIONS = {
    4: 256,
    8: 512,
    12: 768,
    16: 1024,
}
PAST_SEED_TOKENS_TO_FRAMES = {256: 4, 512: 8, 768: 12, 1024: 16}
#PAST_DET_FRAMES = {"last_2_frames": 2, "last_4_frames": 4, "last_8_frames": 8, "last_12_frames": 12, "last_16_frames": 16}
#PAST_DET_FRAMES = {f"last_{n}_frames": n for n in range(1, 18)}
PAST_DET_FRAMES = {n: n for n in range(1, 18)}

TOTAL_FRAMES = 17
MARKER_BASE = 30004


def S_ID(i):
    return i + 4  # [S_1] = 5 -> [S_i] = i + 4


def transform_tensor_with_markers_realid(tensor, start_sentinel=5, start_marker=MARKER_BASE):
    """Assign each [S_i] its REAL marker (start_marker + (i-1)); no rank
    renumbering, no padding."""
    device = tensor.device
    flat = tensor.flatten()
    out = []
    for t in flat:
        v = t.item()
        if 5 <= v <= 21:
            out.append(start_marker + (v - start_sentinel))
        else:
            out.append(v)
    return torch.tensor(out, device=device).unsqueeze(0)


def _build_det_past_conditioning(example, future_frames, text_tokenizer, device):
    """Condition on the LAST `future_frames` frames; scaffold earlier frames as
    empty (marker + sentinel) slots so the model fills them. Real-order layout:
        [S_1](empty) ... [S_{k-1}](empty) [S_k] boxes ... [S_17] boxes
    with k = 17 - future_frames + 1.
    """
    start_frame = TOTAL_FRAMES - future_frames + 1

    sequence = _build_det_sentinel_sequence(example)
    seq_ids = text_tokenizer.encode(sequence).ids

    cond_start_idx = seq_ids.index(S_ID(start_frame))
    given_blocks = seq_ids[cond_start_idx:]
    given_tensor = torch.tensor(given_blocks).to(device).unsqueeze(0)
    given_markers = transform_tensor_with_markers_realid(given_tensor).squeeze(0).tolist()

    empty_early = []
    for f in range(1, start_frame):
        empty_early.append(MARKER_BASE + (f - 1))
        empty_early.append(5 + (f - 1))

    input_seq_ids = torch.tensor(empty_early + given_markers, device=device)

    max_length = (DETECTION_SIZE + 1) * 2
    tensor = torch.zeros(max_length, dtype=torch.int)
    target_mask = torch.ones(max_length, dtype=torch.bool)
    input_mask = torch.ones(max_length, dtype=torch.bool)
    decoder_attention_mask = torch.ones(max_length, dtype=torch.int)

    L = len(input_seq_ids)
    tensor[:L] = input_seq_ids.to(dtype=torch.int).cpu()
    input_mask[:L] = 0
    tensor[L] = DET_S1_VOCAB_ID
    target_mask[L:L + DETECTION_SIZE] = 0
    tensor[L + DETECTION_SIZE - 1] = 22 - future_frames
    decoder_attention_mask[L:L + DETECTION_SIZE] = 0

    return {
        "tensor": tensor.unsqueeze(0).to(device),
        "input_mask": input_mask.unsqueeze(0).to(device),
        "target_mask": target_mask.unsqueeze(0).to(device),
        "decoder_attention_mask": decoder_attention_mask.unsqueeze(0).to(device),
    }


def build_past_batched_sample(example, seed_modality, seed_option, tokenizers,
                              chain=None, extra_cond_modality=None, overrides=None):
    """Past-prediction analogue of pipeline.build_future_batched_sample.

    seed_option: key of PAST_SEED_TOKEN_OPTIONS, e.g. "last_4_frames".
    seed_modality: one of FUTURE_SEED_MODALITIES ("rgb","depth",...,"det").
    extra_cond_modality: optionally fully condition on e.g. "caption".
    Returns (batched_sample, schedule, target_domains).
    """
    assert seed_modality in FUTURE_SEED_MODALITIES, f"{seed_modality} not supported"
    chain = chain or FUTURE_CHAIN
    device = tokenizers.device

    if seed_modality == "det":
        future_frames = PAST_DET_FRAMES[seed_option]
        schedule_seed_tokens = future_frames  # det ignores value; needs non-None
        seed_tokens = None
    else:
        seed_tokens = PAST_SEED_TOKEN_OPTIONS[seed_option]
        schedule_seed_tokens = seed_tokens

    schedule, target_domains, tokens_per_target = _build_future_schedule(
        chain, seed_modality, schedule_seed_tokens, extra_cond_modality, overrides=overrides
    )

    batched_sample = {}
    for target_mod, ntoks in zip(target_domains, tokens_per_target):
        batched_sample = init_empty_target_modality(
            batched_sample, tokenizers.modality_info, target_mod, 1, ntoks, device, False
        )

    if seed_modality == "det":
        batched_sample["det"] = _build_det_past_conditioning(
            example, future_frames, tokenizers.text_tokenizer, device
        )
    else:
        seed_domain = CONFIGS[seed_modality][0]
        seed_gt_tokens = CONFIGS[seed_modality][4]
        # past=0 (nothing from start), future=seed_tokens (the tail),
        # target = the rest (earlier frames).
        batched_sample[seed_domain] = image_mask_first_last_frame_conditional(
            example[seed_modality], seed_gt_tokens, 0, seed_tokens,
            seed_gt_tokens - seed_tokens, device=device,
        )

    if extra_cond_modality:
        _set_full_conditioning(batched_sample, extra_cond_modality, example, tokenizers.text_tokenizer, device)

    return batched_sample, schedule, target_domains


def run_past_multi_seed(example, seed_modality, seed_option, tokenizers, model,
                        chain=None, extra_cond_modality=None, overrides=None,
                        seeds=(7, 8, 9), top_p=0.8, top_k=0.0):
    """Build once per seed, generate, decode. Returns {seed: decoded_dict}.
    Use to show different rollouts converging to the same conditioned frames."""
    results_by_seed = {}
    for s in seeds:
        bs, sched, tgt = build_past_batched_sample(
            example, seed_modality, seed_option, tokenizers,
            chain=chain, extra_cond_modality=extra_cond_modality, overrides=overrides,
        )
        out = pipeline.run_generation(bs, sched, tgt, model, tokenizers, seed=s, top_p=top_p, top_k=top_k)
        results_by_seed[s] = pipeline.decode_results(out, tgt, tokenizers)
    return results_by_seed


# --- file loaders for the past-generation experiments ------------------------
# Your assets/examples_predicting_the_past/ folder is FLAT (not the curated HF repo
# layout that pipeline.load_example expects), with one file per modality:
#   past_generation_rgb_1.mp4      -> rgb   (tokenized via tokenize_raw_video)
#   past_generation_depth_1.npy    -> depth tokens [1280] or [1,1280]
#   past_generation_det_1.json     -> raw detection_dict
#   crop_settings_1.npy            -> crop settings for the det transform
#
# load_past_example reads ONLY the paths you pass -- unlike pipeline.load_example
# it does not require all 11 modalities, and it reads local files (no HF download).
import json as _json
import numpy as _np


def load_past_example(rgb_mp4=None, depth_npy=None, normal_npy=None,
                      opticalflow_npy=None, bboxes_json=None,
                      crop_settings_npy=None, caption=None, tokenizers=None):
    """Flat-file, local analogue of pipeline.load_example for the
    past-generation assets. Pass only the file(s) your experiment needs;
    seed on whichever modality you provide.

    det processing matches pipeline.load_example / _process_example_detections:
    it stores the raw detection_dict + crop_settings, and the transform runs
    later inside _build_det_past_conditioning.

    Returns (example, previews). `previews` is a dict of decoded GT videos
    ready for show_past_experiment, keyed by modality:
        previews["rgb"]   -> 17-frame uint8 rgb GT (the figure's GT/top row)
        previews["depth"] -> 17-frame uint8 depth GT (if depth loaded)
        previews["det"]   -> 17-frame uint8 det GT boxes (if det loaded)
    So for a depth experiment you use previews["rgb"] and previews["depth"];
    for det, previews["rgb"] and previews["det"].
    """
    example = {}
    previews = {}

    if rgb_mp4 is not None:
        assert tokenizers is not None, "pass tokenizers= to load rgb"
        example["rgb"], previews["rgb"] = pipeline.tokenize_raw_video(str(rgb_mp4), tokenizers)

    if depth_npy is not None:
        arr = _np.load(str(depth_npy))
        example["depth"] = arr[0] if arr.ndim == 2 else arr
        if tokenizers is not None:
            previews["depth"] = pipeline.decode_example_modality(example, "depth", tokenizers)

    for _mod, _path in (("normal", normal_npy), ("opticalflow", opticalflow_npy)):
        if _path is not None:
            _arr = _np.load(str(_path))
            example[_mod] = _arr[0] if _arr.ndim == 2 else _arr
            if tokenizers is not None:
                previews[_mod] = pipeline.decode_example_modality(example, _mod, tokenizers)

    if bboxes_json is not None:
        obj = _json.load(open(str(bboxes_json), "rb"))
        if isinstance(obj, str):
            example["det"] = obj
        elif isinstance(obj, list) and obj and isinstance(obj[0], str):
            example["det"] = obj[0]
        else:
            assert crop_settings_npy is not None, "det raw dict needs crop_settings_npy="
            example["detection_dict"] = obj
            example["crop_settings"] = _np.load(str(crop_settings_npy))
        if tokenizers is not None:
            previews["det"] = pipeline.decode_example_modality(example, "det", tokenizers)

    if caption is not None:
        example["caption"] = caption

    return example, previews


# --- saving generated videos -------------------------------------------------
def save_past_videos(results_by_seed, seed_modality, output_folder,
                     fps=4, previews=None, return_paths=False):
    """Save generated videos to mp4 (original resolution, NO input-frame border).

    Writes, under output_folder/:
        <seed_modality>_pred_seed<N>.mp4   (the conditioned modality's generation)
        rgb_pred_seed<N>.mp4               (the rgb generation; skipped if seed is rgb
                                            since it would duplicate the above)
    Optionally, if `previews` (the dict from load_past_example) is passed, also:
        <seed_modality>_gt.mp4  and  rgb_gt.mp4

    results_by_seed: {seed: {seed_modality: video, "rgb": video}} from
    run_past_multi_seed. Videos are (T,H,W,3) uint8 arrays; saved as-is.

    return_paths=False (default): returns None, so running the cell prints nothing.
    return_paths=True: returns the list of written file paths.
    """
    import os
    import imageio
    import numpy as _np3

    os.makedirs(output_folder, exist_ok=True)
    is_rgb = (seed_modality == "rgb")

    def _write(video, name):
        frames = video if isinstance(video, (list, tuple)) else [video[i] for i in range(len(video))]
        frames = [_np3.asarray(f).astype("uint8") for f in frames]
        path = os.path.join(output_folder, name)
        imageio.mimwrite(path, frames, format="mp4", fps=fps)
        return path

    import json

    saved = []
    for s, res in results_by_seed.items():
        saved.append(_write(res[seed_modality], f"{seed_modality}_pred_seed{s}.mp4"))
        if not is_rgb:
            saved.append(_write(res["rgb"], f"rgb_pred_seed{s}.mp4"))
        # also save any generated text modalities (caption / transcription)
        text_out = {}
        for tk in ("caption", "transcription"):
            if tk in res and res[tk] is not None:
                text_out[tk] = res[tk]
        if text_out:
            tpath = os.path.join(output_folder, f"text_seed{s}.json")
            with open(tpath, "w") as f:
                json.dump(text_out, f, indent=2, ensure_ascii=False)
            saved.append(tpath)

    if previews is not None:
        if seed_modality in previews:
            saved.append(_write(previews[seed_modality], f"{seed_modality}_gt.mp4"))
        if "rgb" in previews and not is_rgb:
            saved.append(_write(previews["rgb"], "rgb_gt.mp4"))

    return saved if return_paths else None

    
