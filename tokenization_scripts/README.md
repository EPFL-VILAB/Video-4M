# Tokenization scripts

These scripts convert your own raw pretraining data into the discrete tokens consumed by
`run_training_video_4m.py` / `run_training_video_4m_fsdp.py`. See
[README_TOKENIZATION.md](../README_TOKENIZATION.md) for the expected raw data layout and the
commands to run.

- **`save_vq_tokens_video.py`** handles crop settings, RGB, depth, surface normals, and optical
  flow. With `--save_crop_settings_only`, it generates the crop settings (i.e., which
  spatial/temporal crop each sample gets) that every other modality is aligned on, without
  loading any tokenizer. Otherwise, `--task rgb`/`depth`/`normals`/`opticalflow` tokenizes that
  modality. Note that the crop settings must already exist for each clip, so please run
  `--save_crop_settings_only` first.
- **`save_vq_tokens_video_feature_maps.py`** tokenizes the feature-map modalities
  (`--task dinov2`/`siglip2`/`vjepa2`). We keep it separate from the script above because it
  loads its tokenizer through a different path (`load_model_from_config_m`, see below) and uses
  different feature-extraction methods.
- **`save_vq_tokens_video_human_poses.py`** works a bit differently from the two scripts above:
  it doesn't crop, resize, or produce final tokens. For human poses, cropping, resizing, and
  stringification happen on the fly at training time (see `VideoHumanPoseTransform` in
  `fourm/data/modality_transforms.py`), driven by `crop_settings/` just like the other
  modalities. The only step that needs a GPU forward pass ahead of time is encoding each
  frame's body pose with the pose VQ-VAE (`EPFL-VILAB/4M_tokenizers_human-poses_1k_8`, which is
  downloaded from the Hub, so no `--ckpt_path` is needed). This script precomputes that step,
  and writes the result into an augmented copy of the raw pseudo-label JSON.

`_common.py` holds a couple of helpers shared across the scripts (`find_image_extension`,
`get_corrupt_samples`). You shouldn't need to modify or import it directly. Each script builds
its own `argparse` parser, so no CLI flags are defined in `_common.py`.

## Which feature extractor runs for which `--task`

`save_vq_tokens_video_feature_maps.py` covers three feature-map modalities from one script.
`FEATURE_EXTRACTOR_METHODS` maps `--task` to the `AutoencodingEngine` method that extracts that
modality's features (`extract_dino_features` / `extract_siglip_features` /
`extract_vjepa_features`, see `third_party/vidtok_v2/models/autoencoder.py`). `--task` is
restricted to `{dinov2, siglip2, vjepa2}`, so an invalid value is rejected immediately instead
of silently running the wrong extractor.

## Which VidTok variant each script uses

We vendor two VidTok packages under `third_party/`: `vidtok` (the original upstream version)
and `vidtok_v2` (an extended fork with its own model variants). Which one a script uses is
determined by the `target:` fields inside its config yaml (`tokenization_scripts/configs/`),
not by the script itself. `load_model_from_config` (`vidtok`, used by `save_vq_tokens_video.py`)
and `load_model_from_config_m` (`vidtok_v2`, used by `save_vq_tokens_video_feature_maps.py`)
are otherwise identical loaders that instantiate whatever class the yaml points to.

- **RGB / depth / normals / optical flow** use `vidtok_fsq_causal_488_32768.yaml`, whose
  targets point to `vidtok.*`. This matters in practice: the RGB checkpoint was trained with
  the original `vidtok` discriminator (`kw=4`), which differs from the `vidtok_v2` one (`kw=3`,
  changed later for the feature-map tokenizers). Pointing this config to `vidtok_v2.*` would
  therefore cause a state_dict shape mismatch when loading the checkpoint.
- **Feature-map tokenizers** (DINOv2 / SigLIP 2 / V-JEPA 2) use configs whose targets point to
  `vidtok_v2.*`, and are loaded via `load_model_from_config_m` accordingly.

If you add a new tokenizer config, please use the loader that matches whichever
`vidtok`/`vidtok_v2` package its `target:` fields point to. Using the other loader only works
today because the two loaders are currently identical, which may not remain the case.
