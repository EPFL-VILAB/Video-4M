# Evaluation

This README provides instructions for generating RGB videos using Video-4M and performing evaluations using the `run_generation.py` script.

**Note:** If you just want to interactively perform inference with Video-4M, see the [notebooks](notebooks/) instead.

Specifically, we focus on 3 RGB generation tasks:

- Class to Video
- Caption to Video
- Frame-conditioned (1- or 5-frame) video generation

Evaluation requires the K600-MM test split -- see [README_DATA.md](README_DATA.md) to download and set it up, then pass its root via `--data_path`.

## Generation parameters

Video-4M supports both direct generation of the target modality and generation via chaining, which first generates intermediate modalities before the final target modality.

Which modalities are given as conditioning, which are generated, and in what order/schedule, are all controlled by hyphen-separated string arguments (all lists must be the same length as the chain):

- To specify the input modality/modalities, we use `--cond_domains_user` (default `caption`)
- To define the generation order, we use `--my_custom_chain` (default `transcription-siglip-det-depth-rgb`)
- Additionally, we have to specify `--autoregression_schemes`, `--decoding_steps`, `--token_decoding_schedules`, `--tokens_per_target`, `--temps`, `--temp_schedules`, `--cfg_scales`, `--cfg_schedules`. These arguments are set for each modality, in the same order as `--my_custom_chain`.
- For frame-conditioned tasks, we use `--partial_conditioning` / `--partial_conditioning_tokens` to specify the partial input frames (e.g., the first frame). You can also see `notebooks/02_future_prediction_in_any_modality.ipynb` for the interactive equivalent of this mode.

## Metrics

`run_generation.py` reports the following metrics:
- **FVD**
- **MAE**, **MSE**, **PSNR** (reconstruction-style metrics against ground truth)
- A semantic alignment score between generated video and the conditioning text/caption, via either a UMT-Kinetics classifier or ViCLIP video-language model

### Metric weights

- **FVD** needs an I3D torchscript checkpoint -- [download it here](https://www.dropbox.com/scl/fi/c5nfs6c422nlpj880jbmh/i3d_torchscript.pt?rlkey=x5xcjsrz0818i4qxyoglp5bb8&e=2) and pass its path via `--i3d_ckpt_path`.
- **ViCLIP** (caption-to-video alignment) downloads its checkpoint from the Hugging Face Hub automatically -- no setup needed.
- **UMT-Kinetics** (class-to-video alignment) also downloads from the Hub automatically, but the checkpoint repo is gated: accept the terms at [huggingface.co/OpenGVLab/UMT](https://huggingface.co/OpenGVLab/UMT) and log in locally with `huggingface-cli login` first. Override with `--umt_ckpt_path` if you already have a local copy.

## Running experiments

To perform **text-to-video generation** via chaining, run the following command. Tokenizer checkpoints are downloaded automatically from Hugging Face.

```bash
 OMP_NUM_THREADS=1 torchrun --nproc_per_node=4 run_generation.py \
     --config cfgs/default/video-4m/models/main/Video-4M_L_pretraining_config.yaml \
     --output_dir ./eval_visuals_seed0 \
     --data_path /path/to/k600-mm \
     --model_path /path/to/checkpoint.pth \
     --i3d_ckpt_path /path/to/i3d_torchscript.pt \
     --seed 0 \
     --batch_size 6 \
     --cond_domains_user "caption" \
     --my_custom_chain "transcription-siglip-det-depth-rgb" \
     --autoregression_schemes "autoregressive-roar-autoregressive-roar-roar" \
     --decoding_steps "0-50-0-50-100" \
     --tokens_per_target "450-980-750-1280-1280" \
     --token_decoding_schedules "0-linear-0-linear-linear" \
     --temps "1.0-1.0-1.0-1.0-1.0" \
     --temp_schedules "constant-constant-constant-constant-constant" \
     --cfg_scales "2.0-2.0-2.0-2.0-2.0" \
     --cfg_schedules "constant-constant-constant-constant-constant" \
     --num_log_videos 50
```

We can perform direct generation for the same task by removing the chaining modalities and their corresponding hyperparameters.

```bash
 OMP_NUM_THREADS=1 torchrun --nproc_per_node=4 run_generation.py \
    --config cfgs/default/video-4m/models/main/Video-4M_L_pretraining_config.yaml \
    --output_dir ./eval_visuals_seed0 \
    --data_path /path/to/k600-mm \
    --model_path /path/to/checkpoint.pth \
    --i3d_ckpt_path /path/to/i3d_torchscript.pt \
    --seed 0 \
    --cond_domains_user "caption" \
    --my_custom_chain "rgb" \
    --autoregression_schemes "roar" \
    --decoding_steps "100" \
    --tokens_per_target "1280" \
    --token_decoding_schedules "linear" \
    --temps "2.0" \
    --temp_schedules "constant" \
    --cfg_scales "4.0" \
    --cfg_schedules "constant" \
    --num_log_videos 20 \
    --top_p "0.80"
```

For frame-conditioned tasks, we specify the partial conditioning via the `--partial_conditioning` / `--partial_conditioning_tokens` arguments.

Our RGB tokenizer performs temporal compression with a factor of 1 for the first frame, and 4 for the remaining frames. So conditioning on the first frame uses 256 tokens, and for the first 5 frames, we specify 512 tokens.

```bash
 # replace partial_conditioning_tokens with 256 for 1 frame conditional video generation
 OMP_NUM_THREADS=1 torchrun --nproc_per_node=4 run_generation.py \
     --config cfgs/default/video-4m/models/main/Video-4M_L_pretraining_config.yaml \
     --output_dir ./eval_visuals \
     --data_path /path/to/k600-mm \
     --model_path /path/to/checkpoint.pth \
     --i3d_ckpt_path /path/to/i3d_torchscript.pt \
     --seed 0 \
     --batch_size 6 \
     --cond_domains_user "rgb" \
     --my_custom_chain "caption-transcription-siglip-det-depth-rgb" \
     --should_complete_partial_conditioned_modalities \
     --partial_conditioning \
     --partial_conditioning_tokens 512 \
     --autoregression_schemes "autoregressive-autoregressive-roar-autoregressive-roar-roar" \
     --decoding_steps "0-0-50-0-50-100" \
     --tokens_per_target "256-450-980-750-1280-1280" \
     --token_decoding_schedules "0-0-linear-0-linear-linear" \
     --temps "1.0-1.0-1.0-1.0-1.0-1.0" \
     --temp_schedules "constant-constant-constant-constant-constant-constant" \
     --cfg_scales "1.0-1.0-1.0-1.0-1.0-1.0" \
     --cfg_schedules "constant-constant-constant-constant-constant-constant" \
     --num_log_videos 50
```
