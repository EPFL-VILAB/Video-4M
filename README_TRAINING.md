# Video-4M Training

We provide instructions on how to pretrain Video-4M models on our K600-MM dataset. For instructions on how to download and prepare the K600-MM dataset, please see [README_DATA.md](README_DATA.md).


## General information

### Configs

Training runs are configured using YAML files that are organized as follows:
- **Main training config:** Contains main training configuration and hyperparameters (e.g. model architecture details, number of training steps, etc.), as well as logging and saving information. See [Video-4M_L_pretraining_config.yaml](cfgs/default/video-4m/models/main/Video-4M_L_pretraining_config.yaml) for an example.
- **Data config:** This config sets training data mix, including source datasets, input and target modalities, dataset paths, modality name mappings, etc. See [Video-4M-all_modalities_data_config.yaml](cfgs/default/video-4m/data/k600mm/main/Video-4M-all_modalities_data_config.yaml) for an example. The path to the data config needs to be specified in the main training config.
- **Alphas configs:** Defines the Dirichlet distribution hyperparameters used to sample proportions of tokens from each modality during training, and enables defining mixture of Dirichlet distributions. See [Video-4M_any_to_any_alphas_config.yaml](cfgs/default/video-4m/alphas_mixture/main/Video-4m_any_to_any_alphas_config.yaml) for an example. The path(s) to the alphas config(s) need to be specified in the data config.

To modify training settings, you can either edit/add config files or provide additional command-line arguments.

Pretraining configs for the Video-4M models:

| Model | Config                                                                            |
|---|-----------------------------------------------------------------------------------|
| Video-4M-B | [Config](cfgs/default/video-4m/models/main/Video-4M_B_pretraining_config.yaml)  |
| Video-4M-L | [Config](cfgs/default/video-4m/models/main/Video-4M_L_pretraining_config.yaml)  |
| Video-4M-XL | [Config](cfgs/default/video-4m/models/main/Video-4M_XL_pretraining_config.yaml) |


### Training Video-4M Models

The training script supports multi-node training with PyTorch Distributed Data Parallel (DDP) and Fully Sharded Data Parallel (FSDP).

To train a Video-4M base model using DDP, run:

```bash
OMP_NUM_THREADS=1 torchrun --nproc_per_node=8 run_training_video_4m.py \
--config cfgs/default/video-4m/models/main/Video-4M_B_pretraining_config.yaml
```

To train a Video-4M model using FSDP (more memory efficient for L and XL models), run:

```bash
OMP_NUM_THREADS=1 torchrun --nproc_per_node=8 run_training_video_4m_fsdp.py \
--config cfgs/default/video-4m/models/main/Video-4M_L_pretraining_config.yaml
```
