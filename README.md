# Any-to-Any Video Modeling: Modeling the World by Traversing Time and Modalities

[Muhammad Uzair Khattak](https://muzairkhattak.github.io/), [Won Jun Kim](https://one-june.github.io/), [Reza Abbassi](https://abbasireza.github.io/), [Albias Havolli](https://www.linkedin.com/in/albias-havolli-a9065924b/), [Michael Murphy](https://www.linkedin.com/in/m1chaelmurphy/), [Amir Zadeh](https://www.linkedin.com/in/amir-zadeh-894921320/), [Chuan Li](https://www.linkedin.com/in/chuan-li-a9474b63/), [Muhammad Ferjad Naeem*](https://ferjad.github.io/), [Oğuzhan Fatih Kar*](https://ofkar.github.io/), [Roman Bachmann*](https://roman-bachmann.github.io/), [Andrei Atanov*](https://andrewatanov.github.io/), [Federico Tombari](https://federicotombari.github.io/), [Amir Zamir](https://vilab.epfl.ch/zamir/)

EPFL, Google, Lambda

*Official implementation and pre-trained checkpoints for Video-4M, an any-to-any multimodal model for the video domain that allows traversal across both modality and time axes.*

[`🌐 Project page`](https://video-4m.epfl.ch/) | [`📄 Paper`](https://video-4m.epfl.ch/assets/Video_4M.pdf) | [`🤗 Checkpoints`](https://huggingface.co/EPFL-VILAB/Video-4M-models) | [`🤗 Tokenizers`](https://huggingface.co/EPFL-VILAB/Video-4M-tokenizers) | [`🤗 Demo`](https://huggingface.co/spaces/EPFL-VILAB/Video-4M) | [`BibTeX`](#citation)

<br>

![Video-4M overview](./assets/pull_figure_25_sept_latest_lightmode.png#gh-light-mode-only)
![Video-4M overview](./assets/pull_figure_25_sept_latest_darkmode.png#gh-dark-mode-only)


## Table of contents
- [Usage](#usage)
    - [Installation](#installation)
    - [Quick start](#quick-start)
    - [Data](#data)
        - [Visualizing K600-MM](#visualizing-k600-mm)
    - [Tokenization](#tokenization)
    - [Training](#training)
    - [Chained video generations & evaluation](#evaluation)
- [Model zoo](#model-zoo)
    - [Video-4M model weights](#video-4m-model-weights)
    - [Tokenizers model weights](#tokenizers-model-weights)
- [License](#license)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)

## Usage

### Installation

1. Clone this repository and navigate to the root directory:
```bash
git clone https://github.com/EPFL-VILAB/Video-4M.git
cd Video-4M
```

2. Create a new conda environment, then install the package and its dependencies:
```bash
conda create -n video4m python=3.9 -y
conda activate video4m
pip install --upgrade pip  # enable PEP 660 support
pip install -e .
```

### Quick start

We provide two ways to get started with Video-4M: the Hugging Face demo, and notebooks.

The [🤗 Space demo](https://huggingface.co/spaces/EPFL-VILAB/Video-4M) lets you test Video-4M without any local setup.

Alternatively, we provide [notebooks](notebooks/) in this repository, which walk through the main capabilities of Video-4M:

- **RGB-to-all & chained generations** ([**`01_chained_generations.ipynb`**](notebooks/01_chained_generations.ipynb))
  Generate every other modality from RGB video, compare chained vs. direct text-to-video, and condition the generations on multiple available modalities at once.

- **Future prediction in any modality** ([**`02_future_prediction_in_any_modality.ipynb`**](notebooks/02_future_prediction_in_any_modality.ipynb))
  Given the first frame (or first 5 frames) of one modality, predict the future in any of the other modality spaces.

- **Counterfactual generations with modalities as actions** ([**`03_counterfactual_generations_with_modalities_as_actions.ipynb`**](notebooks/03_counterfactual_generations_with_modalities_as_actions.ipynb))
  Explore different use cases for controllable generation, e.g., steering generation rollouts starting from a first frame with a caption or a bounding-box sequence, or changing video semantics by varying an object's label in the bounding-box modality.

- **Past trajectory generation** ([**`04_predicting_past_from_future.ipynb`**](notebooks/04_predicting_past_from_future.ipynb))
  Given the last few frames in any modality, generate past trajectories that converge to them.

The notebooks are built on [`notebooks/pipeline.py`](notebooks/pipeline.py), a reusable wrapper around our generation code [run_generation.py](run_generation.py). A minimal example is shown below:

```python
from notebooks import pipeline
from notebooks.display_utils import video_grid

tokenizers = pipeline.load_tokenizers()                            # downloads the 7 tokenizers from the Hub on first call
model = pipeline.load_model(tokenizers, model_name="Video-4M_Pred_L")  # downloads the model from the Hub on first call

example = pipeline.load_example(pipeline.list_examples()[0])  # downloads pre-tokenized video examples from the Hub, and selects the first one

results = pipeline.generate(
    example, input_modalities=["rgb"],
    chain=pipeline.CHAIN_PRESETS["rgb_to_others"]["chain"],  # you can also define a custom chain, e.g. ['caption', 'depth']
    tokenizers=tokenizers, model=model,
)
# results["depth"], results["normal"], results["caption"], ...  (one entry per generated modality in the output dict)

video_grid(results, cols=5, width=170, title="rgb -> everything else")  # for visualizing the generation results
```

### Data

To pretrain Video-4M, we constructed K600-MM, a multimodal dataset comprising 12 aligned modalities across approximately 392K training and 30K validation videos.
See [README_DATA.md](README_DATA.md) for instructions on downloading and setting up K600-MM, which can be used directly for pretraining/evaluation.

#### Visualizing K600-MM

Once K600-MM is downloaded, we can sanity-check it by visualizing the detokenized video samples across all modalities using the following command.

```bash
python dataset_visualization/visualize_k600mm_samples.py \
    --data_root /path/to/k600-mm \
    --split train \
    --num_samples 20 \
    --output_dir ./dataset_visualization_output
```

Tokenizer checkpoints are downloaded automatically from the Hub. If `--data_root` also has the raw pseudo-labels alongside the tokenized data (e.g. if you built K600-MM from scratch yourself, see [README_DATA.md](README_DATA.md#notes-on-constructing-k600-mm-from-scratch)), both raw and detokenized visuals are rendered side by side for comparison; otherwise, only the detokenized visuals are shown.

### Tokenization

We provide tokenization scripts for tokenizing custom multimodal video datasets. See [README_TOKENIZATION.md](README_TOKENIZATION.md) to get started.

### Training

See [README_TRAINING.md](README_TRAINING.md) for instructions on how to pretrain Video-4M models.

### Evaluation

See [README_EVALUATION.md](README_EVALUATION.md) for instructions on evaluating direct and chained generations for video generation tasks (e.g., text-to-video).

## Model zoo

We provide Video-4M and tokenizer checkpoints which are hosted on Hugging Face.

### Video-4M model weights

We release two checkpoint versions: a standard Video-4M model, and Video-4M-Pred. For Video-4M-Pred checkpoint, the pretraining input-output mixture is biased toward predicting video from sparse modalities (e.g. caption, transcription) and toward future prediction tasks. However, it can still perform all other any-to-any tasks.

| Model            | Params | Config | Weights |
|------------------|---|---|---|
| Video-4M-L      | 705M | [Config](cfgs/default/video-4m/models/main/Video-4M_L_pretraining_config.yaml) | [🤗 Hub](https://huggingface.co/EPFL-VILAB/Video-4M-models) |
| Video-4M-Pred-L | 705M | [Config](cfgs/default/video-4m/models/main/Video-4M_Pred_L_pretraining_config.yaml) | [🤗 Hub](https://huggingface.co/EPFL-VILAB/Video-4M-models) |

We also provide pretraining configs for Video-4M across other model sizes, e.g., Video-4M-B and Video-4M-XL (see [README_TRAINING.md](README_TRAINING.md#training-video-4m-models)).

### Tokenizers model weights

| Modality        | Tokens per clip | Vocab size                         | Weights |
|-----------------|-----------------|------------------------------------|---|
| RGB             | 1280            | 32,768                             | [🤗 Hub](https://huggingface.co/EPFL-VILAB/Video-4M-tokenizers/tree/main/rgb) |
| Depth           | 1280            | 32,768                             | [🤗 Hub](https://huggingface.co/EPFL-VILAB/Video-4M-tokenizers/tree/main/depth) |
| Surface normals | 1280            | 32,768                             | [🤗 Hub](https://huggingface.co/EPFL-VILAB/Video-4M-tokenizers/tree/main/surface-normals) |
| Optical flow    | 1280            | 32,768                             | [🤗 Hub](https://huggingface.co/EPFL-VILAB/Video-4M-tokenizers/tree/main/opticalflow) |
| V-JEPA 2        | 1024            | 16,807                             | [🤗 Hub](https://huggingface.co/EPFL-VILAB/Video-4M-tokenizers/tree/main/v-jepa-2) |
| DINOv2          | 1280            | 16,807                             | [🤗 Hub](https://huggingface.co/EPFL-VILAB/Video-4M-tokenizers/tree/main/dinov2) |
| SigLIP 2        | 980             | 16,807                             | [🤗 Hub](https://huggingface.co/EPFL-VILAB/Video-4M-tokenizers/tree/main/siglip-2) |
| 3D Human poses  | 0-4675          | 1000 | [🤗 Hub](https://huggingface.co/EPFL-VILAB/4M_tokenizers_human-poses_1k_8) |


### Tokenizers for modalities that are represented sequentially

Caption, transcription, and bounding boxes share one WordPiece tokenizer (special tokens are included for quantized bounding-box coordinates and per-frame sentinel markers). Class condition is used as an input modality only, and uses a learned embedding layer with 600 entries (one per K600 action category), which is pretrained as part of the Video-4M model.

Below, we provide an example of loading the RGB tokenizer directly and using its `encode`/`decode` calls:

```python
import torch
from notebooks import pipeline

tokenizers = pipeline.load_tokenizers()  # downloads the 7 tokenizers from the Hub on first call
rgb_tokenizer = tokenizers.modality_config["tok_video_rgb@128"]["tokenizer"]

# A real clip: [0, 1] pixels, resized to 128x128, then normalized to
# [-1, 1] (mean=0.5, std=0.5)
video = torch.randn(1, 3, 17, 128, 128).to(tokenizers.device)  # B C T H W, 17 frames

with torch.no_grad():
    # Encode: video -> discrete RGB tokens
    _, reg_log = rgb_tokenizer.encode(video, return_reg_log=True)
    tokens = reg_log["indices"].reshape(-1)
    print(tokens.shape)  # torch.Size([1280])

    # Decode: tokens -> reconstructed video
    latents = rgb_tokenizer.regularization.indices_to_codes(reg_log["indices"])
    reconstructed = rgb_tokenizer.decoder(latents)
    print(reconstructed.shape)  # torch.Size([1, 3, 17, 128, 128])
```

## License

The code in this repository is released under the Apache 2.0 license as found in the [LICENSE](LICENSE) file.

The model weights in this repository are released under the Sample Code license as found in the [LICENSE_WEIGHTS](LICENSE_WEIGHTS) file.

## Citation

If you find this repository useful, please consider citing:

```
@article{video4m2026,
    title={{Any-to-Any Video Modeling: Modeling the World by Traversing Time and Modalities}},
    author={Khattak, Muhammad Uzair and Kim, Won Jun and Abbassi, Reza and Havolli, Albias and Murphy, Michael and Zadeh, Amir and Li, Chuan and Naeem, Muhammad Ferjad and Kar, O\u{g}uzhan Fatih and Bachmann, Roman and Atanov, Andrei and Tombari, Federico and Zamir, Amir},
    journal={arXiv preprint},
    year={2026},
}
```

## Acknowledgements

Our code is based on [4M](https://github.com/apple/ml-4m) (multimodal pretraining framework) and [VidTok](https://github.com/microsoft/VidTok) (video tokenizers). We thank the authors for releasing their code. If you use our model and code, please consider citing these works as well.
