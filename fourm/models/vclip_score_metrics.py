from typing import Dict, List, Literal, Optional

from einops import rearrange
from torchmetrics import Metric

import torch
import torch.nn.functional as F
from pathlib import Path
import numpy as np

class ViCLIPScore(Metric):
    """ViCLIP-based video-text similarity metric.
    Loads a ViCLIP-InternVid-10M-FLT model and performs video-text similarity scoring
    on 8 frame videos at (224, 224) resolution.

    Expects videos in [0,1] and of size (224, 224). We follow
    VBench's implementation:
    https://github.com/Vchitect/VBench/blob/master/vbench/overall_consistency.py

    Args:
        ckpt_path: Optional path to the model checkpoint. If not
            provided, weights will be downloaded from HuggingFace.
        normalize: Following torchmetrics convention, if normalize is True,
            assumes inputs are floats in [0,1], otherwise uint8 in [0, 255].
        temporal_stride: Stride to use when subsampling frames from the video.
        temporal_crop_mode: How to crop the input video temporally if
            num_frames is not equal to the model's expected input frame count.
        spatial_resize_mode: How to resize the input video height and width.
        model_device: Device to run the model on.
    """

    def __init__(
        self,
        ckpt_path: Optional[str] = None,
        normalize: bool = True,
        temporal_stride: int = 1,
        temporal_crop_mode: Literal["none", "first", "middle", "last"] = "none",
        spatial_resize_mode: Literal["none", "interpolate"] = "none",
        model_device: str = "cpu",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.normalize = normalize
        self.temporal_stride = temporal_stride
        self.temporal_crop_mode = temporal_crop_mode
        self.spatial_resize_mode = spatial_resize_mode
        self.model_device = model_device

        # Optionally load checkpoint directly from HuggingFace hub
        if ckpt_path is None:
            from huggingface_hub import hf_hub_download

            hf_path = "ViClip-InternVid-10M-FLT.pth"
            print(f"Downloading ViCLIP checkpoint from {hf_path} ...")
            ckpt_path = hf_hub_download(
                repo_id="OpenGVLab/VBench_Used_Models", filename=hf_path, repo_type="model"
            )
            print(f"Checkpoint downloaded to {ckpt_path}")

        from third_party.ViCLIP.simple_tokenizer import SimpleTokenizer
        from third_party.ViCLIP.viclip import ViCLIP

        self.tokenizer = SimpleTokenizer()
        self.viclip = ViCLIP(tokenizer=self.tokenizer, pretrain=ckpt_path, freeze_text=True)

        # Per-channel mean and std for normalization
        self.register_buffer(
            "mean", torch.tensor([0.48145466, 0.4578275, 0.40821073])[None, :, None, None, None]
        )
        self.register_buffer(
            "std", torch.tensor([0.26862954, 0.26130258, 0.27577711])[None, :, None, None, None]
        )

        # Keep track of total sample size and sum of CLIP scores across devices
        self.add_state("total", default=torch.tensor(0).long(), dist_reduce_fx="sum")
        self.add_state("sum_scores", default=torch.tensor(0).float(), dist_reduce_fx="sum")

        self.to(model_device)

    def prepare_video(self, x_video: torch.Tensor) -> torch.Tensor:
        # ViCLIP expects videos of shape (B, 3, 8, 224, 224)
        B, C, T, H, W = x_video.shape
        assert C == 3, "Input videos must have 3 channels (RGB)"

        # Temporal cropping
        x_video = x_video[:, :, :: self.temporal_stride, :, :]
        if T != 8:
            if self.temporal_crop_mode == "first":
                x_video = x_video[:, :, :8, :, :]
            elif self.temporal_crop_mode == "last":
                x_video = x_video[:, :, -8:, :, :]
            elif self.temporal_crop_mode == "middle":
                start = (T - 8) // 2
                x_video = x_video[:, :, start : start + 8, :, :]
            else:
                assert self.temporal_crop_mode == "none"
                assert T == 8

        # Spatial resizing
        if (H != 224) or (W != 224):
            if self.spatial_resize_mode == "interpolate":
                x_video = F.interpolate(
                    x_video, size=(8, 224, 224), mode="trilinear", align_corners=False
                )
            else:
                assert self.spatial_resize_mode == "none"
                assert (H, W) == (224, 224)

        # Following torchmetrics convention, if normalize is True, we assume inputs are floats [0,1].
        # Otherwise, we assume inputs are uint8 in [0, 255].
        if not self.normalize:
            x_video = x_video.float() / 255

        # Standardize video
        x_video = (x_video - self.mean) / self.std

        # Rearrange channel and temporal dimensions
        x_video = rearrange(x_video, "b c t h w -> b t c h w")

        return x_video

    @torch.no_grad()
    def update(self, x_video: torch.Tensor, captions: List[str]) -> None:
        # x_video: (B, C, T, H, W), captions: List[str] of length B
        x_video = x_video.to(self.model_device)

        # Optionally reshape/crop video and normalize
        x_video = self.prepare_video(x_video)

        # Get video and text features and compute cosine similarity
        feats_v = self.viclip.encode_vision(x_video, test=True)  # (B, D_ViCLIP)
        feats_t = self.viclip.encode_text(captions)  # (B, D_ViCLIP)
        sims = F.cosine_similarity(feats_v, feats_t, dim=-1)  # (B,)

        # Accumulate
        self.sum_scores += sims.sum()
        self.total += x_video.shape[0]

    def compute(self) -> torch.Tensor:
        return self.sum_scores / self.total


# Map to UMT checkpoints hosted on https://huggingface.co/OpenGVLab/UMT
UMT_L_KINETICS_CKPT_MAP = {
    (400, 8): "single_modality/l16_ptk710_ftk710_ftk400_f8_res224.pth",
    (400, 16): "single_modality/l16_ptk710_ftk710_ftk400_f16_res224.pth",
    (600, 8): "single_modality/l16_ptk710_ftk710_ftk600_f8_res224.pth",
    (600, 16): "single_modality/l16_ptk710_ftk710_ftk600_f16_res224.pth",
    (700, 16): "single_modality/l16_ptk710_ftk710_ftk700_f16_res224.pth",
    (710, 8): "single_modality/l16_ptk710_ftk710_f8_res224.pth",
}


class UMTKineticsClassifier(Metric):
    """Kinetics 400, 600, 700 and 710 classifier using UMT.
    Loads a finetuned UMT-L model and performs classification
    on either 8 or 16 video frames at (224, 224) resolution.

    Expects videos in [0,1] and of size (224, 224). We follow
    VBench's implementation:
    https://github.com/Vchitect/VBench/blob/master/vbench/human_action.py

    Note: UMT model checkpoints on HuggingFace are gated. Before
    attempting to load checkpoints via hf_hub_download, fill the
    form at https://huggingface.co/OpenGVLab/UMT and log in with
    the huggingface-cli.

    Args:
        num_classes: Number of classes for classification.
        num_frames: Number of frames to use for classification.
        ckpt_path: Optional path to the model checkpoint. If not
            provided, weights will be downloaded from HuggingFace.
            Note: The model is gated, so please fill out the form
            at https://huggingface.co/OpenGVLab/UMT and log in with
            the huggingface-cli.
        top_k: List of integers specifying the top-k accuracies to compute.
        normalize: Following torchmetrics convention, if normalize is True,
            assumes inputs are floats in [0,1], otherwise uint8 in [0, 255].
        temporal_crop_mode: How to crop the input video temporally if
            num_frames is not equal to the model's expected input frame count.
        spatial_resize_mode: How to resize the input video height and width.
        class_id_map_fname: Name of the .npy file defining the mapping
            from the given class indicies to the UMT's convention.
        model_device: Device to run the model on.
    """

    def __init__(
        self,
        num_classes: int = 600,
        num_frames: int = 16,
        ckpt_path: Optional[str] = None,
        top_k: List[int] = [1, 5],
        normalize: bool = True,
        temporal_crop_mode: Literal["none", "first", "middle", "last"] = "none",
        spatial_resize_mode: Literal["none", "interpolate"] = "none",
        class_id_map_fname: str = "kinetics_600_mmaction2_to_umt.npy",
        model_device: str = "cpu",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.num_frames = num_frames
        self.top_k = top_k
        self.normalize = normalize
        self.temporal_crop_mode = temporal_crop_mode
        self.spatial_resize_mode = spatial_resize_mode
        self.class_mapping_fname = class_id_map_fname
        self.model_device = model_device
        assert num_classes in [400, 600, 700, 710]
        assert num_frames in [8, 16]
        if class_id_map_fname:
            assert num_classes == 600, "Currently only supports mapping class IDs for Kinetics 600."
            PARENT_DIR = Path(__file__).resolve().parent.parent
            npy_path = PARENT_DIR / "class_names" / class_id_map_fname
            mmaction2_to_umt_map = np.load(npy_path, allow_pickle=False)
            self.register_buffer(
                "class_id_map", torch.tensor(mmaction2_to_umt_map, dtype=torch.long)
            )
        else:
            self.class_id_map = None

        from third_party.umt.modeling import vit_large_patch16_224

        self.model = vit_large_patch16_224(
            pretrained=False,
            num_classes=num_classes,
            all_frames=num_frames,
            tubelet_size=1,
            use_learnable_pos_emb=False,
            fc_drop_rate=0.0,
            drop_rate=0.0,
            drop_path_rate=0.2,
            attn_drop_rate=0.0,
            # drop_block_rate=None,
            use_checkpoint=False,
            checkpoint_num=16,
            use_mean_pooling=True,
            init_scale=0.001,
        )

        # Optionally load checkpoint directly from HuggingFace hub
        if ckpt_path is None:
            from huggingface_hub import hf_hub_download

            hf_path = UMT_L_KINETICS_CKPT_MAP[(num_classes, num_frames)]
            print(f"Downloading Kinetics UMT checkpoint from {hf_path} ...")
            ckpt_path = hf_hub_download(
                repo_id="OpenGVLab/UMT", filename=hf_path, repo_type="model"
            )
            print(f"Checkpoint downloaded to {ckpt_path}")

        # Load checkpoint and set eval mode
        self.model.load_state_dict(torch.load(ckpt_path, map_location="cpu"), strict=False)
        self.model.eval()

        # Per-channel mean and std for normalization
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None, None])

        # Keep track of total sample size and correct top-k predictions across devices
        self.add_state("total", default=torch.tensor(0).long(), dist_reduce_fx="sum")
        for k in self.top_k:
            self.add_state(
                f"correct_top_{k}",
                default=torch.tensor(0).long(),
                dist_reduce_fx="sum",
            )

        self.to(model_device)

    def prepare_video(self, x_video: torch.Tensor) -> torch.Tensor:
        B, C, T, H, W = x_video.shape
        assert C == 3, "Input videos must have 3 channels (RGB)"

        # Temporal cropping
        if T != self.num_frames:
            if self.temporal_crop_mode == "first":
                x_video = x_video[:, :, : self.num_frames, :, :]
            elif self.temporal_crop_mode == "last":
                x_video = x_video[:, :, -self.num_frames :, :, :]
            elif self.temporal_crop_mode == "middle":
                start = (T - self.num_frames) // 2
                x_video = x_video[:, :, start : start + self.num_frames, :, :]
            else:
                assert self.temporal_crop_mode == "none"
                assert T == self.num_frames

        # Spatial resizing
        if (H != 224) or (W != 224):
            if self.spatial_resize_mode == "interpolate":
                x_video = F.interpolate(
                    x_video, size=(self.num_frames, 224, 224), mode="trilinear", align_corners=False
                )
            else:
                assert self.spatial_resize_mode == "none"
                assert (H, W) == (224, 224)

        # Following torchmetrics convention, if normalize is True, we assume inputs are floats [0,1].
        # Otherwise, we assume inputs are uint8 in [0, 255].
        if not self.normalize:
            x_video = x_video.float() / 255

        # Standardize video
        x_video = (x_video - self.mean) / self.std

        return x_video

    @torch.no_grad()
    def update(self, x_video: torch.Tensor, target_cls: torch.LongTensor) -> None:
        # x_video: (B, C, T, H, W), target_cls: (B,)
        x_video, target_cls = x_video.to(self.model_device), target_cls.to(self.model_device)

        # Optionally map mmaction2 K600 class indices to UMT indices
        if self.class_id_map is not None:
            target_cls = self.class_id_map[target_cls]

        # Optionally reshape/crop video and normalize
        x_video = self.prepare_video(x_video)

        # Forward pass through UMT classifier. Outputs: (B, num_classes)
        preds = self.model(x_video)

        # Compute correct top-k predictions and update buffers
        for k in self.top_k:
            correct_k = (preds.topk(k, dim=1).indices == target_cls.unsqueeze(1)).sum()
            state_name = f"correct_top_{k}"
            state_tensor = getattr(self, state_name)
            setattr(self, state_name, state_tensor + correct_k.to(state_tensor.device))
        self.total += x_video.shape[0]

    def compute(self) -> Dict[int, torch.Tensor]:
        return {k: getattr(self, f"correct_top_{k}").float() / self.total for k in self.top_k}


