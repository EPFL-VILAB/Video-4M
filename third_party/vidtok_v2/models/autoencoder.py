import re
from abc import abstractmethod
from contextlib import contextmanager
from typing import Any, Dict, Tuple, Union
from omegaconf import ListConfig
from packaging import version

import torch
import lightning.pytorch as pl

from safetensors.torch import load_file as load_safetensors
from vidtok_v2.modules.ema import LitEma
from vidtok_v2.modules.util import (default, get_obj_from_str,
                                 instantiate_from_config, print0)
from vidtok_v2.modules.regularizers import pack_one, unpack_one, rearrange

import torchvision.transforms as T
from transformers import AutoModel, SegformerForSemanticSegmentation
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', '..'))

import fourm.utils.clip as clip

class AbstractAutoencoder(pl.LightningModule):
    """
    This is the base class for all autoencoders
    """

    def __init__(
        self,
        ema_decay: Union[None, float] = None,
        monitor: Union[None, str] = None,
        mode: Union[None, str] = None,
        input_key: str = "jpg",
    ):
        super().__init__()

        self.input_key = input_key
        self.use_ema = ema_decay is not None
        self.ema_decay = ema_decay
        if monitor is not None:
            self.monitor = monitor
        if mode is not None:
            self.mode = mode

        if version.parse(torch.__version__) >= version.parse("2.0.0"):
            self.automatic_optimization = False      
        

    @abstractmethod
    def init_from_ckpt(self, path: str, ignore_keys: Union[Tuple, list, ListConfig] = tuple(), verbose: bool = True) -> None:
        raise NotImplementedError()

    @abstractmethod
    def get_input(self, batch) -> Any:
        raise NotImplementedError()

    def on_train_batch_end(self, *args, **kwargs):
        # for EMA computation
        if self.use_ema:
            self.model_ema(self)

    @contextmanager
    def ema_scope(self, context=None):
        if self.use_ema:
            self.model_ema.store(self.parameters())
            self.model_ema.copy_to(self)
            if context is not None:
                print0(
                    f"[bold magenta]\[vidtok_v2.models.autoencoder][AbstractAutoencoder][/bold magenta] {context}: Switched to EMA weights"
                )
        try:
            yield None
        finally:
            if self.use_ema:
                self.model_ema.restore(self.parameters())
                if context is not None:
                    print0(
                        f"[bold magenta]\[vidtok_v2.models.autoencoder][AbstractAutoencoder][/bold magenta] {context}: Restored training weights"
                    )

    @abstractmethod
    def encode(self, *args, **kwargs) -> torch.Tensor:
        raise NotImplementedError(
            "[bold magenta]\[vidtok_v2.models.autoencoder][AbstractAutoencoder][/bold magenta] encode()-method of abstract base class called"
        )

    @abstractmethod
    def decode(self, *args, **kwargs) -> torch.Tensor:
        raise NotImplementedError(
            "[bold magenta]\[vidtok_v2.models.autoencoder][AbstractAutoencoder][/bold magenta] decode()-method of abstract base class called"
        )

    def instantiate_optimizer_from_config(self, params, lr, cfg):
        print0(
            f"[bold magenta]\[vidtok_v2.models.autoencoder][AbstractAutoencoder][/bold magenta] loading >>> {cfg['target']} <<< optimizer from config"
        )
        return get_obj_from_str(cfg["target"])(params, lr=lr, **cfg.get("params", dict()))

    @abstractmethod
    def configure_optimizers(self) -> Any:
        raise NotImplementedError()


class AutoencodingEngine(AbstractAutoencoder):
    """
    Base class for all video tokenizers that we train
    """

    def __init__(
        self,
        *args,
        encoder_config: Dict,
        decoder_config: Dict,
        loss_config: Dict,
        regularizer_config: Dict,
        optimizer_config: Union[Dict, None] = None,
        lr_g_factor: float = 1.0,
        compile_model: bool = False,
        feature_extractor_type = None,
        normalize: bool = False,
        **kwargs,
    ):
        ckpt_path = kwargs.pop("ckpt_path", None)
        ignore_keys = kwargs.pop("ignore_keys", ())
        verbose = kwargs.pop("verbose", True)
        super().__init__(*args, **kwargs)

        compile = (
            torch.compile
            if (version.parse(torch.__version__) >= version.parse("2.0.0")) and compile_model
            else lambda x: x
        )

        self.encoder = compile(instantiate_from_config(encoder_config))
        self.decoder = compile(instantiate_from_config(decoder_config))
        self.loss = instantiate_from_config(loss_config)
        self.regularization = instantiate_from_config(regularizer_config)
        self.optimizer_config = default(optimizer_config, {"target": "torch.optim.Adam"})
        self.lr_g_factor = lr_g_factor
        self.is_causal = self.encoder.is_causal

        # self.use_tiling = False
        # self.use_overlap = False
        # try:
        #     self.t_chunk_enc = 8
        # except AttributeError as e:
        #     print(e)
        # try:
        #     self.encoder.t_chunk = 8
        # except AttributeError as e:
        #     print(e)
        # try:
        #     self.decoder.t_chunk = 8
        # except AttributeError as e:
        #     print(e)
        # try:
        #     self.decoder.t_chunk = 8
        # except AttributeError as e:
        #     print(e)

        if self.use_ema:
            self.model_ema = LitEma(self, decay=self.ema_decay)
            print0(
                f"[bold magenta]\[vidtok_v2.models.autoencoder][AutoencodingEngine][/bold magenta] Keeping EMAs of {len(list(self.model_ema.buffers()))}."
            )
        
        print0(
            f"[bold magenta]\[vidtok_v2.models.autoencoder][AutoencodingEngine][/bold magenta] Use ckpt_path: {ckpt_path}"
        )
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys, verbose=verbose)

        self.normalize = normalize
        self.use_features = feature_extractor_type
        # # Setup cache before loading models
        # self.setup_cache()

        if self.use_features == "CLIP-B16":              
            self.feature_extractor = self.load_clip_model()
            self.feature_extractor = self.feature_extractor.visual
            self.feature_extractor = self.feature_extractor.float().eval()
            self.feature_input_size = 224

            self.final_transforms = T.Normalize(
                    mean=[0.48145466, 0.4578275, 0.40821073], # CLIP normalization stats
                    std=[0.26862954, 0.26130258, 0.27577711]
                )

        elif self.use_features and self.use_features != "DINOv3" and "DINO" in self.use_features:
            self.feature_extractor = self.load_dino_model()
            self.feature_extractor = self.feature_extractor.to(self.device)
            self.feature_extractor = self.feature_extractor.float().eval()
            self.feature_input_size = 224

            self.final_transforms = T.Normalize(
                    mean=[0.485, 0.456, 0.406], # DINOv2 normalization stats
                    std=[0.229, 0.224, 0.225]
                )

        elif self.use_features == "DINOv3":
            ckpt = "facebook/dinov3-vit7b16-pretrain-lvd1689m"
            self.feature_extractor = AutoModel.from_pretrained(ckpt).to(self.device)
            self.feature_extractor = self.feature_extractor.float().eval()
            self.feature_input_size = 224

            self.final_transforms = T.Normalize(
                    mean=[0.485, 0.456, 0.406], # DINOv2 normalization stats
                    std=[0.229, 0.224, 0.225]
                ) 
        
        elif self.use_features == "siglip2":
            ckpt = "google/siglip2-base-patch16-224"
            self.feature_extractor = AutoModel.from_pretrained(ckpt).to(self.device)
            self.feature_extractor = self.feature_extractor.float().eval()
            self.feature_input_size = 224

            self.final_transforms = T.Normalize(
                    mean=[0.5, 0.5, 0.5], # siglip normalization stats
                    std=[0.5, 0.5, 0.5]
                )            

        elif self.use_features == "vjepa2":
            hf_repo = "facebook/vjepa2-vitl-fpc64-256"
            
            self.feature_extractor = AutoModel.from_pretrained(hf_repo).to(self.device)
            self.feature_extractor = self.feature_extractor.float().eval()
            self.feature_input_size = 224

            self.final_transforms = T.Normalize(
                    mean=[0.485, 0.456, 0.406], # vjepa2 normalization stats
                    std=[0.229, 0.224, 0.225]
                )            
 
        elif self.use_features == "segformer":
            #self.feature_extractor = SegformerForSemanticSegmentation.from_pretrained("nvidia/mit-b5")
            self.feature_extractor = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b5-finetuned-ade-640-640")
            self.feature_extractor = self.feature_extractor.eval()
            self.feature_input_size = 224
            
            # no transforms
            self.final_transforms = lambda x: x

        if self.use_features:
            for param in self.feature_extractor.parameters():
                param.requires_grad = False       

    def extract_gsam_features(self, x, norm=True):
        B, C, t, H, W = x.shape

        batch_features = []
        
        with torch.no_grad():
            x = x.float().to(self.device)
            for b in range(B):
                # Process one video at a time
                video = x[b].permute(1, 0, 2, 3) # [T, C, H, W]
                
                # Apply transforms
                video = self.final_transforms(video)
                
                features = self.feature_extractor(pixel_values=video)
                #print(f"features: {features}")
                logits = features.logits  # [T, num_classes, H/4, W/4]
                #print(f"logits: {logits.shape}")
                # first_frame = video[0].unsqueeze(0)
                # print(f"one frame: {self.feature_extractor(pixel_values=first_frame).logits.shape}")
                segmap = torch.argmax(logits, dim=1).float()  # [H/4, W/4]
                #print(f"segmap: {segmap.shape}")
                
                batch_features.append(segmap)
        
        batch_features = torch.stack(batch_features, dim=0) # [B, T, H, W]
        batch_features = batch_features.unsqueeze(1) # [B, 1, T, H, W]

        if norm:
            batch_features = self.normalize_min_max(batch_features)
        
        return batch_features

    def setup_cache(self):
        """Setup model cache directories"""
        torch_cache = os.path.join(self.model_cache_dir, "torch")
        os.environ['TORCH_HOME'] = torch_cache
        if hasattr(torch.hub, 'set_dir'):
            torch.hub.set_dir(os.path.join(torch_cache, "hub"))
    
    def load_clip_model(self):
        feature_extractor, _ = clip.load("ViT-B/16", device=self.device, jit=False)
        return feature_extractor
    
    def load_dino_model(self):
        return torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')                                

    def init_from_ckpt(self, path: str, ignore_keys: Union[Tuple, list, ListConfig] = tuple(), verbose: bool = True) -> None:
        if path.endswith("ckpt"):
            ckpt = torch.load(path, map_location="cpu")
            weights = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
        elif path.endswith("safetensors"):
            weights = load_safetensors(path)
        else:
            raise NotImplementedError(f"Unknown checkpoint: {path}")

        keys = list(weights.keys())
        for k in keys:
            for ik in ignore_keys:
                if re.match(ik, k):
                    print0(
                        f"[bold magenta]\[vidtok_v2.models.autoencoder][AutoencodingEngine][/bold magenta] Deleting key {k} from state_dict."
                    )
                    del weights[k]

        missing, unexpected = self.load_state_dict(weights, strict=False)
        print0(
            f"[bold magenta]\[vidtok_v2.models.autoencoder][AutoencodingEngine][/bold magenta] Restored from {path} with {len(missing)} missing and {len(unexpected)} unexpected keys"
        )
        if verbose:
            if len(missing) > 0:
                print0(
                    f"[bold magenta]\[vidtok_v2.models.autoencoder][AutoencodingEngine][/bold magenta] Missing Keys: {missing}"
                )
            if len(unexpected) > 0:
                print0(
                    f"[bold magenta]\[vidtok_v2.models.autoencoder][AutoencodingEngine][/bold magenta] Unexpected Keys: {unexpected}"
                )

    def get_input(self, batch: Dict) -> torch.Tensor: # changed
        out = batch[self.input_key]
        if self.use_features == "CLIP-B16":
            return self.extract_clip_features(out, norm=self.normalize)
        elif self.use_features == "DINOv2-B14":
            return self.extract_dino_features(out, global_features=False, norm=self.normalize)
        elif self.use_features == "DINOv2-B14-global":
            return self.extract_dino_features(out, global_features=True, norm=self.normalize)   
        elif self.use_features == "siglip2":
            return self.extract_siglip_features(out, norm=self.normalize)
        elif self.use_features == "vjepa2":
            return self.extract_vjepa_features(out, norm=self.normalize)
        elif self.use_features == "segformer":
            return self.extract_segformer_features(out, norm=self.normalize)
        return out

    def get_input_nobatch(self, out) -> torch.Tensor:
        if self.use_features == "CLIP-B16":
            return self.extract_clip_features(out, norm=self.normalize)
        elif self.use_features == "DINOv2-B14":
            return self.extract_dino_features(out, global_features=False, norm=self.normalize)
        elif self.use_features == "DINOv2-B14-global":
            return self.extract_dino_features(out, global_features=True, norm=self.normalize)   
        elif self.use_features == "siglip2":
            return self.extract_siglip_features(out, norm=self.normalize)
        elif self.use_features == "vjepa2":
            return self.extract_vjepa_features(out, norm=self.normalize)
        elif self.use_features == "segformer":
            return self.extract_segformer_features(out, norm=self.normalize)
        return out

    def get_autoencoder_params(self) -> list:
        params = (
            list(filter(lambda p: p.requires_grad, self.encoder.parameters()))
            + list(filter(lambda p: p.requires_grad, self.decoder.parameters()))
            + list(self.regularization.get_trainable_parameters())
            + list(self.loss.get_trainable_autoencoder_parameters())
        )
        return params

    def get_discriminator_params(self) -> list:
        params = list(self.loss.get_trainable_parameters())
        return params

    def get_last_layer(self):
        return self.decoder.get_last_layer()

    def encode(self, x: Any, return_reg_log: bool = False, extract_features = False) -> Any:
        if extract_features:
            x = self.get_input_nobatch(x)

        original_len = x.shape[2]
        z = self.encoder(x)
        z, reg_log = self.regularization(z, n_steps=self.global_step // 2)

        if return_reg_log:
            reg_log['original_len'] = original_len
            if hasattr(self.encoder, 'padding_applied'):
                reg_log['padding_applied'] = self.encoder.padding_applied
            return z, reg_log
        return z
    
    def indices_to_latent(self, token_indices: torch.Tensor) -> torch.Tensor:
        token_indices = rearrange(token_indices, "... -> ... 1")
        token_indices, ps = pack_one(token_indices, "b * d")
        codes = self.regularization.indices_to_codes(token_indices)
        codes = rearrange(codes, "b d n c -> b n (c d)")
        z = self.regularization.project_out(codes)
        z = unpack_one(z, ps, "b * d")
        z = rearrange(z, "b ... d -> b d ...")
        return z

    def decode(self, z: Any, decode_from_indices: bool = False, original_len=None, padding_applied=None) -> torch.Tensor:
        if decode_from_indices:
            z = self.indices_to_latent(z)

        x_recon = self.decoder(z)
        
        # Handle padding removal based on what was actually applied
        if hasattr(self.decoder, 'time_downsample_factor') and padding_applied is not None and padding_applied > 0:
            x_recon = x_recon[:, :, padding_applied:, :, :]
        
        # Ensure output matches original input length
        if original_len is not None and x_recon.shape[2] != original_len:
            x_recon = x_recon[:, :, :original_len, :, :]
            
        return x_recon

    def normalize_min_max(self, tensor):
        """Normalize each sample in batch independently to [-1,1]"""
        # tensor shape: [B, C, T, H, W] or [B, C, H, W]
        batch_size = tensor.shape[0]
        normalized = torch.zeros_like(tensor)
        
        for i in range(batch_size):
            sample = tensor[i]
            sample_min = sample.min()
            sample_max = sample.max()
            zero_one = (sample - sample_min) / (sample_max - sample_min + 1e-8)
            normalized[i] = zero_one * 2 - 1  # Scale to [-1, 1]
        
        return normalized

    def extract_clip_features(self, x, norm=False):
        B, C, t, H, W = x.shape
        batch_features = []
        
        with torch.no_grad():
            x = x.float().to(self.device)
            for b in range(B):
                # Process one video at a time
                video = x[b].permute(1, 0, 2, 3) # [T, C, H, W]
                
                # Apply transforms
                video = self.final_transforms(video)
                
                # Extract features
                _, C_new, H_new, W_new = video.shape
                P_H, P_W = self.feature_extractor.conv1.kernel_size
                N_H, N_W = H_new // P_H, W_new // P_W
                
                features = self.feature_extractor(video, return_final_tokens_no_cls=True)
                features = rearrange(features, 't (nh nw) d -> t d nh nw', nh=N_H, nw=N_W)
                features = features.permute(1, 0, 2, 3)  # [D, T, H, W]
                
                batch_features.append(features)
        
        # Stack to get [B, D, T, H, W]
        batch_features = torch.stack(batch_features, dim=0)

        if norm:
            batch_features = self.normalize_min_max(batch_features)
        
        return batch_features

    def extract_dino_features(self, x, norm=False, global_features=False):
        B, C, t, H, W = x.shape
        batch_features = []
        
        with torch.no_grad():
            x = x.float().to(self.device)
            for b in range(B):
                # Process one video at a time
                video = x[b].permute(1, 0, 2, 3) # [T, C, H, W]
                
                # Apply transforms
                video = self.final_transforms(video)
                
                # Extract features
                _, C_new, H_new, W_new = video.shape
                P_H, P_W = self.feature_extractor.patch_embed.proj.kernel_size
                N_H, N_W = H_new // P_H, W_new // P_W

                if global_features:
                    #print("global")
                    features = self.feature_extractor(video, is_training=True)['x_norm_clstoken']
                    features = features.unsqueeze(2).unsqueeze(2)

                else:
                    features = self.feature_extractor(video, is_training=True)['x_norm_patchtokens']
                    features = rearrange(features, 't (nh nw) d -> t d nh nw', nh=N_H, nw=N_W)

                features = features.permute(1, 0, 2, 3)  # [D, T, H, W]                
                batch_features.append(features)
        
        # Stack to get [B, D, T, H, W]
        batch_features = torch.stack(batch_features, dim=0)

        if norm:
            batch_features = self.normalize_min_max(batch_features)
        
        return batch_features

    def extract_dinov3_features(self, x, norm=False):
        B, C, t, H, W = x.shape
        batch_features = []
        
        with torch.no_grad():
            x = x.float().to(self.device)
            for b in range(B):
                # Process one video at a time
                video = x[b].permute(1, 0, 2, 3) # [T, C, H, W]
                
                # Apply transforms
                video = self.final_transforms(video)
                
                # Extract features using AutoModel interface
                _, C_new, H_new, W_new = video.shape
                P_H, P_W = 16, 16  # DINOv3 uses patch size 16
                N_H, N_W = H_new // P_H, W_new // P_W

                # # Use AutoImageProcessor for proper preprocessing
                # from transformers import AutoImageProcessor
                # processor = AutoImageProcessor.from_pretrained("facebook/dinov3-vit7b16-pretrain-lvd1689m")
                # inputs = processor(images=[video[i] for i in range(video.shape[0])], return_tensors="pt").to(self.device)
                
                # outputs = self.feature_extractor(**inputs)
                outputs = self.feature_extractor(inputs)
                
                # Use last_hidden_state for patch tokens
                last_hidden = outputs.last_hidden_state  # [T, num_patches+1, D]
                # Remove CLS token (first token)
                print(f"last_hidden.shape: {last_hidden.shape}")
                patch_tokens = last_hidden[:, 1:, :]  # [T, num_patches, D]
                print(f"patch_tokens.shape: {patch_tokens.shape}")
                features = rearrange(patch_tokens, 't (nh nw) d -> t d nh nw', nh=N_H, nw=N_W)

                features = features.permute(1, 0, 2, 3)  # [D, T, H, W]                
                batch_features.append(features)
                print(f"features.shape: {features.shape}")
        
        # Stack to get [B, D, T, H, W]
        batch_features = torch.stack(batch_features, dim=0)

        if norm:
            batch_features = self.normalize_min_max(batch_features)
        
        return batch_features

    def extract_siglip_features(self, x, norm=False):
        B, C, t, H, W = x.shape
        batch_features = []
        
        with torch.no_grad():
            x = x.float().to(self.device)
            for b in range(B):
                # Process one video at a time
                video = x[b].permute(1, 0, 2, 3) # [T, C, H, W]
                
                # Apply transforms
                video = self.final_transforms(video)
                
                # Extract features
                _, C_new, H_new, W_new = video.shape
                P_H, P_W = 16, 16
                N_H, N_W = H_new // P_H, W_new // P_W
                
                features = self.feature_extractor.vision_model(
                    pixel_values=video, output_hidden_states=True).last_hidden_state
                features = rearrange(features, 't (nh nw) d -> t d nh nw', nh=N_H, nw=N_W)            
                features = features.permute(1, 0, 2, 3)  # [D, T, H, W]
                
                batch_features.append(features)
        
        # Stack to get [B, D, T, H, W]
        batch_features = torch.stack(batch_features, dim=0)

        if norm:
            batch_features = self.normalize_min_max(batch_features)
        
        return batch_features

    def extract_vjepa_features(self, x, norm=False):
        B, C, t, H, W = x.shape
        P_H, P_W = 16, 16
        N_H, N_W = H // P_H, W // P_W
        
        with torch.no_grad():
            x = x.float().to(self.device) 

            batch_features = []
            for b in range(B):
                # Process one video at a time
                video = x[b].permute(1, 0, 2, 3) # [T, C, H, W]
                
                # Apply transforms
                video = self.final_transforms(video)
                
                batch_features.append(video)
        
            # Stack to get [B, T, C, H, W]
            batch_features = torch.stack(batch_features, dim=0)
            # print(batch_features.shape) # torch.Size([10, 17, 3, 224, 224])
            batch_features = self.feature_extractor(batch_features).last_hidden_state
            # print(batch_features.shape) # torch.Size([10, 1568, 1024])
            _, h_w_N_t, d = batch_features.shape
            N_t = h_w_N_t // (N_H * N_W)
            batch_features = batch_features.view(B, N_t, N_H, N_W, d).permute(0, 4, 1, 2, 3).contiguous() # [B, D, T, H, W]
            # print(batch_features.shape)

        if norm:
            batch_features = self.normalize_min_max(batch_features)

        return batch_features

    def extract_segformer_features(self, x, norm=False):
        B, C, t, H, W = x.shape

        batch_features = []
        
        with torch.no_grad():
            x = x.float().to(self.device)
            for b in range(B):
                # Process one video at a time
                video = x[b].permute(1, 0, 2, 3) # [T, C, H, W]
                
                # Apply transforms
                video = self.final_transforms(video)
                
                features = self.feature_extractor(pixel_values=video)
                #print(f"features: {features}")
                logits = features.logits  # [T, num_classes, H/4, W/4]
                #print(f"logits: {logits.shape}")
                # first_frame = video[0].unsqueeze(0)
                # print(f"one frame: {self.feature_extractor(pixel_values=first_frame).logits.shape}")
                segmap = torch.argmax(logits, dim=1).float()  # [H/4, W/4]
                #print(f"segmap: {segmap.shape}")
                
                batch_features.append(segmap)
        
        batch_features = torch.stack(batch_features, dim=0) # [B, T, H, W]
        batch_features = batch_features.unsqueeze(1) # [B, 1, T, H, W]

        if norm:
            batch_features = self.normalize_min_max(batch_features)
        
        return batch_features
        

    def forward(self, x: Any) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        original_len = x.shape[2]
        if self.encoder.fix_encoder:
            with torch.no_grad():
                z, reg_log = self.encode(x, return_reg_log=True)
        else:
            z, reg_log = self.encode(x, return_reg_log=True)

        dec = self.decode(z, original_len=reg_log.get('original_len', original_len),
                            padding_applied=reg_log.get('padding_applied', 0))
        
        return z, dec, reg_log

    def training_step(self, batch, batch_idx) -> Any:
        x = self.get_input(batch)

        if x.ndim == 4:
            x = x.unsqueeze(2)

        z, xrec, regularization_log = self(x)

        if x.ndim == 5 and xrec.ndim == 4:
            xrec = xrec.unsqueeze(2)

        opt_g, opt_d = self.optimizers()

        # autoencode loss
        self.toggle_optimizer(opt_g)
        aeloss, log_dict_ae = self.loss(
            regularization_log,
            x,
            xrec,
            0,
            self.global_step,
            last_layer=self.get_last_layer(),
            split="train",
        )
        opt_g.zero_grad()
        self.manual_backward(aeloss)

        # gradient clip
        torch.nn.utils.clip_grad_norm_(self.get_autoencoder_params(), 20.0)
        opt_g.step()
        self.untoggle_optimizer(opt_g)

        # Only train discriminator if weight > 0
        if self.loss.discriminator_weight > 0:
            # discriminator loss
            self.toggle_optimizer(opt_d)
            discloss, log_dict_disc = self.loss(
                regularization_log,
                x,
                xrec,
                1,
                self.global_step,
                last_layer=self.get_last_layer(),
                split="train",
            )
            opt_d.zero_grad()
            self.manual_backward(discloss)
            torch.nn.utils.clip_grad_norm_(self.get_discriminator_params(), 20.0)
            opt_d.step()
            self.untoggle_optimizer(opt_d)
        else:
            # Create dummy loss with proper gradients for logging
            discloss = torch.tensor(0.0, requires_grad=True)
            log_dict_disc = {
                "train/disc_loss": discloss,
                "train/logits_real": torch.tensor(0.0),
                "train/logits_fake": torch.tensor(0.0),
                "train/disc_factor": torch.tensor(0.0),
                "train/non_saturated_d_loss": torch.tensor(0.0)
            }

        # logging
        log_dict = {
            "train/aeloss": aeloss,
            "train/discloss": discloss,
        }
        log_dict.update(log_dict_ae)
        log_dict.update(log_dict_disc)

        self.log_dict(log_dict, prog_bar=True, logger=True, on_step=True, on_epoch=True)
        lr = opt_g.param_groups[0]["lr"]
        self.log(
            "lr_abs",
            lr,
            prog_bar=True,
            logger=True,
            on_step=True,
            on_epoch=False,
            sync_dist=True,
        )

    def validation_step(self, batch, batch_idx) -> Dict:
        log_dict = self._validation_step(batch, batch_idx)
        with self.ema_scope():
            log_dict_ema = self._validation_step(batch, batch_idx, postfix="_ema")
            log_dict.update(log_dict_ema)
        return log_dict

    def _validation_step(self, batch, batch_idx, postfix="") -> Dict:
        x = self.get_input(batch)

        if x.ndim == 4:
            x = x.unsqueeze(2)

        z, xrec, regularization_log = self(x)

        if x.ndim == 5 and xrec.ndim == 4:
            xrec = xrec.unsqueeze(2)

        aeloss, log_dict_ae = self.loss(
            regularization_log,
            x,
            xrec,
            0,
            self.global_step,
            last_layer=self.get_last_layer(),
            split="val" + postfix,
        )

        discloss, log_dict_disc = self.loss(
            regularization_log,
            x,
            xrec,
            1,
            self.global_step,
            last_layer=self.get_last_layer(),
            split="val" + postfix,
        )

        self.log(f"val{postfix}/rec_loss", log_dict_ae[f"val{postfix}/rec_loss"])
        log_dict_ae.update(log_dict_disc)
        self.log_dict(log_dict_ae)
        return log_dict_ae

    def configure_optimizers(self) -> Any:
        ae_params = self.get_autoencoder_params()
        disc_params = self.get_discriminator_params()

        opt_ae = self.instantiate_optimizer_from_config(
            ae_params,
            default(self.lr_g_factor, 1.0) * self.learning_rate,
            self.optimizer_config,
        )
        opt_disc = self.instantiate_optimizer_from_config(disc_params, self.learning_rate, self.optimizer_config)

        return [opt_ae, opt_disc], []

    @torch.no_grad()
    def log_images(self, batch: Dict) -> Dict:
        log = dict()
        x = self.get_input(batch)
        _, xrec, _ = self(x)
        log["inputs"] = x
        log["recs"] = xrec
        with self.ema_scope():
            _, xrec_ema, _ = self(x)
            log["recs_ema"] = xrec_ema
        return log

