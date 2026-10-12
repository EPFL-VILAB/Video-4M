# Copyright 2024 EPFL and Apple Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from functools import partial

import fourm.utils.data_constants as data_constants
from fourm.data.modality_transforms import (CaptionTransform, DepthTransform,
                                            MaskTransform, HumanPoseTransform,
                                            NormalTransform, RGBTransform,
                                            SemsegTransform, TokTransform,
                                            CaptionEmbTransform, MetadataTransform,
                                            VideoHumanPoseTransform, ColorPaletteTransform,
                                            SAMInstanceTokTransform, SAMInstanceTransform, JEPA_Video_Transform,
                                            TranscriptionTransform, VideoDetectionTransform)
from fourm.models.decoder_embeddings import (ImageTokenDecoderEmbedding,
                                   SequenceDecoderEmbedding, VideoTokenDecoderEmbedding,
                                             ClassConditionalDecoderEmbedding, LongSequenceDecoderEmbedding)
from fourm.models.encoder_embeddings import (ImageEncoderEmbedding,
                                   ImageTokenEncoderEmbedding,
                                   SequenceEncoderEmbedding, LongSequenceEncoderEmbedding,
                                   SequenceEmbEncoderEmbedding, VideoEncoderEmbedding, VideoTokenEncoderEmbedding,
                                              ClassConditionalEncoderEmbedding)
from fourm.utils import generate_uint15_hash

MODALITY_INFO = {
    'video_rgb@224': {
        'input_size': 224,
        'patch_size': 16,
        'encoder_embedding': partial(VideoEncoderEmbedding, num_channels=3),
        'decoder_embedding': None,
        'min_tokens': 0,
        'max_tokens': None,  # Will be set to 64
        'type': 'img',
        'num_channels': 3,
        'id': generate_uint15_hash('video_rgb@128'),
        'path': 'rgb',
    },
    'class_condition': {
        'vocab_size': 600,  # hardcoded to 600 kinetic classes
        'encoder_embedding': partial(ClassConditionalEncoderEmbedding, vocab_size=600, max_length=1, padding_idx=0),
        'decoder_embedding': partial(ClassConditionalDecoderEmbedding, vocab_size=600, max_length=1, padding_idx=0),
        'min_tokens': 0,
        'max_tokens': 1,
        'type': 'img',   # it is not autoregressive.
        'id': generate_uint15_hash('class_condition'),
    },
    'caption': {
        'vocab_size': 32_321,
        'encoder_embedding': partial(SequenceEncoderEmbedding, vocab_size=32_321, max_length=256, padding_idx=0, sincos_pos_emb=False),
        'decoder_embedding': partial(SequenceDecoderEmbedding, vocab_size=32_321, max_length=256, padding_idx=0, sincos_pos_emb=False),
        'min_tokens': 0,
        'max_tokens': 256,
        'type': 'seq',
        'id': generate_uint15_hash('caption'),
    },
    'transcription': {
        'vocab_size': 32_321,
        'encoder_embedding': partial(SequenceEncoderEmbedding, vocab_size=32_321, max_length=450, padding_idx=0, sincos_pos_emb=False),  # need to check actual size of a typical transcription, so that max_length is set accordingly.
        'decoder_embedding': partial(SequenceDecoderEmbedding, vocab_size=32_321, max_length=450, padding_idx=0, sincos_pos_emb=False),
        'min_tokens': 0,
        'max_tokens': 450,
        'type': 'seq',
        'id': generate_uint15_hash('transcription'),
    },
    'det': { 
        'vocab_size': 32_321,
        'encoder_embedding': partial(SequenceEncoderEmbedding, vocab_size=32_321, max_length=750, padding_idx=0, sincos_pos_emb=False),
        'decoder_embedding': partial(SequenceDecoderEmbedding, vocab_size=32_321, max_length=750, padding_idx=0, sincos_pos_emb=False),
        'min_tokens': 0,
        'max_tokens': 750,
        'type': 'seq',
        'id': generate_uint15_hash('det'),
    },
    'tok_video_rgb@128': {
        'input_size': 128,
        'patch_size': 8,
        'vocab_size': 32768,
        'encoder_embedding': partial(VideoTokenEncoderEmbedding, vocab_size=32768),
        'decoder_embedding': partial(VideoTokenDecoderEmbedding, vocab_size=32768),
        'min_tokens': 0,
        'max_tokens': None,  # Will be set to 64 (8x8)
        'type': 'img',
        'id': generate_uint15_hash('tok_video_rgb@128'),
        'pretokenized': True,
    },
    'tok_video_depth@128': {
        'input_size': 128,
        'patch_size': 8,
        'vocab_size': 32768,
        'encoder_embedding': partial(VideoTokenEncoderEmbedding, vocab_size=32768),
        'decoder_embedding': partial(VideoTokenDecoderEmbedding, vocab_size=32768),
        'min_tokens': 0,
        'max_tokens': None,  # Will be set to 64 (8x8)
        'type': 'img',
        'id': generate_uint15_hash('tok_video_depth@128'),
        'pretokenized': True,
    },
    'tok_video_opticalflow@128': {
        'input_size': 128,
        'patch_size': 8,
        'vocab_size': 32768,
        'encoder_embedding': partial(VideoTokenEncoderEmbedding, vocab_size=32768),
        'decoder_embedding': partial(VideoTokenDecoderEmbedding, vocab_size=32768),
        'min_tokens': 0,
        'max_tokens': None,  # Will be set to 64 (8x8)
        'type': 'img',
        'id': generate_uint15_hash('tok_video_opticalflow@128'),
        'pretokenized': True,
    },
    'tok_video_normal@128': {
        'input_size': 128,
        'patch_size': 8,
        'vocab_size': 32768,
        'encoder_embedding': partial(VideoTokenEncoderEmbedding, vocab_size=32768),
        'decoder_embedding': partial(VideoTokenDecoderEmbedding, vocab_size=32768),
        'min_tokens': 0,
        'max_tokens': None,  # Will be set to 64 (8x8)
        'type': 'img',
        'id': generate_uint15_hash('tok_video_normal@128'),
        'pretokenized': True,
    },
    'tok_video_siglipv2@224': {
        'input_size': 224,
        'patch_size': 16,
        'vocab_size': 16_807,
        'encoder_embedding': partial(VideoTokenEncoderEmbedding, vocab_size=16_807, image_size=224, patch_size=16, modality_name="tok_video_siglipv2"),
        'decoder_embedding': partial(VideoTokenDecoderEmbedding, vocab_size=16_807, image_size=224, patch_size=16, modality_name="tok_video_siglipv2"),
        'min_tokens': 0,
        'max_tokens': None,  # Will be set to 196
        'type': 'img',
        'id': generate_uint15_hash('tok_video_siglipv2@224'),
        'pretokenized': True,
    },
    'qwenvl_caption': {
        'encoder_embedding': partial(SequenceEmbEncoderEmbedding, max_length=150, padding_idx=0, sincos_pos_emb=False),
        'decoder_embedding': None,
        'min_tokens': 0,
        'max_tokens': 150, # based on our dataset statistics
        'type': 'seq_emb',
        'id': generate_uint15_hash('qwenvl_caption'),
    },
    'metadata': {
        'vocab_size': 32_321,
        'encoder_embedding': partial(SequenceEncoderEmbedding, vocab_size=32_321, max_length=40, padding_idx=0, sincos_pos_emb=True),
        'decoder_embedding': partial(SequenceDecoderEmbedding, vocab_size=32_321, max_length=40, padding_idx=0, sincos_pos_emb=True),
        'min_tokens': 0,
        'max_tokens': 40, # At most 2x19=38 for 19 metadata types, +1 for EOS, +1 for sentinel
        'type': 'seq',
        'id': generate_uint15_hash('metadata'),
        'shared_vocab': ['caption'],
        'path': 'metadata',
    },
    'human_poses': { 
        'vocab_size': 32_321,
        # 'encoder_embedding': partial(LongSequenceEncoderEmbedding, vocab_size=32_321, max_spatial_positions=400, padding_idx=0, sincos_pos_emb=False),
        # 'decoder_embedding': partial(LongSequenceDecoderEmbedding, vocab_size=32_321, max_spatial_positions=400, padding_idx=0, sincos_pos_emb=False),
        'encoder_embedding': partial(SequenceEncoderEmbedding, vocab_size=32_321, max_length=4675, padding_idx=0, sincos_pos_emb=False),
        'decoder_embedding': partial(SequenceDecoderEmbedding, vocab_size=32_321, max_length=4675, padding_idx=0, sincos_pos_emb=False),
        'min_tokens': 0,
        'max_tokens': 4675, # 17 (temporal) *7*39+1 EOS+1 S_1#263, #261 in one of the models, or 263 to have EOS #261+1+1 #238, (now temporal dimension is present too)
        'type': 'seq',
        'num_channels': 207, # for tokenization training, only the pose part is needed
        'id': generate_uint15_hash('human_poses'),
        'shared_vocab': ['caption'],
    },
    'color_palette_video': {
        'vocab_size': 32_321,
        'encoder_embedding': partial(SequenceEncoderEmbedding, vocab_size=32_321, max_length=23, padding_idx=0,
                                     sincos_pos_emb=True),
        'decoder_embedding': partial(SequenceDecoderEmbedding, vocab_size=32_321, max_length=23, padding_idx=0,
                                     sincos_pos_emb=True),
        'min_tokens': 0,
        'max_tokens': 391,  # (23*17 for all video frames) 7x3=21 for 7 colors, +1 for EOS, +1 for sentinel
        'type': 'seq',
        'id': generate_uint15_hash('color_palette_video'),
        'shared_vocab': ['caption'],
        'path': 'color_palette',
    },
    'tok_video_dinov2@224': {
        'input_size': 224,
        'patch_size': 14,
        'vocab_size': 16_807,
        'encoder_embedding': partial(VideoTokenEncoderEmbedding, vocab_size=16_807, image_size=224, patch_size=14, modality_name="tok_video_dinov2"),
        'decoder_embedding': partial(VideoTokenDecoderEmbedding, vocab_size=16_807, image_size=224, patch_size=14, modality_name="tok_video_dinov2"),
        'min_tokens': 0,
        'max_tokens': None,  # Will be set to 256
        'type': 'img',
        'id': generate_uint15_hash('tok_video_dinov2@224'),
        'pretokenized': True,
    },
    'tok_video_vjepa@256': {
        'input_size': 256,
        'patch_size': 16,
        'vocab_size': 16_807,
        'encoder_embedding': partial(VideoTokenEncoderEmbedding, vocab_size=16_807, image_size=256, patch_size=16, modality_name="tok_video_vjepa", temporal_t=4),
        'decoder_embedding': partial(VideoTokenDecoderEmbedding, vocab_size=16_807, image_size=256, patch_size=16, modality_name="tok_video_vjepa", temporal_t=4),
        'min_tokens': 0,
        'max_tokens': None,  # Will be set to 256
        'type': 'img',
        'id': generate_uint15_hash('tok_video_vjepa@256'),
        'pretokenized': True,
    },
}

# Note: @res suffix is ignored for modality transforms
MODALITY_TRANSFORMS = {
    # 4M-7 modalities
    'rgb': RGBTransform(imagenet_default_mean_and_std=True),
    # Lets use the VJEPA video transforms for advanced transforms options
    'video_rgb': JEPA_Video_Transform(),
    'caption': CaptionTransform(aligned_captions=True),
    'class_condition': CaptionTransform(aligned_captions=True),
    'transcription': TranscriptionTransform(aligned_captions=True),
    'det': VideoDetectionTransform(det_threshold=0.2, det_max_instances=None, bbox_order='dist_to_orig', coord_bins=1000, min_visibility=0.0),  # lets reduce the detection threshold for now...
    'tok_video_rgb': TokTransform(),
    'tok_video_depth': TokTransform(),
    'tok_video_normal': TokTransform(),
    'tok_video_opticalflow': TokTransform(),
    'tok_video_vjepa': TokTransform(),
    'tok_video_dinov2': TokTransform(),
    'tok_video_siglipv2': TokTransform(),
    'qwenvl_caption': CaptionEmbTransform(),
    'metadata': MetadataTransform(special_vmin=0, special_vmax=999, shuffle=True, random_trunc=False, return_chunks=True),
    'human_poses': VideoHumanPoseTransform(coord_bins=1000),
    'color_palette': ColorPaletteTransform(coord_bins=1000),
}

MODALITY_TRANSFORMS_DIVAE = {
    'video': RGBTransform(imagenet_default_mean_and_std=False),
    'rgb': RGBTransform(imagenet_default_mean_and_std=False),
    'depth': DepthTransform(standardize_depth=True),
    'normal': NormalTransform(standardize_surface_normals=False),
    'mask_valid': MaskTransform(mask_pool_size=1),
    'semseg_coco': SemsegTransform(shift_idx_by_one=True),
    'canny_edge': RGBTransform(imagenet_default_mean_and_std=False),
    'human_poses': HumanPoseTransform(coord_bins=1000, only_pose=True),
    'sam_mask': SAMInstanceTransform(mask_size=64, max_instance_n=1),
}

