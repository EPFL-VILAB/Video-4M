import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from einops import rearrange
from decord import VideoReader, cpu
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from dataset_visualization.helper_functions import merge_tokens_with_frames_no_eos
from dataset_visualization.helper_functions import merge_tokens_with_frames
from fourm.models.generate import init_empty_target_modality
from fourm.data.modality_info import MODALITY_INFO
from dataset_visualization.helper_functions import (
    merge_detection_tokens_with_sentinel_tokens,
    transform_tensor_with_markers,
    create_frame_ids
)

class MultimodalVideoDataset(Dataset):
    """Dataset for loading multimodal video data"""

    def __init__(
            self,
            video_paths: List[str],
            cond_domains: List[str],
            target_domains: List[str],
            partial_conditioning_tokens: List[Optional[int]],
            should_complete_partial_conditioned_modalities: bool,
            partial_conditioning: bool,
            text_tokenizer,
            detection_transforms,
            modality_info: Dict,
            label_map_path: str,
            special_tokens_det_names: List[str],
            special_tokens_transcription_names: List[str],
            mask_special_tokens: bool,
            device: str = 'cuda',
    ):
        self.video_paths = video_paths
        self.cond_domains = cond_domains
        self.target_domains = target_domains
        self.partial_conditioning_tokens = partial_conditioning_tokens
        self.should_complete_partial_conditioned_modalities = should_complete_partial_conditioned_modalities
        self.partial_conditioning = partial_conditioning
        self.text_tokenizer = text_tokenizer
        self.detection_transforms = detection_transforms
        self.modality_info = modality_info
        self.label_map_path = label_map_path
        self.special_tokens_det_names = special_tokens_det_names
        self.special_tokens_transcription_names = special_tokens_transcription_names
        self.mask_special_tokens = mask_special_tokens
        self.device = device
        self.eos_id = text_tokenizer.token_to_id("[EOS]")
        self.raw_image_transform =  T.Compose([
                T.Resize((128, 128), antialias=True),
                T.Normalize(mean=[0.5] * 3, std=[0.5] * 3)
            ])

    def __len__(self):
        return len(self.video_paths)

    def __getitem__(self, idx: int) -> Tuple[Dict, Dict, str]:
        """
        Returns:
            gt_dict: Dictionary containing all GT modalities
            batched_sample: Dictionary ready for model input
            video_name: Base video name for saving
        """
        full_file_name = self.video_paths[idx]
        base_video_name = full_file_name.split("/")[-1].split(".")[0]
        # crop_idx = idx % 7  # Simple modulo approach
        crop_idx = 0 # TODO: need to make adaptive
        # Initialize dictionaries
        gt_dict = {}

        # Load GT tokens for all modalities

        # Load token-based modalities
        if 'tok_video_rgb@128' in self.cond_domains + self.target_domains:
            gt_dict['tok_video_rgb@128'] = np.load(full_file_name)[crop_idx]

        if 'tok_video_normal@128' in self.cond_domains + self.target_domains:
            gt_dict['tok_video_normal@128'] = np.load(
                full_file_name.replace("/tok_video_rgb@128/", "/tok_video_normal@128/")
            )[crop_idx]

        if 'tok_video_depth@128' in self.cond_domains + self.target_domains:
            gt_dict['tok_video_depth@128'] = np.load(
                full_file_name.replace("/tok_video_rgb@128/", "/tok_video_depth@128/")
            )[crop_idx]

        if 'tok_video_opticalflow@128' in self.cond_domains + self.target_domains:
            gt_dict['tok_video_opticalflow@128'] = np.load(
                full_file_name.replace("/tok_video_rgb@128/", "/tok_video_opticalflow@128/")
            )[crop_idx]

        if 'tok_video_siglipv2@224' in self.cond_domains + self.target_domains:
            gt_dict['tok_video_siglipv2@224'] = np.load(
                full_file_name.replace("/tok_video_rgb@128/", "/tok_video_siglipv2@224/")
            )[crop_idx]

        if 'tok_video_dinov2@224' in self.cond_domains + self.target_domains:
            gt_dict['tok_video_dinov2@224'] = np.load(
                full_file_name.replace("/tok_video_rgb@128/", "/tok_video_dinov2@224/")
            )[crop_idx]

        if 'tok_video_vjepa@256' in self.cond_domains + self.target_domains:
            gt_dict['tok_video_vjepa@256'] = np.load(
                full_file_name.replace("/tok_video_rgb@128/", "/tok_video_vjepa@256/")
            )[crop_idx]

        # Load crop settings
        crop_settings = np.load(
            full_file_name.replace("/tok_video_rgb@128/", "/crop_settings/")
        )
        starting_time, ending_time, i, j, h, w, h_flip = crop_settings[crop_idx]
        # gt_dict['crop_settings'] = crop_settings[crop_idx] # no need for crop settings during inference

        # Load class condition
        if 'class_condition' in self.cond_domains + self.target_domains:
            with open(
                    f"{full_file_name.replace('/tok_video_rgb@128/', '/class_condition/').replace('.npy', '.txt')}",
                    "r", encoding="utf-8"
            ) as file:
                gt_dict['class_condition'] = file.read().strip()

        # Load caption
        if 'caption' in self.cond_domains + self.target_domains:
            caption_path = full_file_name.replace("/tok_video_rgb@128/", "/caption/").replace('.npy', '.json')
            gt_dict['caption'] = json.load(open(caption_path, "rb"))
            if crop_idx > len( gt_dict['caption']):
                gt_dict['caption'] = gt_dict['caption'][0]
            else:
                gt_dict['caption'] = gt_dict['caption'][crop_idx]

        # Load transcription
        if 'transcription' in self.cond_domains + self.target_domains:
            transcription_path = full_file_name.replace("/tok_video_rgb@128/", "/transcription/").replace('.npy',
                                                                                                          '.json')
            gt_dict['transcription'] = json.load(open(transcription_path, "rb"))
            if crop_idx > len( gt_dict['transcription']):
                gt_dict['transcription'] = gt_dict['transcription'][0]
            else:
                gt_dict['transcription'] = gt_dict['transcription'][crop_idx]

        # Load detection
        if 'det' in self.cond_domains + self.target_domains:
            detection_path = full_file_name.replace("/tok_video_rgb@128/", "/det/").replace('.npy', '.json')
            detection_dict = json.load(open(detection_path, "rb"))

            processed_detections = self.detection_transforms.image_augment(
                detection_dict, (starting_time, ending_time, i, j, h, w),
                False, None, (None, None), None, None
            )
            gt_processed_detections, per_frame_instance_counts = self.detection_transforms.postprocess(
                processed_detections
            )

            if self.mask_special_tokens:

                gt_dict['det'] = merge_tokens_with_frames_no_eos(
                    gt_processed_detections, self.special_tokens_det_names, per_frame_instance_counts
                )
            else:

                gt_dict['det'] = merge_tokens_with_frames(
                    gt_processed_detections, self.special_tokens_det_names, per_frame_instance_counts
                )

            # also raw detection not needed for now
            # gt_dict['det_raw'] = (gt_processed_detections, per_frame_instance_counts, processed_detections)

        # also load the actual raw video, which will be used for FVD calculation
        # first RGB
        vr = VideoReader(
            full_file_name.replace("/tok_video_rgb@128/", "/rgb/").replace('.npy', '.mp4'),
            ctx=cpu())  # or gpu() if using GPU

        top, left, h, w = i, j, h, w
        # starting_time, ending_time, i, j, h, w, h_flip = 3, 7, 124, 0, 320, 320, 0
        original_video_fps = vr.get_avg_fps()
        selected_frame_indices = np.linspace(
            starting_time * original_video_fps,
            ending_time * original_video_fps,
            17,
            dtype=np.int32
        )
        selected_frame_indices[-1] = selected_frame_indices[-1] - 1

        # now sample the raw video please
        raw_frames = torch.tensor(vr.get_batch(selected_frame_indices)).permute(0, 3, 1, 2)

        single_crop_video = TF.crop(raw_frames, int(top), int(left), int(h), int(w))
        single_crop_video = single_crop_video / 255. # Equivalent to to_tensor()
        single_crop_video_rgb = self.raw_image_transform(single_crop_video).permute(0, 2, 3, 1)  # this format is -1 to 1
        gt_dict['rgb'] = single_crop_video_rgb
        # Process conditioning modalities to create batched_sample
        batched_sample = self._create_batched_sample(gt_dict)

        return gt_dict, batched_sample, base_video_name

    def _create_batched_sample(self, gt_dict: Dict) -> Dict:
        """Create batched sample from GT data based on conditioning settings"""
        batched_sample = {}

        # Initialize target modalities
        for target_mod, ntoks in zip(self.target_domains, self._get_tokens_per_target()):
            batched_sample = self._init_empty_target_modality(
                batched_sample, target_mod, ntoks
            )

        # Process each conditioning domain
        for cond_domain, partial_tokens in zip(self.cond_domains, self.partial_conditioning_tokens):
            if cond_domain == 'class_condition':
                batched_sample['class_condition'] = self._process_class_condition(
                    gt_dict['class_condition']
                )

            elif cond_domain == 'caption':
                batched_sample['caption'] = self._process_caption(gt_dict['caption'])

            elif cond_domain == 'transcription':
                batched_sample['transcription'] = self._process_transcription(
                    gt_dict['transcription'], partial_tokens
                )

            elif cond_domain == 'det':
                batched_sample['det'] = self._process_detection(
                    gt_dict, partial_tokens
                )

            elif cond_domain in ['tok_video_rgb@128', 'tok_video_depth@128',
                                 'tok_video_normal@128', 'tok_video_opticalflow@128',
                                 'tok_video_siglipv2@224', 'tok_video_dinov2@224']:
                batched_sample[cond_domain] = self._process_video_tokens(
                    gt_dict[cond_domain], cond_domain, partial_tokens
                )

        return batched_sample

    def _init_empty_target_modality(self, batched_sample: Dict, mod: str, ntoks: int) -> Dict:
        """Initialize empty target modality"""


        return init_empty_target_modality(
            batched_sample, MODALITY_INFO, mod, 1, ntoks,
            "cpu", self.mask_special_tokens
        )

    def _process_class_condition(self, class_str: str) -> Dict:
        """Process class condition"""

        max_length = self.modality_info['class_condition']['max_tokens']
        input_mask = torch.zeros(max_length, dtype=torch.bool)
        target_mask = torch.ones(max_length, dtype=torch.bool)

        return {
            'tensor': torch.tensor(int(class_str)).reshape((1, 1)),
            'input_mask': input_mask.unsqueeze(0),
            'target_mask': target_mask.unsqueeze(0),
        }

    def _process_caption(self, caption: str) -> Dict:
        """Process caption with tokenization and fixed-length padding"""
        MAX_LEN = 256
        pad_id = 0  # REPLACE this with self.text_tokenizer.pad_token_id if available

        # 1. Encode
        seq_ids = self.text_tokenizer.encode(caption).ids

        # 2. Truncate if necessary
        # We reserve 1 spot for the EOS token
        if len(seq_ids) > MAX_LEN - 1:
            seq_ids = seq_ids[:MAX_LEN - 1]

        # 3. Add EOS
        seq_ids.append(self.eos_id)

        actual_length = len(seq_ids)

        # 4. Initialize tensors with defaults (Padding/Masked state)
        # Create a buffer of PAD IDs
        padded_tensor = torch.full((MAX_LEN,), pad_id, dtype=torch.long)

        # Create mask initialized to TRUE (meaning "ignore this/padding")
        # You asked for: False at positions till length, then True.
        input_mask = torch.ones(MAX_LEN, dtype=torch.bool)

        # 5. Fill in the actual data
        # Copy the actual tokens into the padded tensor
        padded_tensor[:actual_length] = torch.tensor(seq_ids)

        # Set the valid positions to FALSE (meaning "attend to this")
        input_mask[:actual_length] = False

        # Target mask usually mirrors logic, or keeps 1s for valid data.
        # Based on your previous code:
        target_mask = torch.ones(MAX_LEN, dtype=torch.bool)

        return {
            'tensor': padded_tensor.unsqueeze(0),
            'input_mask': input_mask.unsqueeze(0),
            'target_mask': target_mask.unsqueeze(0),
            'decoder_attention_mask': input_mask.unsqueeze(0),
            'length': actual_length  # Actual length is still useful for stats
        }


    def _process_transcription(self, transcription: List[str], partial_tokens: Optional[int]) -> Dict:
        """Process transcription"""
        if self.partial_conditioning and partial_tokens is not None:
            sentinel_tokens_list = [f'[S_{i}]' for i in range(1, 5)]
            sequence = " ".join(
                f"{token} {text} [EOS]" for token, text in
                zip(sentinel_tokens_list, transcription)
            )
            seq_ids = self.text_tokenizer.encode(sequence).ids

            mapping = {i: i + 5 for i in range(1, 5)}
            conditioning_till = partial_tokens
            index_gt_sequence = seq_ids.index(mapping[conditioning_till])

            return {
                'conditioning_partial_tensor': torch.tensor(seq_ids[0:index_gt_sequence]).unsqueeze(0)
            }
        else:
            sequence = " ".join(
                f"{token} {text} [EOS]" for token, text in
                zip(self.special_tokens_transcription_names, transcription)
            )
            seq_ids = self.text_tokenizer.encode(sequence).ids
            tensor = torch.tensor(seq_ids)
            input_mask = torch.zeros(len(tensor), dtype=torch.bool)
            target_mask = torch.ones(len(tensor), dtype=torch.bool)

            return {
                'tensor': tensor.unsqueeze(0),
                'input_mask': input_mask.unsqueeze(0),
                'target_mask': target_mask.unsqueeze(0),
                'length': len(tensor),
            }

    def _process_detection(self, gt_dict: Dict, partial_tokens: Optional[int]) -> Dict:
        """Process detection data"""

        sentinel_tokens_list = [f'[S_{i}]' for i in range(1, 22)]

        if self.partial_conditioning and partial_tokens is not None:
            gt_processed_detections, per_frame_instance_counts, processed_detections = gt_dict['det_raw']

            gt_processed_detections_partial = merge_detection_tokens_with_sentinel_tokens(
                gt_processed_detections, sentinel_tokens_list, per_frame_instance_counts
            )
            seq_ids = self.text_tokenizer.encode(gt_processed_detections_partial).ids

            mapping = {i: i + 5 for i in range(1, 18)}
            conditioning_till = partial_tokens
            index_gt_sequence = seq_ids.index(mapping[conditioning_till])
            partial_gt_token_tensor = torch.tensor(seq_ids[0:index_gt_sequence]).unsqueeze(0)

            if self.should_complete_partial_conditioned_modalities:
                return {'conditioning_partial_tensor': partial_gt_token_tensor}
            else:
                new_context_input = transform_tensor_with_markers(partial_gt_token_tensor)
                new_input_mask = torch.zeros_like(new_context_input, dtype=torch.bool)
                new_target_mask = torch.ones_like(new_context_input, dtype=torch.bool)
                new_tensor_frame_ids = create_frame_ids(new_context_input)

                return {
                    'tensor_frame_ids': new_tensor_frame_ids,
                    'tensor': new_context_input,
                    'input_mask': new_input_mask,
                    'target_mask': new_target_mask,
                    'decoder_attention_mask': new_input_mask,
                    'length': new_context_input.shape[1],
                }
        else:
            sequence = gt_dict['det']
            seq_ids = self.text_tokenizer.encode(sequence).ids
            tensor = torch.tensor(seq_ids)
            input_mask = torch.zeros(len(tensor), dtype=torch.bool)
            target_mask = torch.ones(len(tensor), dtype=torch.bool)
            tensor_batched = tensor.unsqueeze(0)

            return {
                'tensor': tensor_batched,
                'input_mask': input_mask.unsqueeze(0),
                'tensor_frame_ids': create_frame_ids(tensor_batched),
                'target_mask': target_mask.unsqueeze(0),
                'decoder_attention_mask': torch.zeros(
                    target_mask.unsqueeze(0).shape, dtype=torch.bool
                ),
                'length': len(tensor),
            }

    def _process_video_tokens(
            self, tokens: np.ndarray, domain: str, partial_tokens: Optional[int]
    ) -> Dict:
        """Process video token modalities"""
        from dataset_visualization.helper_functions import image_mask_first_frame_conditional

        # Determine max tokens for this domain
        if domain in ['tok_video_rgb@128', 'tok_video_depth@128',
                      'tok_video_normal@128', 'tok_video_opticalflow@128']:
            max_tokens = 1280
        elif domain == 'tok_video_siglipv2@224':
            max_tokens = 980
        elif domain == 'tok_video_dinov2@224':
            max_tokens = 1280
        else:
            max_tokens = 1280

        if not self.partial_conditioning:
            GT_seed_tokens = max_tokens
            tokens_per_target = 0
        else:
            if partial_tokens is not None:
                assert partial_tokens != max_tokens, \
                    "Cannot perform partial conditioning when all GT tokens are used"
                GT_seed_tokens = partial_tokens
                tokens_per_target = max_tokens - GT_seed_tokens
            else:
                GT_seed_tokens = max_tokens
                tokens_per_target = 0

        return image_mask_first_frame_conditional(
            tokens, max_tokens, GT_seed_tokens, tokens_per_target, device='cpu'
        )

    def _get_tokens_per_target(self) -> List[int]:
        """Get tokens per target based on settings"""
        # This should match your tokens_per_target_intermediate_modalities logic
        # You'll need to pass this from your main script or compute it here
        tokens_per_target = []
        for domain in self.target_domains:
            if domain in ['tok_video_rgb@128', 'tok_video_depth@128',
                          'tok_video_normal@128', 'tok_video_opticalflow@128']:
                tokens_per_target.append(1280)
            elif domain == 'tok_video_siglipv2@224':
                tokens_per_target.append(980)
            elif domain == 'tok_video_dinov2@224':
                tokens_per_target.append(1280)
            elif domain == 'caption':
                tokens_per_target.append(256)
            elif domain == 'transcription':
                tokens_per_target.append(450)
            elif domain == 'det':
                tokens_per_target.append(750)
            else:
                tokens_per_target.append(1280)

        return tokens_per_target


def collate_multimodal_batch(batch: List[Tuple]) -> Tuple[Dict, Dict, List[str]]:
    """
    Collate function for DataLoader that handles variable-length sequences

    Args:
        batch: List of (gt_dict, batched_sample, video_name) tuples

    Returns:
        batched_gt_dict: Batched GT dictionary with appropriate handling for each data type
        batched_samples: Properly batched samples with padding
        video_names: List of video names
    """
    batched_samples_list = []
    video_names = []
    gt_dicts = []

    for gt_dict, batched_sample, video_name in batch:
        gt_dicts.append(gt_dict)
        batched_samples_list.append(batched_sample)
        video_names.append(video_name)

    # Batch both GT dicts and samples in one loop
    batched_gt_dict = {}
    batched_samples_merged = {}

    # Get all keys from first dicts
    all_keys = batched_sample.keys()
    sample_keys = set()
    for sample in batched_samples_list:
        sample_keys.update(sample.keys())

    # Batch GT dictionary
    for key in all_keys:
        values = [gt_dict[key] for gt_dict in gt_dicts]
        first_value = values[0]

        if isinstance(first_value, str):
            # Strings -> list of strings
            batched_gt_dict[key] = values
        elif key == 'transcription':
            batched_gt_dict[key] = values
        else:
            # NumPy arrays or tensors -> stack into tensor
            if isinstance(first_value, np.ndarray):
                batched_gt_dict[key] = torch.from_numpy(np.stack(values))
            else:  # torch.Tensor
                batched_gt_dict[key] = torch.stack(values)

        if key in sample_keys:
            # Batch samples
            modality_data = [s[key] for s in batched_samples_list if key in s]

            if not modality_data:
                continue

            # caption as input is now always padded during get item function, so it will have same length
            batched_samples_merged[key] = _collate_fixed_length_modality(modality_data)

    # also add the raw RGB video to the batched_gt_dict
    values = [gt_dict['rgb'] for gt_dict in gt_dicts]
    batched_gt_dict['rgb'] = torch.stack(values)

    return batched_gt_dict, batched_samples_merged, video_names



def _collate_fixed_length_modality(modality_data: List[Dict]) -> Dict:
    """Collate fixed-length modalities by stacking"""
    result = {}

    for key in modality_data[0].keys():
        if key == 'length':
            continue

        tensors = [d[key] for d in modality_data]

        # Stack along batch dimension
        if torch.is_tensor(tensors[0]):
            result[key] = torch.cat(tensors, dim=0)
        else:
            result[key] = tensors

    return result