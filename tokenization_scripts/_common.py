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
"""Small helpers shared by the tokenization_scripts/save_vq_tokens_video*.py scripts."""

import os


def find_image_extension(root_dir):
    for root, dirs, files in os.walk(root_dir):
        for file in files:
            if file:
                return os.path.splitext(file)[1]
    return None


def get_corrupt_samples(corrupt_samples_log, task_ext, data_root, task, class_to_idx):
    """Load the log file from find_corrupted_pseudolabels.py and build (path, class_idx) pairs."""
    with open(corrupt_samples_log, 'r') as f:
        corrupt_samples = f.readlines()

    # Remove the error message that was thrown and empty characters
    corrupt_samples = [sample.split(':')[-1].strip() for sample in corrupt_samples]

    # Extract the folder and file names
    corrupt_samples = [sample.split('/')[-2:] for sample in corrupt_samples]

    # Construct path
    corrupt_samples = [
        (os.path.join(data_root, task, s[0], s[1].replace('.npy', task_ext)), class_to_idx[s[0]])
        for s in corrupt_samples
    ]

    return corrupt_samples
