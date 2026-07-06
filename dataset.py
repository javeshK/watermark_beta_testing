"""
Folder scanning + PyTorch Dataset construction.

Expected layout (clean source images, one folder per user/class):
    dataset/User_001/*.jpg
    dataset/User_002/*.jpg
    ...

This module:
  1. Scans `dataset/` to get (image_path, user_id) pairs.
  2. For each image, embeds that user's ID as the watermark payload and saves
     the watermarked image to `watermarked/`.
  3. Builds a CNN training set of three kinds of samples, each labeled with
     (presence, bits):
       - clean watermarked image            -> presence=1, bits=user's bits
       - attacked watermarked image         -> presence=1, bits=user's bits
       - unwatermarked (original) image     -> presence=0, bits=don't-care
  This directly matches the "train on triplets" requirement.
"""

import os
import glob

import numpy as np
import cv2
import torch
from torch.utils.data import Dataset

import config
from watermark.embed import embed_watermark
from watermark.extract import user_id_to_bits
from attacks import apply_attacks, ATTACK_NAMES


def scan_dataset(root: str):
    """Returns list of (image_path, user_id, user_folder_name) sorted by folder name."""
    user_folders = sorted(
        d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))
    )
    samples = []
    for user_id, folder in enumerate(user_folders):
        folder_path = os.path.join(root, folder)
        image_paths = sorted(
            glob.glob(os.path.join(folder_path, "*.jpg"))
            + glob.glob(os.path.join(folder_path, "*.png"))
            + glob.glob(os.path.join(folder_path, "*.jpeg"))
        )
        for path in image_paths:
            samples.append((path, user_id, folder))
    return samples, user_folders


def load_and_resize(path: str, size: int = config.IMG_SIZE) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    return image


def build_watermarked_dataset(dataset_root: str = None, output_dir: str = None, verbose: bool = True):
    """
    Scans `dataset_root`, embeds each user's ID into their images, and saves
    the watermarked images to `output_dir`, mirroring the folder structure.

    Returns the list of (original_path, watermarked_path, user_id, folder_name).
    """
    dataset_root = dataset_root or config.DATASET_ROOT
    output_dir = output_dir or config.OUTPUT_WATERMARKED_DIR

    samples, user_folders = scan_dataset(dataset_root)
    if verbose:
        print(f"Found {len(samples)} images across {len(user_folders)} user folders in '{dataset_root}'.")

    results = []
    for path, user_id, folder in samples:
        image = load_and_resize(path)
        bits = user_id_to_bits(user_id)
        watermarked = embed_watermark(image, bits)

        out_folder = os.path.join(output_dir, folder)
        os.makedirs(out_folder, exist_ok=True)
        out_path = os.path.join(out_folder, os.path.basename(path))
        cv2.imwrite(out_path, watermarked)

        results.append((path, out_path, user_id, folder))

    if verbose:
        print(f"Saved {len(results)} watermarked images to '{output_dir}'.")
    return results


class WatermarkDetectionDataset(Dataset):
    """
    Produces (image_tensor, presence_label, bits_label) triplets:
      - watermarked (clean)      presence=1
      - watermarked + attack     presence=1
      - original / unwatermarked presence=0 (bits_label is ignored via presence mask in the loss)

    `samples` is the list returned by build_watermarked_dataset().
    `include_attacks`: list of attack names to sample from for the "attacked"
    copies (defaults to all of attacks.ATTACK_NAMES except "none").
    """

    def __init__(self, samples, include_attacks=None, samples_per_image=3, train=True):
        self.samples = samples
        self.include_attacks = include_attacks or [a for a in ATTACK_NAMES if a != "none"]
        self.samples_per_image = samples_per_image
        self.train = train
        self.input_size = config.CNN_INPUT_SIZE

    def __len__(self):
        # each source image yields: 1 clean-watermarked + 1 attacked-watermarked
        # + 1 unwatermarked-original = 3 training examples
        return len(self.samples) * 3

    def _to_tensor(self, bgr_image: np.ndarray) -> torch.Tensor:
        image = cv2.resize(bgr_image, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        # Simple [0,1] scaling (NOT ImageNet mean/std) -- we are training from
        # scratch to detect a specific structural/statistical signal, so we
        # don't want the natural-image-statistics prior baked into ImageNet
        # normalization; see README for rationale.
        tensor = torch.from_numpy(image).permute(2, 0, 1).contiguous()
        return tensor

    def __getitem__(self, idx):
        sample_idx = idx // 3
        variant = idx % 3  # 0 = clean watermarked, 1 = attacked watermarked, 2 = unwatermarked original

        orig_path, wm_path, user_id, _ = self.samples[sample_idx]
        bits = user_id_to_bits(user_id)

        if variant == 0:
            image = cv2.imread(wm_path, cv2.IMREAD_COLOR)
            presence = 1
        elif variant == 1:
            image = cv2.imread(wm_path, cv2.IMREAD_COLOR)
            attack_name = np.random.choice(self.include_attacks)
            image = apply_attacks(image, attack_name)
            presence = 1
        else:
            image = load_and_resize(orig_path)
            presence = 0

        tensor = self._to_tensor(image)
        bits_tensor = torch.from_numpy(bits.astype(np.float32))
        presence_tensor = torch.tensor(float(presence))

        return tensor, presence_tensor, bits_tensor
