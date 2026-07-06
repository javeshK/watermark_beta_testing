"""
apply_attacks(image, attack_name=None) -> attacked_image

A library of common image-processing attacks used to stress-test watermark
robustness. Call with a specific attack_name, or None to get a random attack
(useful for building a diverse training set for the CNN detector).
"""

import numpy as np
import cv2

ATTACK_NAMES = [
    "jpeg_compression",
    "gaussian_noise",
    "gaussian_blur",
    "resize",
    "crop",
    "rotation",
    "brightness_contrast",
    "histogram_equalization",
    "combo",       # chains 2-3 random single attacks -- closer to real-world
                   # degradation (e.g. screenshot -> re-compress -> re-share)
    "none",  # identity -- important so the CNN also sees clean watermarked images
]

# Attacks eligible to be chained together inside "combo". "none" and "combo"
# itself are excluded so we don't chain a no-op or recurse.
_COMBINABLE_ATTACKS = [
    "jpeg_compression",
    "gaussian_noise",
    "gaussian_blur",
    "resize",
    "crop",
    "rotation",
    "brightness_contrast",
    "histogram_equalization",
]


def jpeg_compression(image: np.ndarray, quality: int = None) -> np.ndarray:
    # Widened from (30, 80): real-world re-shares (social media, messaging
    # apps) frequently recompress well below 30, so the low end is pushed
    # down to 15 to force the detector to cope with heavier compression.
    quality = quality or np.random.randint(15, 80)
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, encoded = cv2.imencode(".jpg", image, encode_param)
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def gaussian_noise(image: np.ndarray, sigma: float = None) -> np.ndarray:
    # Widened upper bound from 20 -> 30 for a harder noise ceiling.
    sigma = sigma if sigma is not None else np.random.uniform(5, 30)
    noise = np.random.normal(0, sigma, image.shape).astype(np.float32)
    noisy = image.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


def gaussian_blur(image: np.ndarray, ksize: int = None) -> np.ndarray:
    # Widened from [3,5,7] to include 9 for stronger blur.
    ksize = ksize or np.random.choice([3, 5, 7, 9])
    return cv2.GaussianBlur(image, (ksize, ksize), 0)


def resize_attack(image: np.ndarray, scale: float = None) -> np.ndarray:
    # Widened lower bound from 0.5 -> 0.35 for more aggressive downscaling.
    scale = scale or np.random.uniform(0.35, 0.9)
    h, w = image.shape[:2]
    small = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def crop_attack(image: np.ndarray, crop_frac: float = None) -> np.ndarray:
    # Widened upper bound from 0.2 -> 0.3 for heavier cropping.
    crop_frac = crop_frac or np.random.uniform(0.05, 0.3)
    h, w = image.shape[:2]
    dh, dw = int(h * crop_frac), int(w * crop_frac)
    cropped = image[dh:h - dh, dw:w - dw]
    return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)


def rotation_attack(image: np.ndarray, angle: float = None) -> np.ndarray:
    # Widened from +/-8 -> +/-15 degrees.
    angle = angle if angle is not None else np.random.uniform(-15, 15)
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rotated = cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)
    return rotated


def brightness_contrast_attack(image: np.ndarray, alpha: float = None, beta: float = None) -> np.ndarray:
    alpha = alpha if alpha is not None else np.random.uniform(0.7, 1.3)  # contrast, widened from 0.8-1.2
    beta = beta if beta is not None else np.random.uniform(-30, 30)     # brightness, widened from +/-20
    return np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)


def histogram_equalization_attack(image: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def combo_attack(image: np.ndarray, num_attacks: int = None) -> np.ndarray:
    """
    Chains 2-3 randomly chosen single attacks in a random order. This is
    closer to what happens to a real image in the wild (e.g. resized by a
    platform, then recompressed on upload, then screenshotted), and single-
    attack robustness does not automatically imply combo robustness --
    degradations can interact in ways that erase the watermark more than
    any one attack alone would.
    """
    num_attacks = num_attacks or np.random.choice([2, 3])
    chosen = np.random.choice(_COMBINABLE_ATTACKS, size=num_attacks, replace=False)
    out = image
    for name in chosen:
        out = _ATTACK_FUNCS[name](out)
    return out


_ATTACK_FUNCS = {
    "jpeg_compression": jpeg_compression,
    "gaussian_noise": gaussian_noise,
    "gaussian_blur": gaussian_blur,
    "resize": resize_attack,
    "crop": crop_attack,
    "rotation": rotation_attack,
    "brightness_contrast": brightness_contrast_attack,
    "histogram_equalization": histogram_equalization_attack,
    "combo": combo_attack,
    "none": lambda image: image.copy(),
}


def apply_attacks(image: np.ndarray, attack_name: str = None) -> np.ndarray:
    """
    If attack_name is given, applies exactly that attack. If None, picks a
    uniformly random attack (including "none", i.e. no attack).
    """
    if attack_name is None:
        attack_name = np.random.choice(ATTACK_NAMES)
    if attack_name not in _ATTACK_FUNCS:
        raise ValueError(f"Unknown attack: {attack_name}. Options: {list(_ATTACK_FUNCS)}")
    return _ATTACK_FUNCS[attack_name](image)