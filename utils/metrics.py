"""
Evaluation metrics for the watermarking pipeline:
  - PSNR  (imperceptibility: watermarked vs. original)
  - SSIM  (imperceptibility, structural)
  - NC    (Normalized Correlation between original and extracted bit sequences)
  - Bit accuracy (fraction of correctly recovered watermark bits)

Implemented with numpy/opencv only (no scikit-image dependency).
"""

import numpy as np
import cv2


def psnr(original: np.ndarray, modified: np.ndarray, max_val: float = 255.0) -> float:
    original = original.astype(np.float64)
    modified = modified.astype(np.float64)
    mse = np.mean((original - modified) ** 2)
    if mse == 0:
        return float("inf")
    return 10 * np.log10((max_val ** 2) / mse)


def ssim(original: np.ndarray, modified: np.ndarray, max_val: float = 255.0) -> float:
    """
    Single-channel SSIM, standard windowed implementation (11x11 Gaussian
    window) matching the classic Wang et al. formulation, without needing
    scikit-image.
    """
    original = original.astype(np.float64)
    modified = modified.astype(np.float64)

    k1, k2 = 0.01, 0.03
    c1 = (k1 * max_val) ** 2
    c2 = (k2 * max_val) ** 2

    kernel = cv2.getGaussianKernel(11, 1.5)
    window = kernel @ kernel.T

    mu1 = cv2.filter2D(original, -1, window)
    mu2 = cv2.filter2D(modified, -1, window)

    mu1_sq, mu2_sq, mu1_mu2 = mu1 ** 2, mu2 ** 2, mu1 * mu2

    sigma1_sq = cv2.filter2D(original ** 2, -1, window) - mu1_sq
    sigma2_sq = cv2.filter2D(modified ** 2, -1, window) - mu2_sq
    sigma12 = cv2.filter2D(original * modified, -1, window) - mu1_mu2

    ssim_map = (
        (2 * mu1_mu2 + c1) * (2 * sigma12 + c2)
    ) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )

    return float(np.mean(ssim_map))


def normalized_correlation(bits_a: np.ndarray, bits_b: np.ndarray) -> float:
    """
    NC between two bipolar (+1/-1) bit sequences. Bits given as 0/1 arrays
    are converted internally. Returns a value in [-1, 1], 1 = identical.
    """
    a = np.where(np.asarray(bits_a) > 0, 1.0, -1.0)
    b = np.where(np.asarray(bits_b) > 0, 1.0, -1.0)
    denom = np.sqrt(np.sum(a ** 2) * np.sum(b ** 2))
    if denom == 0:
        return 0.0
    return float(np.sum(a * b) / denom)


def bit_accuracy(bits_true: np.ndarray, bits_pred: np.ndarray) -> float:
    bits_true = np.asarray(bits_true).astype(int)
    bits_pred = np.asarray(bits_pred).astype(int)
    return float(np.mean(bits_true == bits_pred))
