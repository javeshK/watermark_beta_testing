"""
Minimal, dependency-free 2D Haar Discrete Wavelet Transform.

We implement Haar ourselves (instead of relying on PyWavelets) so the project
only needs numpy/opencv/pillow/pytorch, per the requirements. Haar is exactly
orthogonal and gives perfect reconstruction, which is important: any
reconstruction error here would be indistinguishable from watermark signal
and would corrupt embedding/extraction.

All functions expect float32/float64 2D arrays with even height and width.
"""

import numpy as np

_SQRT2 = np.sqrt(2.0)


def dwt2_haar(image: np.ndarray):
    """
    Single-level 2D Haar DWT.
    Returns (LL, LH, HL, HH), each of shape (H/2, W/2).
    """
    image = image.astype(np.float64)
    h, w = image.shape
    assert h % 2 == 0 and w % 2 == 0, "Image dimensions must be even for Haar DWT."

    # Column pass (along width)
    L = (image[:, 0::2] + image[:, 1::2]) / _SQRT2
    H = (image[:, 0::2] - image[:, 1::2]) / _SQRT2

    # Row pass (along height)
    LL = (L[0::2, :] + L[1::2, :]) / _SQRT2
    LH = (L[0::2, :] - L[1::2, :]) / _SQRT2
    HL = (H[0::2, :] + H[1::2, :]) / _SQRT2
    HH = (H[0::2, :] - H[1::2, :]) / _SQRT2

    return LL, LH, HL, HH


def idwt2_haar(LL: np.ndarray, LH: np.ndarray, HL: np.ndarray, HH: np.ndarray):
    """
    Inverse single-level 2D Haar DWT. Returns reconstructed image of shape
    (2*H, 2*W) where (H, W) is the shape of each subband.
    """
    h, w = LL.shape

    L = np.zeros((2 * h, w), dtype=np.float64)
    L[0::2, :] = (LL + LH) / _SQRT2
    L[1::2, :] = (LL - LH) / _SQRT2

    H = np.zeros((2 * h, w), dtype=np.float64)
    H[0::2, :] = (HL + HH) / _SQRT2
    H[1::2, :] = (HL - HH) / _SQRT2

    image = np.zeros((2 * h, 2 * w), dtype=np.float64)
    image[:, 0::2] = (L + H) / _SQRT2
    image[:, 1::2] = (L - H) / _SQRT2

    return image


def dwt2_multilevel(image: np.ndarray, levels: int):
    """
    Multi-level 2D Haar DWT. Only the LL subband is recursively decomposed
    (standard wavelet pyramid).

    Returns a list: [ (LH1,HL1,HH1), (LH2,HL2,HH2), ..., final_LL ]
    i.e. detail subbands from level 1 (finest) to level `levels` (coarsest),
    followed by the final LL approximation.
    """
    details = []
    current = image
    for _ in range(levels):
        LL, LH, HL, HH = dwt2_haar(current)
        details.append((LH, HL, HH))
        current = LL
    return details, current


def idwt2_multilevel(details, final_LL):
    """
    Inverse of dwt2_multilevel. `details` is the list of (LH, HL, HH) from
    finest (index 0) to coarsest, `final_LL` is the coarsest approximation.
    """
    current = final_LL
    for LH, HL, HH in reversed(details):
        current = idwt2_haar(current, LH, HL, HH)
    return current


def pad_to_multiple(image: np.ndarray, multiple: int):
    """Pad a 2D array with reflection so both dims are multiples of `multiple`."""
    h, w = image.shape
    pad_h = (-h) % multiple
    pad_w = (-w) % multiple
    if pad_h == 0 and pad_w == 0:
        return image, (h, w)
    padded = np.pad(image, ((0, pad_h), (0, pad_w)), mode="reflect")
    return padded, (h, w)


def crop_to_shape(image: np.ndarray, shape):
    h, w = shape
    return image[:h, :w]
