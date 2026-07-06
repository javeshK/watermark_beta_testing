"""
Block-wise DCT / inverse-DCT helpers built on cv2.dct (OpenCV), operating on
a 2D subband split into non-overlapping BLOCK_SIZE x BLOCK_SIZE tiles.
"""

import numpy as np
import cv2


def blockwise_dct(subband: np.ndarray, block_size: int):
    """
    Splits `subband` into non-overlapping block_size x block_size tiles and
    applies 2D DCT to each. Returns an array of the same shape as `subband`
    containing the per-block DCT coefficients, plus the grid shape
    (n_blocks_h, n_blocks_w) for convenience.
    """
    h, w = subband.shape
    assert h % block_size == 0 and w % block_size == 0, (
        "Subband dimensions must be a multiple of block_size. "
        "Make sure the image was padded appropriately before DWT."
    )

    out = np.zeros_like(subband, dtype=np.float32)
    n_bh, n_bw = h // block_size, w // block_size

    for bi in range(n_bh):
        for bj in range(n_bw):
            block = subband[
                bi * block_size:(bi + 1) * block_size,
                bj * block_size:(bj + 1) * block_size,
            ].astype(np.float32)
            out[
                bi * block_size:(bi + 1) * block_size,
                bj * block_size:(bj + 1) * block_size,
            ] = cv2.dct(block)

    return out, (n_bh, n_bw)


def blockwise_idct(dct_subband: np.ndarray, block_size: int):
    """Inverse of blockwise_dct."""
    h, w = dct_subband.shape
    out = np.zeros_like(dct_subband, dtype=np.float32)
    n_bh, n_bw = h // block_size, w // block_size

    for bi in range(n_bh):
        for bj in range(n_bw):
            block = dct_subband[
                bi * block_size:(bi + 1) * block_size,
                bj * block_size:(bj + 1) * block_size,
            ]
            out[
                bi * block_size:(bi + 1) * block_size,
                bj * block_size:(bj + 1) * block_size,
            ] = cv2.idct(block)

    return out


def get_block(coeff_grid: np.ndarray, block_size: int, bi: int, bj: int):
    return coeff_grid[
        bi * block_size:(bi + 1) * block_size,
        bj * block_size:(bj + 1) * block_size,
    ]


def set_block(coeff_grid: np.ndarray, block_size: int, bi: int, bj: int, block: np.ndarray):
    coeff_grid[
        bi * block_size:(bi + 1) * block_size,
        bj * block_size:(bj + 1) * block_size,
    ] = block
