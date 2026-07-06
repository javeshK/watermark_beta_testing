"""
extract_watermark(watermarked_image) -> recovered_bits (np.ndarray, len = PAYLOAD_BITS)

Blind extraction: re-derives the same DWT+DCT decomposition and the same
(seeded) block->bit assignment used at embed time, reads the QIM-quantized
coefficient at each block, and majority-votes across the REPETITION blocks
assigned to each bit. No original/reference image is needed.
"""

import numpy as np
import cv2

from utils.dwt import dwt2_haar, pad_to_multiple
from utils.dct_utils import blockwise_dct, get_block
from watermark.embed import get_block_bit_assignment, _adaptive_step
import config


def _qim_decode_bit(value: float, step: float) -> int:
    quotient = round(value / step)
    return int(quotient % 2)


def extract_watermark(watermarked_image: np.ndarray) -> np.ndarray:
    """
    watermarked_image: HxWx3 uint8 BGR image (possibly attacked/distorted)
    Returns: 1D np.ndarray of 0/1, length config.PAYLOAD_BITS
    """
    ycrcb = cv2.cvtColor(watermarked_image, cv2.COLOR_BGR2YCrCb).astype(np.float64)
    y = ycrcb[:, :, 0]

    padded, _ = pad_to_multiple(y, multiple=(2 ** config.DWT_LEVELS) * config.BLOCK_SIZE)
    LL1, LH1, HL1, HH1 = dwt2_haar(padded)
    LL2, LH2, HL2, HH2 = dwt2_haar(LL1)

    target_subband = LH2 if config.EMBED_SUBBAND == "LH" else HL2
    dct_grid, (n_bh, n_bw) = blockwise_dct(target_subband, config.BLOCK_SIZE)

    bi_bj = get_block_bit_assignment(n_bh, n_bw)

    r, c = config.COEFF_POS
    ptr = 0
    recovered_bits = np.zeros(config.PAYLOAD_BITS, dtype=int)

    for bit_idx in range(config.PAYLOAD_BITS):
        votes = []
        for _ in range(config.REPETITION):
            bi, bj = bi_bj[ptr]
            ptr += 1
            block = get_block(dct_grid, config.BLOCK_SIZE, bi, bj)
            step = _adaptive_step(block)
            votes.append(_qim_decode_bit(block[r, c], step))
        # majority vote
        recovered_bits[bit_idx] = 1 if sum(votes) > len(votes) / 2 else 0

    return recovered_bits


def bits_to_user_id(bits: np.ndarray) -> int:
    """Interpret PAYLOAD_BITS bits as a big-endian integer user ID."""
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return value


def user_id_to_bits(user_id: int, n_bits: int = None) -> np.ndarray:
    n_bits = n_bits or config.PAYLOAD_BITS
    bits = [(user_id >> i) & 1 for i in range(n_bits - 1, -1, -1)]
    return np.array(bits, dtype=int)
