"""
embed_watermark(image, watermark_bits) -> watermarked_image

Pipeline:
  1. Convert to YCrCb, embed only in the Y (luma) channel -- the human eye is
     far less sensitive to luma changes at high spatial frequency than to
     chroma changes, and this keeps color statistics intact for downstream
     classifiers.
  2. Pad Y to a multiple of (2**DWT_LEVELS * BLOCK_SIZE) so the block-DCT
     grid divides evenly after 2-level DWT downsampling.
  3. 2-level Haar DWT -> take a level-2 detail subband (LH2 or HL2). This is
     "mid-frequency": low enough to survive JPEG/blur/resize, high enough to
     stay visually invisible (unlike embedding in LL, which humans notice).
  4. Block-DCT that subband into 8x8 tiles.
  5. For each watermark bit, embed it redundantly (repetition coding) into
     REPETITION separate blocks using Quantization Index Modulation (QIM) on
     one fixed mid-frequency coefficient per block. QIM makes extraction
     BLIND (no original image needed) and its step size is adapted to local
     block energy, so smooth blocks get gentler quantization (avoids visible
     banding) and busy/textured blocks get stronger quantization (more robust,
     imperceptible because of masking).
  6. Inverse DCT, inverse DWT, un-pad, recombine channels.
"""

import numpy as np
import cv2

from utils.dwt import dwt2_haar, idwt2_haar, pad_to_multiple, crop_to_shape
from utils.dct_utils import blockwise_dct, blockwise_idct, get_block, set_block
import config


def _adaptive_step(block: np.ndarray) -> float:
    """Quantization step scaled by local block energy (std of coefficients)."""
    energy = float(np.std(block))
    step = config.BASE_QUANT_STEP * (1.0 + energy / 32.0)
    return float(np.clip(step, config.MIN_QUANT_STEP, config.MAX_QUANT_STEP))


def _qim_embed_value(value: float, bit: int, step: float) -> float:
    """
    Standard scalar QIM: quantize `value` to the nearest multiple of `step`
    whose (multiple index mod 2) matches `bit`. bit=0 -> even multiples,
    bit=1 -> odd multiples.
    """
    quotient = round(value / step)
    if (quotient % 2) != bit:
        # nudge to the nearest quotient of the correct parity
        if value / step - quotient >= 0:
            quotient += 1
        else:
            quotient -= 1
    return quotient * step


def _get_level2_subband(y_channel: np.ndarray):
    padded, orig_shape = pad_to_multiple(
        y_channel, multiple=(2 ** config.DWT_LEVELS) * config.BLOCK_SIZE
    )
    LL1, LH1, HL1, HH1 = dwt2_haar(padded)
    LL2, LH2, HL2, HH2 = dwt2_haar(LL1)
    return padded.shape, orig_shape, (LL1, LH1, HL1, HH1), (LL2, LH2, HL2, HH2)


def _rebuild_from_level2(padded_shape, level1, level2_modified):
    LL1, LH1, HL1, HH1 = level1
    LL2_new, LH2, HL2, HH2 = level2_modified
    LL1_new = idwt2_haar(LL2_new, LH2, HL2, HH2)
    y_new = idwt2_haar(LL1_new, LH1, HL1, HH1)
    return y_new


def embed_watermark(image: np.ndarray, watermark_bits: np.ndarray) -> np.ndarray:
    """
    image: HxWx3 uint8 BGR image (as read by cv2.imread)
    watermark_bits: 1D array of 0/1, length == config.PAYLOAD_BITS
    Returns: HxWx3 uint8 BGR watermarked image (same size as input)
    """
    assert len(watermark_bits) == config.PAYLOAD_BITS

    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb).astype(np.float64)
    y, cr, cb = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]

    padded_shape, orig_shape, level1, level2 = _get_level2_subband(y)
    LL2, LH2, HL2, HH2 = level2

    target_subband = LH2 if config.EMBED_SUBBAND == "LH" else HL2
    dct_grid, (n_bh, n_bw) = blockwise_dct(target_subband, config.BLOCK_SIZE)

    total_blocks = n_bh * n_bw
    needed_blocks = config.PAYLOAD_BITS * config.REPETITION
    if needed_blocks > total_blocks:
        raise ValueError(
            f"Not enough DCT blocks ({total_blocks}) for payload "
            f"({config.PAYLOAD_BITS} bits x {config.REPETITION} repetitions "
            f"= {needed_blocks}). Increase IMG_SIZE or reduce REPETITION."
        )

    # Build a deterministic, spread-out assignment of blocks -> bit index so
    # embedding isn't concentrated in one image region (spread spectrum).
    rng = np.random.RandomState(config.SEED)
    block_indices = list(range(total_blocks))
    rng.shuffle(block_indices)

    bi_bj = [(idx // n_bw, idx % n_bw) for idx in block_indices]

    ptr = 0
    for bit in watermark_bits:
        for _ in range(config.REPETITION):
            bi, bj = bi_bj[ptr]
            ptr += 1
            block = get_block(dct_grid, config.BLOCK_SIZE, bi, bj).copy()
            step = _adaptive_step(block)
            r, c = config.COEFF_POS
            block[r, c] = _qim_embed_value(block[r, c], int(bit), step)
            set_block(dct_grid, config.BLOCK_SIZE, bi, bj, block)

    if config.EMBED_SUBBAND == "LH":
        modified_subband = blockwise_idct(dct_grid, config.BLOCK_SIZE)
        level2_modified = (LL2, modified_subband, HL2, HH2)
    else:
        modified_subband = blockwise_idct(dct_grid, config.BLOCK_SIZE)
        level2_modified = (LL2, LH2, modified_subband, HH2)

    y_padded_new = _rebuild_from_level2(padded_shape, level1, level2_modified)
    y_new = crop_to_shape(y_padded_new, orig_shape)

    y_new = np.clip(y_new, 0, 255)
    ycrcb_new = np.stack([y_new, cr, cb], axis=-1).astype(np.uint8)
    watermarked_bgr = cv2.cvtColor(ycrcb_new, cv2.COLOR_YCrCb2BGR)

    return watermarked_bgr


def get_block_bit_assignment(n_bh: int, n_bw: int):
    """
    Exposed so extract.py can recompute the exact same (seeded) block->bit
    assignment used during embedding, without needing to store it separately.
    """
    total_blocks = n_bh * n_bw
    rng = np.random.RandomState(config.SEED)
    block_indices = list(range(total_blocks))
    rng.shuffle(block_indices)
    return [(idx // n_bw, idx % n_bw) for idx in block_indices]
