"""
Central configuration for the DWT+DCT watermarking pipeline and CNN detector.
Tweak these to trade off imperceptibility vs. robustness vs. capacity.
"""

# ----------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------
DATASET_ROOT = "dataset"                 # clean, unwatermarked source images (folders = users)
ATTACKED_DATASET_ROOT = "attacked_dataset"  # pre-attacked images already on disk (optional, for reference/eval)

OUTPUT_WATERMARKED_DIR = "watermarked"
OUTPUT_EXTRACTED_DIR = "extracted"
OUTPUT_ATTACKS_DIR = "attacks"
OUTPUT_MODELS_DIR = "models"

IMG_SIZE = 512          # images are resized/padded to this square size before embedding
                        # (must be large enough that the level-2 DWT subband, divided into
                        # BLOCK_SIZE x BLOCK_SIZE blocks, has >= PAYLOAD_BITS * REPETITION blocks)
NUM_USERS = 10          # number of classes / folders -> also the payload space size

# ----------------------------------------------------------------------
# Watermark payload
# ----------------------------------------------------------------------
PAYLOAD_BITS = 8        # 8 bits -> supports up to 256 distinct user IDs (we use 10)
REPETITION = 12         # each payload bit is embedded in this many DCT blocks (majority-vote decoding)

# ----------------------------------------------------------------------
# DWT + DCT embedding
# ----------------------------------------------------------------------
DWT_LEVELS = 2          # 2-level Haar DWT
BLOCK_SIZE = 8          # DCT block size (applied to the level-2 subband)
EMBED_SUBBAND = "LH"    # which level-2 detail subband to embed in: "LH" or "HL" (mid-frequency, robust+invisible)
COEFF_POS = (3, 2)      # which (row, col) DCT coefficient inside each 8x8 block carries the bit (mid-frequency)

# Quantization Index Modulation (QIM) step size. Larger = more robust but more visible.
BASE_QUANT_STEP = 18.0
MIN_QUANT_STEP = 8.0
MAX_QUANT_STEP = 40.0

# ----------------------------------------------------------------------
# CNN detector
# ----------------------------------------------------------------------
CNN_INPUT_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 25
# Lowered from 1e-3: the watermark signal is a sub-1-pixel-value perturbation
# (mean abs diff < 1/255 after resize) -- at 1e-3 the optimizer's gradient
# steps are large relative to this signal and tend to settle into the
# majority-class shortcut (predict "watermarked" always) rather than finding
# the actual discriminative pattern. 1e-4 gives finer-grained steps.
LR = 1e-4
WEIGHT_DECAY = 1e-4

# LR warmup: linearly ramps from 0 -> LR over this many epochs before the
# cosine schedule takes over. Helps early-training stability, especially at
# smaller effective batch sizes (e.g. on MPS / limited memory).
WARMUP_EPOCHS = 3

# Label smoothing applied to the presence target only (0 -> eps/2, 1 -> 1-eps/2).
# Reduces overconfidence on a near-binary task; keep small.
LABEL_SMOOTHING = 0.05

# Stop training if val combined score hasn't improved for this many epochs.
# Kept generous here since the presence signal is subtle and can plateau at
# baseline for a while before breaking through -- don't stop too early.
EARLY_STOP_PATIENCE = 12

# Number of batches to accumulate gradients over before stepping the
# optimizer. Effective batch size = BATCH_SIZE * GRAD_ACCUM_STEPS. Useful on
# memory-constrained setups (e.g. MacBook unified memory) where you want a
# larger effective batch without raising BATCH_SIZE directly.
GRAD_ACCUM_STEPS = 1

# DataLoader worker count. macOS spawns workers (vs. Linux fork), which adds
# overhead and can be flaky with cv2/PIL-based datasets; 0 is the safe
# default for local Mac training. Raise it if you've confirmed it's stable.
NUM_WORKERS_MPS = 0

# ----------------------------------------------------------------------
# Watermark-strength curriculum (train.py)
# ----------------------------------------------------------------------
# List of (epoch_fraction, quant_step) pairs. At the given fraction of total
# epochs, the dataset is re-embedded using that BASE_QUANT_STEP and training
# continues on the new data. Starts with a stronger (larger, easier-to-detect)
# watermark so the CNN has an easier gradient signal to lock onto early, then
# anneals down to your real target strength (BASE_QUANT_STEP below) so the
# model ends up trained on watermarks at the strength you'll actually deploy.
# Set to None or [] to disable and just use a fixed BASE_QUANT_STEP throughout.
QUANT_STEP_CURRICULUM = [
    (0.0, 30.0),
    (0.4, 24.0),
    (0.7, 18.0),  # should match BASE_QUANT_STEP below (the deploy-time strength)
]

SEED = 42