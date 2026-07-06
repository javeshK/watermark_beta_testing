# DWT + DCT Hybrid Watermarking with CNN-Based Detection

A complete, runnable pipeline for embedding a per-user watermark (e.g. a
traceable user/owner ID) into images using a robust DWT+DCT hybrid scheme,
and detecting/recovering that watermark from images that have been through
common real-world distortions (JPEG compression, noise, blur, resizing,
cropping, rotation, brightness/contrast changes, histogram equalization).

## Why this design (and why the earlier plain-CNN approach failed)

A DWT/DCT watermark is a **low-amplitude, high-frequency, statistical**
signal — not a semantic/object-level feature. A generic ImageNet-pretrained
CNN is specifically trained to be *invariant* to exactly this kind of subtle
perturbation, which is why a standard transfer-learning classifier applied
directly to watermarked/attacked images tends to see no usable signal at all
(chance-level accuracy). Two things fix this:

1. **Classical extraction is blind and robust by construction.** We embed
   using Quantization Index Modulation (QIM) in a level-2 DWT detail
   subband, with adaptive step size and repetition coding across many DCT
   blocks. This alone recovers the watermark with high accuracy under
   moderate attacks, with no learning required.
2. **The CNN is trained from scratch on residual/high-frequency content**,
   not on raw pixels through an ImageNet-pretrained backbone. A fixed
   high-pass filter bank (Laplacian/Sobel style, similar to steganalysis
   "SRM" filters) is applied before the first learned layer, so the network
   sees the noise-like residual where the watermark lives instead of being
   biased toward large-scale semantic content.

## Project layout

```
watermark_project/
├── config.py              # all tunable parameters
├── main.py                # CLI entry point
├── dataset.py              # folder scanning + PyTorch Dataset
├── attacks.py               # apply_attacks(): JPEG/noise/blur/resize/crop/rotate/etc.
├── cnn_detector.py           # WatermarkCNNDetector (presence + bits heads)
├── train.py                   # train_cnn_detector()
├── evaluate.py                  # evaluate_pipeline(): PSNR/SSIM/NC/bit-acc/CNN acc
├── watermark/
│   ├── embed.py                 # embed_watermark()
│   └── extract.py               # extract_watermark()
├── utils/
│   ├── dwt.py                    # custom 2D Haar DWT/IDWT (numpy only)
│   ├── dct_utils.py                # block-DCT helpers (OpenCV)
│   └── metrics.py                  # PSNR, SSIM, NC, bit accuracy
├── requirements.txt
└── README.md
```

## Expected dataset layout

Put your **clean, unwatermarked** source images here (one folder per
user/class — this defines the watermark payload, i.e. each folder's index
becomes the embedded user ID):

```
dataset/
├── User_001/*.jpg
├── User_002/*.jpg
...
├── User_010/*.jpg
```

`attacked_dataset/` (if you already have one) is treated as a reference /
optional evaluation set — the pipeline generates its own attacked copies
from freshly watermarked images so ground-truth labels are always known.

## How to run

```bash
pip install -r requirements.txt

# 1. Embed each user's ID as a watermark into their images -> watermarked/
python main.py embed

# 2. Generate attacked copies of the watermarked images -> attacks/
python main.py attack

# 3. Train the CNN detector on (clean-watermarked, attacked-watermarked,
#    unwatermarked) triplets -> models/watermark_cnn_detector.pth
python main.py train

# 4. Full evaluation: PSNR, SSIM, classical bit-accuracy/NC per attack type,
#    and CNN presence/bit-accuracy per attack type -> evaluation_summary.json
python main.py evaluate

# Or run everything in sequence:
python main.py all
```

## Key functions (importable directly)

```python
from watermark.embed import embed_watermark
from watermark.extract import extract_watermark, user_id_to_bits, bits_to_user_id
from attacks import apply_attacks
from train import train_cnn_detector
from evaluate import evaluate_pipeline

bits = user_id_to_bits(3)                  # -> 8-bit array for user #3
watermarked = embed_watermark(image, bits)  # image: HxWx3 uint8 BGR
attacked = apply_attacks(watermarked, "jpeg_compression")
recovered_bits = extract_watermark(attacked)   # blind, no original needed
```

## Tuning robustness vs. imperceptibility vs. capacity

All in `config.py`:
- `REPETITION` (higher = more robust, more visible, needs bigger images)
- `BASE_QUANT_STEP` / `MIN_QUANT_STEP` / `MAX_QUANT_STEP` (QIM strength)
- `EMBED_SUBBAND` ("LH" or "HL" — try both, pick whichever gives better
  PSNR/robustness tradeoff on your images)
- `IMG_SIZE` (bigger images -> more DCT blocks available -> can afford more
  repetition without exceeding capacity)

## Honest expectations

- Classical QIM extraction alone typically holds up very well against mild
  JPEG/noise/blur/brightness attacks and degrades under aggressive
  cropping/rotation (geometric attacks desynchronize block positions —a
  known limitation of block-based schemes; see "Extending robustness"
  below).
- The CNN detector is trained specifically to recover accuracy in exactly
  the attack conditions it's trained on, and generally recovers bit-accuracy
  the classical decoder loses under harder attacks — but it can't work
  miracles under attacks so severe the watermark information is genuinely
  destroyed (e.g. a large center crop that removes most embedded blocks).
- Report both classical and CNN metrics per attack type (that's what
  `evaluate_pipeline()` gives you) rather than a single blended number, so
  you can see exactly where the system is strong vs. weak.

## Extending robustness further (not implemented here, natural next steps)

- Add a synchronization/template step (e.g. embed a known pilot pattern) to
  recover from rotation/scaling/cropping by re-aligning before extraction.
- Increase `REPETITION` and/or `IMG_SIZE` if your images can tolerate it.
- Add more attack variety and randomized attack *strength* into CNN training
  data so it generalizes to attack severities beyond what's hardcoded here.
