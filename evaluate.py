"""
evaluate_pipeline(): runs the full embed -> attack -> extract (classical) and
embed -> attack -> CNN-detect pipelines over the dataset, and reports:
  - PSNR / SSIM        (imperceptibility of watermarking itself, no attack)
  - Bit accuracy / NC   (classical QIM extraction, per attack type)
  - CNN presence + bit accuracy (per attack type)
"""

import os
import json

import numpy as np
import cv2
import torch

import config
from dataset import scan_dataset, load_and_resize, build_watermarked_dataset
from watermark.embed import embed_watermark
from watermark.extract import extract_watermark, user_id_to_bits
from attacks import apply_attacks, ATTACK_NAMES
from utils.metrics import psnr, ssim, normalized_correlation, bit_accuracy
from cnn_detector import WatermarkCNNDetector


def evaluate_pipeline(dataset_root: str = None, model_path: str = None, device: str = None):
    dataset_root = dataset_root or config.DATASET_ROOT
    model_path = model_path or os.path.join(config.OUTPUT_MODELS_DIR, "watermark_cnn_detector.pth")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    samples, user_folders = scan_dataset(dataset_root)
    print(f"Evaluating on {len(samples)} images across {len(user_folders)} users.\n")

    model = None
    if os.path.exists(model_path):
        model = WatermarkCNNDetector().to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        print(f"Loaded CNN detector from {model_path}\n")
    else:
        print(f"WARNING: no trained CNN found at {model_path}. Skipping CNN evaluation.\n")

    results = {
        "imperceptibility": {"psnr": [], "ssim": []},
        "classical_extraction": {name: {"bit_acc": [], "nc": []} for name in ATTACK_NAMES},
        "cnn_detection": {name: {"presence_correct": 0, "presence_total": 0, "bit_acc": []} for name in ATTACK_NAMES},
    }

    for path, user_id, folder in samples:
        image = load_and_resize(path)
        bits_true = user_id_to_bits(user_id)

        watermarked = embed_watermark(image, bits_true)

        # Imperceptibility (no attack)
        results["imperceptibility"]["psnr"].append(psnr(image, watermarked))
        gray_orig = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray_wm = cv2.cvtColor(watermarked, cv2.COLOR_BGR2GRAY)
        results["imperceptibility"]["ssim"].append(ssim(gray_orig, gray_wm))

        for attack_name in ATTACK_NAMES:
            attacked = apply_attacks(watermarked, attack_name)

            # Classical blind extraction
            bits_pred = extract_watermark(attacked)
            results["classical_extraction"][attack_name]["bit_acc"].append(bit_accuracy(bits_true, bits_pred))
            results["classical_extraction"][attack_name]["nc"].append(normalized_correlation(bits_true, bits_pred))

            # CNN detection
            if model is not None:
                tensor = _to_cnn_tensor(attacked, device)
                with torch.no_grad():
                    presence_logit, bits_logits = model(tensor)
                    presence_pred = (torch.sigmoid(presence_logit) > 0.5).float().item()
                    bits_pred_cnn = (torch.sigmoid(bits_logits) > 0.5).float().cpu().numpy().squeeze()

                results["cnn_detection"][attack_name]["presence_total"] += 1
                results["cnn_detection"][attack_name]["presence_correct"] += int(presence_pred == 1.0)
                results["cnn_detection"][attack_name]["bit_acc"].append(bit_accuracy(bits_true, bits_pred_cnn))

    _print_summary(results)
    _save_summary(results)
    return results


def _to_cnn_tensor(bgr_image: np.ndarray, device) -> torch.Tensor:
    size = config.CNN_INPUT_SIZE
    image = cv2.resize(bgr_image, (size, size), interpolation=cv2.INTER_LINEAR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(device)
    return tensor


def _print_summary(results):
    print("\n================= IMPERCEPTIBILITY =================")
    print(f"Mean PSNR: {np.mean(results['imperceptibility']['psnr']):.2f} dB")
    print(f"Mean SSIM: {np.mean(results['imperceptibility']['ssim']):.4f}")

    print("\n========== CLASSICAL (QIM) EXTRACTION ROBUSTNESS ==========")
    for attack_name, vals in results["classical_extraction"].items():
        print(
            f"{attack_name:24s} bit_acc={np.mean(vals['bit_acc'])*100:6.2f}%  "
            f"NC={np.mean(vals['nc']):.4f}"
        )

    print("\n========== CNN DETECTOR ROBUSTNESS ==========")
    for attack_name, vals in results["cnn_detection"].items():
        if vals["presence_total"] == 0:
            continue
        presence_acc = 100 * vals["presence_correct"] / vals["presence_total"]
        bit_acc = 100 * np.mean(vals["bit_acc"]) if vals["bit_acc"] else float("nan")
        print(f"{attack_name:24s} presence_acc={presence_acc:6.2f}%  bit_acc={bit_acc:6.2f}%")


def _save_summary(results, path="evaluation_summary.json"):
    serializable = {
        "imperceptibility": {
            "psnr_mean": float(np.mean(results["imperceptibility"]["psnr"])),
            "ssim_mean": float(np.mean(results["imperceptibility"]["ssim"])),
        },
        "classical_extraction": {
            name: {
                "bit_acc_mean": float(np.mean(v["bit_acc"])),
                "nc_mean": float(np.mean(v["nc"])),
            }
            for name, v in results["classical_extraction"].items()
        },
        "cnn_detection": {
            name: {
                "presence_acc": (100 * v["presence_correct"] / v["presence_total"]) if v["presence_total"] else None,
                "bit_acc_mean": float(np.mean(v["bit_acc"])) if v["bit_acc"] else None,
            }
            for name, v in results["cnn_detection"].items()
        },
    }
    with open(path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\nSaved evaluation summary to {path}")


if __name__ == "__main__":
    evaluate_pipeline()
