"""
Command-line entry point.

Usage:
    python main.py embed        # embed watermarks into dataset/, save to watermarked/
    python main.py attack       # apply all attacks to watermarked/, save to attacks/
    python main.py train        # train the CNN detector
    python main.py evaluate     # full evaluation (PSNR/SSIM/NC/bit-acc/CNN accuracy)
    python main.py all          # run embed -> attack -> train -> evaluate in sequence
"""

import argparse
import os

import cv2

import config
from dataset import build_watermarked_dataset, scan_dataset, load_and_resize
from watermark.extract import user_id_to_bits
from attacks import apply_attacks, ATTACK_NAMES
from train import train_cnn_detector
from evaluate import evaluate_pipeline


def cmd_embed():
    build_watermarked_dataset()


def cmd_attack():
    os.makedirs(config.OUTPUT_ATTACKS_DIR, exist_ok=True)
    wm_samples, _ = scan_dataset(config.OUTPUT_WATERMARKED_DIR)
    print(f"Applying attacks to {len(wm_samples)} watermarked images...")
    for path, user_id, folder in wm_samples:
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        for attack_name in ATTACK_NAMES:
            if attack_name == "none":
                continue
            attacked = apply_attacks(image, attack_name)
            out_folder = os.path.join(config.OUTPUT_ATTACKS_DIR, folder, attack_name)
            os.makedirs(out_folder, exist_ok=True)
            out_path = os.path.join(out_folder, os.path.basename(path))
            cv2.imwrite(out_path, attacked)
    print(f"Saved attacked images to '{config.OUTPUT_ATTACKS_DIR}'.")


def cmd_train():
    train_cnn_detector()


def cmd_evaluate():
    evaluate_pipeline()


def main():
    parser = argparse.ArgumentParser(description="DWT+DCT hybrid watermarking + CNN detector pipeline")
    parser.add_argument(
        "command",
        choices=["embed", "attack", "train", "evaluate", "all"],
        help="Which stage of the pipeline to run",
    )
    args = parser.parse_args()

    if args.command == "embed":
        cmd_embed()
    elif args.command == "attack":
        cmd_attack()
    elif args.command == "train":
        cmd_train()
    elif args.command == "evaluate":
        cmd_evaluate()
    elif args.command == "all":
        cmd_embed()
        cmd_attack()
        cmd_train()
        cmd_evaluate()


if __name__ == "__main__":
    main()
