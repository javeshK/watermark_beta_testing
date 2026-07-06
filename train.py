"""
train_cnn_detector(): trains WatermarkCNNDetector on the triplet dataset
(clean watermarked / attacked watermarked / unwatermarked original).

Loss = BCE(presence) + presence_mask * BCE(bits)
  -- the bits loss is only applied where a watermark is actually present
     (masked by the ground-truth presence label), since bits are meaningless
     for unwatermarked images.

This version adds, on top of the original:
  - MPS (Apple Silicon GPU) support alongside CUDA/CPU
  - LR warmup before the cosine schedule
  - Label smoothing on the presence target
  - Early stopping on a combined presence+bit validation score
  - Checkpointing on that same combined score (instead of presence-only)
  - Optional gradient accumulation for larger effective batch sizes
"""

import os

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

import config
from cnn_detector import WatermarkCNNDetector
from dataset import build_watermarked_dataset, WatermarkDetectionDataset


def get_device():
    if torch.backends.mps.is_available():
        print("MPS (Apple Silicon GPU) available. Using MPS.")
        return torch.device("mps")
    if torch.cuda.is_available():
        print(f"CUDA available. Using {torch.cuda.device_count()} GPU(s).")
        return torch.device("cuda")
    print("No GPU backend available. Using CPU.")
    return torch.device("cpu")


def _smooth_presence_labels(labels: torch.Tensor, eps: float) -> torch.Tensor:
    """0 -> eps/2, 1 -> 1 - eps/2. No-op if eps == 0."""
    if eps <= 0:
        return labels
    return labels * (1 - eps) + 0.5 * eps


def _make_scheduler(optimizer, epochs, warmup_epochs, base_lr):
    """Linear warmup for `warmup_epochs`, then cosine decay for the rest."""
    warmup_epochs = max(0, min(warmup_epochs, epochs - 1)) if epochs > 1 else 0
    cosine_epochs = max(1, epochs - warmup_epochs)
    cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cosine_epochs)

    if warmup_epochs == 0:
        return cosine, None

    warmup = optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1e-3, end_factor=1.0, total_iters=warmup_epochs
    )
    return optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
    ), warmup_epochs


def _get_curriculum_stage(epoch: int, total_epochs: int, curriculum):
    """Returns (stage_index, quant_step) for the given epoch, or (None, None)
    if no curriculum is configured."""
    if not curriculum:
        return None, None
    epoch_frac = epoch / max(total_epochs, 1)
    stage_idx = 0
    for i, (start_frac, _) in enumerate(curriculum):
        if epoch_frac >= start_frac:
            stage_idx = i
    return stage_idx, curriculum[stage_idx][1]


def _build_loaders(dataset_root, batch_size, num_workers):
    """(Re-)embeds the dataset at whatever config.BASE_QUANT_STEP currently
    is, then builds fresh train/val DataLoaders over it."""
    samples = build_watermarked_dataset(dataset_root)
    full_dataset = WatermarkDetectionDataset(samples)
    n_total = len(full_dataset)
    n_train = int(0.8 * n_total)
    n_val = n_total - n_train
    generator = torch.Generator().manual_seed(config.SEED)
    train_ds, val_ds = random_split(full_dataset, [n_train, n_val], generator=generator)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, val_loader, n_train, n_val


def train_cnn_detector(dataset_root: str = None, epochs: int = None, batch_size: int = None):
    device = get_device()
    epochs = epochs or config.EPOCHS
    batch_size = batch_size or config.BATCH_SIZE
    warmup_epochs = getattr(config, "WARMUP_EPOCHS", 0)
    label_smoothing = getattr(config, "LABEL_SMOOTHING", 0.0)
    early_stop_patience = getattr(config, "EARLY_STOP_PATIENCE", 0)
    accum_steps = max(1, getattr(config, "GRAD_ACCUM_STEPS", 1))
    num_workers = getattr(config, "NUM_WORKERS_MPS", 0)
    curriculum = getattr(config, "QUANT_STEP_CURRICULUM", None)
    # Preserve the user's real deploy-time quant step so we can restore it
    # after training, since curriculum stages temporarily override it.
    deploy_quant_step = config.BASE_QUANT_STEP

    print(f"\nDevice: {device} | Batch size: {batch_size} (effective {batch_size * accum_steps}) "
          f"| Epochs: {epochs} | Warmup: {warmup_epochs} | Label smoothing: {label_smoothing} "
          f"| Early stop patience: {early_stop_patience}")
    if curriculum:
        print(f"Quant-step curriculum enabled: {curriculum}")

    model = WatermarkCNNDetector().to(device)
    optimizer = optim.Adam(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    scheduler, _ = _make_scheduler(optimizer, epochs, warmup_epochs, config.LR)

    presence_criterion = nn.BCEWithLogitsLoss()
    bits_criterion = nn.BCEWithLogitsLoss(reduction="none")

    os.makedirs(config.OUTPUT_MODELS_DIR, exist_ok=True)
    best_combined_score = -1.0
    epochs_since_improvement = 0

    train_loader, val_loader = None, None
    current_stage = None

    try:
        for epoch in range(epochs):
            stage_idx, quant_step = _get_curriculum_stage(epoch, epochs, curriculum)

            if stage_idx != current_stage:
                current_stage = stage_idx
                if curriculum:
                    config.BASE_QUANT_STEP = quant_step
                    print(f"\n=== Curriculum stage {stage_idx}: re-embedding dataset "
                          f"at BASE_QUANT_STEP={quant_step} ===")
                else:
                    print("\n=== Step 1: embedding watermarks into dataset ===")

                train_loader, val_loader, n_train, n_val = _build_loaders(
                    dataset_root, batch_size, num_workers
                )
                print(f"Training examples: {n_train} | Validation examples: {n_val}")

            model.train()
            running_loss = 0.0
            correct_presence, total = 0, 0

            optimizer.zero_grad(set_to_none=True)
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", unit="batch")
            for step, (images, presence_labels, bits_labels) in enumerate(pbar):
                images = images.to(device)
                presence_labels = presence_labels.to(device)
                bits_labels = bits_labels.to(device)

                presence_logits, bits_logits = model(images)

                smoothed_presence = _smooth_presence_labels(presence_labels, label_smoothing)
                loss_presence = presence_criterion(presence_logits, smoothed_presence)

                per_bit_loss = bits_criterion(bits_logits, bits_labels)  # (B, PAYLOAD_BITS)
                mask = presence_labels.unsqueeze(1)  # only count bits loss where watermark present
                loss_bits = (per_bit_loss * mask).sum() / mask.sum().clamp(min=1.0)

                loss = loss_presence + loss_bits
                (loss / accum_steps).backward()

                is_last_batch = (step + 1) == len(train_loader)
                if (step + 1) % accum_steps == 0 or is_last_batch:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                running_loss += loss.item()
                preds = (torch.sigmoid(presence_logits) > 0.5).float()
                correct_presence += (preds == presence_labels).sum().item()
                total += presence_labels.size(0)

                pbar.set_postfix(loss=f"{loss.item():.4f}", presence_acc=f"{100*correct_presence/total:.2f}%")

            scheduler.step()

            val_acc, val_bit_acc = _evaluate(model, val_loader, device)
            # Combined score used for checkpointing/early stopping so a model that's
            # great at presence-detection but poor at bit-recovery (or vice versa)
            # doesn't get saved as "best" when the other head is what you actually
            # care about in production.
            combined_score = (val_acc + val_bit_acc) / 2.0

            print(
                f"Epoch [{epoch+1}/{epochs}] Loss: {running_loss:.4f} "
                f"Train presence acc: {100*correct_presence/total:.2f}% "
                f"Val presence acc: {val_acc:.2f}% Val bit acc: {val_bit_acc:.2f}% "
                f"Combined: {combined_score:.2f}% LR: {scheduler.get_last_lr()[0]:.2e}"
            )

            # Only start early-stopping/checkpoint tracking once we're on the
            # final curriculum stage (deploy-time quant step) -- combined
            # scores from earlier, easier stages aren't comparable and
            # shouldn't count toward "best" or patience.
            on_final_stage = (not curriculum) or (current_stage == len(curriculum) - 1)

            if on_final_stage:
                if combined_score > best_combined_score:
                    best_combined_score = combined_score
                    epochs_since_improvement = 0
                    torch.save(model.state_dict(), os.path.join(config.OUTPUT_MODELS_DIR, "watermark_cnn_detector.pth"))
                    print(f"  -> New best combined score ({combined_score:.2f}%). Checkpoint saved.")
                else:
                    epochs_since_improvement += 1

                if early_stop_patience and epochs_since_improvement >= early_stop_patience:
                    print(
                        f"\nEarly stopping: no improvement in combined score for "
                        f"{early_stop_patience} epochs (best={best_combined_score:.2f}%)."
                    )
                    break
    finally:
        # Always leave config restored to the user's real deploy-time strength,
        # regardless of which curriculum stage training stopped on.
        config.BASE_QUANT_STEP = deploy_quant_step

    print(f"\nTraining complete. Best validation combined score: {best_combined_score:.2f}%")
    print(f"Model saved to {os.path.join(config.OUTPUT_MODELS_DIR, 'watermark_cnn_detector.pth')}")
    return model


def _evaluate(model, loader, device):
    model.eval()
    correct_presence, total = 0, 0
    bit_correct, bit_total = 0, 0

    with torch.no_grad():
        for images, presence_labels, bits_labels in loader:
            images = images.to(device)
            presence_labels = presence_labels.to(device)
            bits_labels = bits_labels.to(device)

            presence_logits, bits_logits = model(images)
            preds = (torch.sigmoid(presence_logits) > 0.5).float()
            correct_presence += (preds == presence_labels).sum().item()
            total += presence_labels.size(0)

            watermark_mask = presence_labels.bool()
            if watermark_mask.any():
                bit_preds = (torch.sigmoid(bits_logits[watermark_mask]) > 0.5).float()
                bit_correct += (bit_preds == bits_labels[watermark_mask]).sum().item()
                bit_total += bit_preds.numel()

    val_acc = 100 * correct_presence / max(total, 1)
    val_bit_acc = 100 * bit_correct / max(bit_total, 1)
    return val_acc, val_bit_acc


if __name__ == "__main__":
    train_cnn_detector()