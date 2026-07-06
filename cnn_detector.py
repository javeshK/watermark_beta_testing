"""
CNN-based watermark detector.

Design rationale (important, and the reason this differs from a standard
ImageNet-transfer-learning classifier):

  A DWT/DCT+QIM watermark is a *low-amplitude, high-frequency, statistical*
  signal, not a semantic/object-level feature. Generic ImageNet-pretrained
  CNNs are explicitly trained to be INVARIANT to exactly this kind of subtle
  perturbation -- so transfer learning from them tends to throw the very
  signal we want to detect. Instead, this network:

    1. Starts with a fixed high-pass residual layer (a small bank of
       Laplacian/high-frequency kernels, similar to SRM filters used in
       steganalysis/forensics) that suppresses low-frequency image content
       and emphasizes the noise-like residual where the watermark lives.
    2. Is trained FROM SCRATCH (no pretrained weights) on [0,1]-scaled
       pixels, not ImageNet-normalized ones.
    3. Uses strided convolutions (not aggressive pooling) early on, to avoid
       further destroying high-frequency detail.

Two output heads:
    - presence: sigmoid, is a watermark present at all?
    - bits: per-bit sigmoid, the (soft) recovered payload bits.
"""

import torch
import torch.nn as nn
import numpy as np

import config


def _make_highpass_kernels():
    """A small fixed bank of high-pass filters (Laplacian-like + directional
    derivatives), one per input channel replicated. Not learned -- this bakes
    in an inductive bias toward high-frequency/noise-residual content."""
    kernels = [
        np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float32),   # Laplacian
        np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float32),  # stronger Laplacian
        np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32),   # Sobel-x
        np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32),   # Sobel-y
    ]
    stacked = np.stack(kernels)  # (4, 3, 3)
    return stacked


class HighPassResidual(nn.Module):
    """Fixed (non-trainable) high-pass filter bank applied per RGB channel."""

    def __init__(self):
        super().__init__()
        base_kernels = _make_highpass_kernels()  # (K, 3, 3)
        num_kernels = base_kernels.shape[0]

        # Apply each of the K filters to each of the 3 input channels
        # independently (grouped conv), producing K*3 output channels.
        weight = np.zeros((num_kernels * 3, 1, 3, 3), dtype=np.float32)
        for k in range(num_kernels):
            for c in range(3):
                weight[k * 3 + c, 0] = base_kernels[k]

        self.conv = nn.Conv2d(3, num_kernels * 3, kernel_size=3, padding=1, groups=1, bias=False)
        # Build full weight tensor matching (out_channels, in_channels, k, k)
        full_weight = torch.zeros(num_kernels * 3, 3, 3, 3)
        for k in range(num_kernels):
            for c in range(3):
                full_weight[k * 3 + c, c] = torch.from_numpy(base_kernels[k])
        self.conv.weight = nn.Parameter(full_weight, requires_grad=False)

    def forward(self, x):
        return self.conv(x)


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class WatermarkCNNDetector(nn.Module):
    def __init__(self, payload_bits: int = None):
        super().__init__()
        payload_bits = payload_bits or config.PAYLOAD_BITS

        self.highpass = HighPassResidual()          # 3 -> 12 channels, fixed
        self.stem = nn.Sequential(
            nn.Conv2d(12 + 3, 32, kernel_size=3, stride=1, padding=1),  # residual + raw RGB
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        self.stage1 = ConvBlock(32, 64, stride=2)     # 224 -> 112
        self.stage2 = ConvBlock(64, 128, stride=2)    # 112 -> 56
        self.stage3 = ConvBlock(128, 256, stride=2)   # 56 -> 28
        self.stage4 = ConvBlock(256, 256, stride=2)   # 28 -> 14

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.presence_head = nn.Sequential(
            nn.Linear(256, 64), nn.ReLU(inplace=True), nn.Linear(64, 1)
        )
        self.bits_head = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Linear(128, payload_bits)
        )

    def forward(self, x):
        residual = self.highpass(x)
        combined = torch.cat([residual, x], dim=1)

        feat = self.stem(combined)
        feat = self.stage1(feat)
        feat = self.stage2(feat)
        feat = self.stage3(feat)
        feat = self.stage4(feat)
        feat = self.pool(feat).flatten(1)

        presence_logit = self.presence_head(feat).squeeze(-1)
        bits_logits = self.bits_head(feat)

        return presence_logit, bits_logits
