"""
part_b_model.py — Custom CNN Architecture  (Part B · 25%)
===========================================================
WID3011 Individual Assignment — Malaysian Product CNN

Architecture Overview
─────────────────────
MalaysianFoodNet: 4 convolutional blocks + classification head

Input  →  Block1  →  Block2  →  Block3  →  Block4  →  GAP  →  FC  →  Softmax
224×224   112×112   56×56     28×28     14×14     1×1     512     5

Each ConvBlock contains:
  Conv2d → BatchNorm2d → ReLU → Conv2d → BatchNorm2d → ReLU → MaxPool2d
  (double-conv design, like VGG, gives more depth without too many pools)

Design choices documented for the report:
  - Doubling filters per block (32→64→128→256) — standard pyramid
  - Batch Normalisation after every conv — stabilises training
  - Global Average Pooling instead of Flatten — reduces overfitting
  - Dropout(0.5) before final FC — regularisation
  - No bias in Conv when followed by BN (saves params, no benefit)
"""

import sys
from pathlib import Path
from typing import List, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from utils import CONFIG, count_parameters, receptive_field_analysis


# ══════════════════════════════════════════════
# 1.  BUILDING BLOCKS
# ══════════════════════════════════════════════

class DoubleConvBlock(nn.Module):
    """
    Two consecutive Conv→BN→ReLU operations followed by MaxPool.

    This "double conv" pattern gives the same receptive field growth
    as a single larger kernel but with more non-linearity and fewer
    parameters (two 3×3 convs ≈ one 5×5 conv in receptive field,
    but 2×9×C² params vs 25×C² params).

    Architecture per block:
        Conv2d(in, out, 3, padding=1, bias=False)
        BatchNorm2d(out)
        ReLU(inplace=True)
        Conv2d(out, out, 3, padding=1, bias=False)
        BatchNorm2d(out)
        ReLU(inplace=True)
        MaxPool2d(2, 2)   ← halves spatial dimensions
    """

    def __init__(
        self,
        in_channels:  int,
        out_channels: int,
        pool:         bool = True,     # set False for last block if using GAP
    ):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels,  out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# ══════════════════════════════════════════════
# 2.  MAIN MODEL
# ══════════════════════════════════════════════

class MalaysianFoodNet(nn.Module):
    """
    Custom CNN for Malaysian food / product classification.

    Layer Summary (input 224×224×3):
    ┌─────────────────────────────────────────────────────────────────┐
    │ Block 1  │ Conv×2(3→32)   + MaxPool  │ Output: 112×112×32      │
    │ Block 2  │ Conv×2(32→64)  + MaxPool  │ Output:  56× 56×64      │
    │ Block 3  │ Conv×2(64→128) + MaxPool  │ Output:  28× 28×128     │
    │ Block 4  │ Conv×2(128→256)+ MaxPool  │ Output:  14× 14×256     │
    │ GAP      │ AdaptiveAvgPool(1×1)      │ Output:   1×  1×256     │
    │ Dropout  │ p=0.5                     │                          │
    │ FC1      │ 256 → 512, ReLU           │                          │
    │ Dropout  │ p=0.3                     │                          │
    │ FC2      │ 512 → num_classes         │ Output: logits           │
    └─────────────────────────────────────────────────────────────────┘

    Receptive field after each block (3×3 conv, stride 1, with MaxPool stride 2):
        Block 1: RF = 10
        Block 2: RF = 26
        Block 3: RF = 58
        Block 4: RF = 122
    (See rf_report() for full analysis)
    """

    def __init__(self, num_classes: int = CONFIG["num_classes"]):
        super().__init__()
        self.num_classes = num_classes

        # ── Convolutional Backbone ──────────────────
        self.block1 = DoubleConvBlock(3,   32,  pool=True)   # 224 → 112
        self.block2 = DoubleConvBlock(32,  64,  pool=True)   # 112 →  56
        self.block3 = DoubleConvBlock(64,  128, pool=True)   #  56 →  28
        self.block4 = DoubleConvBlock(128, 256, pool=True)   #  28 →  14

        # ── Classification Head ─────────────────────
        self.gap      = nn.AdaptiveAvgPool2d(1)              # → 1×1×256
        self.dropout1 = nn.Dropout(p=0.5)
        self.fc1      = nn.Linear(256, 512)
        self.dropout2 = nn.Dropout(p=0.3)
        self.fc2      = nn.Linear(512, num_classes)

        # Weight initialisation (He init for ReLU networks)
        self._initialise_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)   # flatten: (B, 256)
        x = self.dropout1(x)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)              # raw logits (no softmax — handled by loss)
        return x

    def _initialise_weights(self):
        """He (Kaiming) uniform init for Conv layers; Xavier for Linear."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    # ── Grad-CAM hook: expose block4's last conv ──
    def get_gradcam_target_layer(self) -> str:
        """Returns the named layer to attach Grad-CAM hooks to."""
        return "block4.block.3"      # second Conv in Block 4


# ══════════════════════════════════════════════
# 3.  ARCHITECTURE REPORT  (for Part B write-up)
# ══════════════════════════════════════════════

def architecture_report(model: MalaysianFoodNet) -> None:
    """
    Print a formatted report covering:
      - Layer-by-layer output shapes
      - Parameter count per block
      - Receptive field analysis
    Paste this output directly into your Part B report.
    """

    print("\n" + "="*70)
    print("  PART B — CUSTOM CNN ARCHITECTURE REPORT")
    print("  MalaysianFoodNet")
    print("="*70)

    # ── Layer shapes ──────────────────────────────
    print("\n[1] LAYER OUTPUT SHAPES  (batch_size=1, input=224×224×3)\n")
    print(f"  {'Layer':<30} {'Output Shape':<25} {'# Params':>12}")
    print(f"  {'─'*30} {'─'*25} {'─'*12}")

    device   = next(model.parameters()).device   # match model's device
    dummy    = torch.zeros(1, 3, 224, 224).to(device)
    hooks    = []
    layer_info = []

    def make_hook(name):
        def hook(module, inp, out):
            n_params = sum(p.numel() for p in module.parameters())
            layer_info.append((name, tuple(out.shape), n_params))
        return hook

    named_layers = [
        ("Block 1 (Conv×2 + Pool)",  model.block1),
        ("Block 2 (Conv×2 + Pool)",  model.block2),
        ("Block 3 (Conv×2 + Pool)",  model.block3),
        ("Block 4 (Conv×2 + Pool)",  model.block4),
        ("Global Avg Pool",           model.gap),
        ("FC1 (256→512, ReLU)",       model.fc1),
        ("FC2 (512→num_classes)",     model.fc2),
    ]

    for name, layer in named_layers:
        h = layer.register_forward_hook(make_hook(name))
        hooks.append(h)

    with torch.no_grad():
        _ = model(dummy)

    for h in hooks:
        h.remove()

    for name, shape, n_params in layer_info:
        shape_str = "×".join(str(s) for s in shape[1:])   # drop batch dim
        print(f"  {name:<30} {shape_str:<25} {n_params:>12,}")

    # ── Total params ──────────────────────────────
    print()
    param_info = count_parameters(model)

    # ── Conv layer configs for RF analysis ────────
    # Each entry = one Conv2d in sequence (stride 1 inside block, stride 2 from pool)
    # We model MaxPool(2,2) as a conv with kernel=2, stride=2
    layer_configs = [
        # Block 1
        {"kernel": 3, "stride": 1, "dilation": 1},   # conv1a
        {"kernel": 3, "stride": 1, "dilation": 1},   # conv1b
        {"kernel": 2, "stride": 2, "dilation": 1},   # maxpool1
        # Block 2
        {"kernel": 3, "stride": 1, "dilation": 1},   # conv2a
        {"kernel": 3, "stride": 1, "dilation": 1},   # conv2b
        {"kernel": 2, "stride": 2, "dilation": 1},   # maxpool2
        # Block 3
        {"kernel": 3, "stride": 1, "dilation": 1},   # conv3a
        {"kernel": 3, "stride": 1, "dilation": 1},   # conv3b
        {"kernel": 2, "stride": 2, "dilation": 1},   # maxpool3
        # Block 4
        {"kernel": 3, "stride": 1, "dilation": 1},   # conv4a
        {"kernel": 3, "stride": 1, "dilation": 1},   # conv4b
        {"kernel": 2, "stride": 2, "dilation": 1},   # maxpool4
    ]
    rfs = receptive_field_analysis(layer_configs)

    print("\n[2] RECEPTIVE FIELD ANALYSIS\n")
    print(f"  {'Layer':<30} {'RF (pixels)':>12}")
    print(f"  {'─'*30} {'─'*12}")
    labels = [
        "Block1 Conv1", "Block1 Conv2", "Block1 MaxPool",
        "Block2 Conv1", "Block2 Conv2", "Block2 MaxPool",
        "Block3 Conv1", "Block3 Conv2", "Block3 MaxPool",
        "Block4 Conv1", "Block4 Conv2", "Block4 MaxPool",
    ]
    for label, rf in zip(labels, rfs):
        print(f"  {label:<30} {rf:>12}")

    print(f"\n  After Block 4, each feature map cell 'sees' a {rfs[-1]}×{rfs[-1]}")
    print(f"  pixel region of the original 224×224 input.")

    # ── Conv parameter formula breakdown ──────────
    print("\n[3] PARAMETER COUNT FORMULA  (Conv layers only)\n")
    print("  Formula: params = (k×k × C_in + 1_bias) × C_out")
    print("           With BN: bias=False → params = k×k × C_in × C_out\n")

    conv_specs = [
        ("Block1 Conv1", 3,   3,  32), ("Block1 Conv2", 3,  32,  32),
        ("Block2 Conv1", 3,  32,  64), ("Block2 Conv2", 3,  64,  64),
        ("Block3 Conv1", 3,  64, 128), ("Block3 Conv2", 3, 128, 128),
        ("Block4 Conv1", 3, 128, 256), ("Block4 Conv2", 3, 256, 256),
    ]
    print(f"  {'Layer':<20} {'k':<4} {'C_in':<6} {'C_out':<6} {'Params':>10}")
    print(f"  {'─'*20} {'─'*4} {'─'*6} {'─'*6} {'─'*10}")
    for name, k, c_in, c_out in conv_specs:
        p = k * k * c_in * c_out
        print(f"  {name:<20} {k:<4} {c_in:<6} {c_out:<6} {p:>10,}")

    print("\n" + "="*70)


# ══════════════════════════════════════════════
# 4.  QUICK SANITY CHECK
# ══════════════════════════════════════════════

if __name__ == "__main__":
    model = MalaysianFoodNet(num_classes=CONFIG["num_classes"])
    architecture_report(model)

    # Forward pass smoke test
    dummy = torch.randn(4, 3, 224, 224)   # batch of 4
    out   = model(dummy)
    print(f"\nSmoke test — output shape: {out.shape}")   # expect (4, 5)
    assert out.shape == (4, CONFIG["num_classes"]), "Shape mismatch!"
    print("✓  Forward pass OK")
