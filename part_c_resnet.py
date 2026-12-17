"""
part_c_resnet.py — Transfer Learning with ResNet-50  (Part C · 25%)
====================================================================
WID3011 Individual Assignment — Malaysian Product CNN

What this file covers
─────────────────────
1. Load pre-trained ResNet-50 (ImageNet weights)
2. Selective layer unfreezing strategy (with justification)
3. Replace final FC layer for 5-class output
4. Separate parameter groups with different learning rates
   (lower LR for frozen backbone, higher for new head)
5. Comparison metrics helper
6. Convergence speed analysis (epochs to reach threshold)
"""

import sys
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import torch
import torch.nn as nn
import torchvision.models as models

sys.path.insert(0, str(Path(__file__).parent))
from utils import CONFIG, LOGGER, count_parameters


# ══════════════════════════════════════════════
# 1.  RESNET-50 FACTORY
# ══════════════════════════════════════════════

def build_resnet50(
    num_classes:      int  = CONFIG["num_classes"],
    unfreeze_blocks:  List[str] = CONFIG["resnet_unfreeze_blocks"],
    dropout_p:        float = 0.4,
) -> nn.Module:
    """
    Load ImageNet-pretrained ResNet-50 and adapt it for our dataset.

    Freezing strategy
    ─────────────────
    ResNet-50 layer names:  conv1 → bn1 → layer1 → layer2 → layer3 → layer4 → fc

    We freeze everything EXCEPT the blocks listed in `unfreeze_blocks`.
    Default: unfreeze layer3, layer4, and the new fc head.

    Rationale (cite in report):
      - Early layers (conv1, layer1, layer2) learn universal features
        (edges, textures) that transfer well to food images — freeze them.
      - layer3/layer4 learn high-level semantics specific to ImageNet classes
        — fine-tuning these lets the model adapt to Malaysian food categories.
      - Using a very low LR (1e-4) prevents catastrophic forgetting of the
        pretrained representations (Yosinski et al., 2014).

    Final FC replacement
    ─────────────────────
    Original: Linear(2048, 1000)   — ImageNet 1000 classes
    Replaced: Linear(2048, 512) → Dropout → Linear(512, num_classes)
    The extra hidden layer gives more capacity for fine-tuning.
    """

    # ── Load pre-trained weights ──────────────────
    LOGGER.info("Loading ResNet-50 with ImageNet pretrained weights...")
    resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)

    # ── Step 1: Freeze ALL parameters ────────────
    for param in resnet.parameters():
        param.requires_grad = False

    # ── Step 2: Selectively unfreeze ─────────────
    LOGGER.info(f"Unfreezing blocks: {unfreeze_blocks}")
    for block_name in unfreeze_blocks:
        if block_name == "fc":
            continue    # handled separately below
        block = getattr(resnet, block_name, None)
        if block is None:
            LOGGER.warning(f"Block '{block_name}' not found in ResNet-50. Skipping.")
            continue
        for param in block.parameters():
            param.requires_grad = True

    # ── Step 3: Replace the classification head ───
    in_features = resnet.fc.in_features    # 2048

    resnet.fc = nn.Sequential(
        nn.Linear(in_features, 512),
        nn.BatchNorm1d(512),
        nn.ReLU(inplace=True),
        nn.Dropout(p=dropout_p),
        nn.Linear(512, num_classes),
    )
    # New head is always trainable
    for param in resnet.fc.parameters():
        param.requires_grad = True

    # ── Report ────────────────────────────────────
    _print_freeze_summary(resnet)
    count_parameters(resnet)

    return resnet


def _print_freeze_summary(model: nn.Module) -> None:
    """Print which top-level blocks are frozen vs trainable."""
    print("\n[ResNet-50] Freeze / Unfreeze Summary:")
    print(f"  {'Block':<15} {'Trainable?'}")
    print(f"  {'─'*15} {'─'*10}")
    for name, module in model.named_children():
        trainable = any(p.requires_grad for p in module.parameters())
        status    = "✓ Trainable" if trainable else "✗ Frozen"
        print(f"  {name:<15} {status}")
    print()


# ══════════════════════════════════════════════
# 2.  DIFFERENTIAL LEARNING RATE OPTIMISER
# ══════════════════════════════════════════════

def get_resnet_optimiser(
    model:       nn.Module,
    base_lr:     float = CONFIG["resnet_lr"],          # 1e-4 for pretrained layers
    head_lr:     float = CONFIG["resnet_lr"] * 10,     # 1e-3 for new FC head
    weight_decay: float = CONFIG["resnet_weight_decay"],
) -> torch.optim.Optimizer:
    """
    Use different learning rates for:
      - Unfrozen pretrained layers (low LR = gentle fine-tuning)
      - New classification head  (higher LR = learn faster from scratch)

    This is a standard practice for transfer learning — the pretrained
    weights are already good, so we update them carefully.
    """
    head_params      = list(model.fc.parameters())
    head_param_ids   = {id(p) for p in head_params}
    backbone_params  = [p for p in model.parameters()
                        if p.requires_grad and id(p) not in head_param_ids]

    param_groups = [
        {"params": backbone_params, "lr": base_lr,  "name": "backbone"},
        {"params": head_params,     "lr": head_lr,  "name": "head"},
    ]

    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)

    LOGGER.info(f"[Optimiser] Differential LR — backbone: {base_lr}, head: {head_lr}")
    return optimizer


# ══════════════════════════════════════════════
# 3.  COMPARISON METRICS HELPER
# ══════════════════════════════════════════════

def compute_comparison_metrics(
    history_cnn,      # TrainingHistory for Custom CNN
    history_resnet,   # TrainingHistory for ResNet-50
    threshold: float  = 0.80,    # accuracy threshold for convergence speed
) -> Dict[str, Dict]:
    """
    Compute the three comparison metrics required by Part C:
      1. Final validation accuracy
      2. Average epoch time
      3. Epochs to reach `threshold` validation accuracy

    Returns a dict ready to pass into plot_comparison_bar().
    """

    def epochs_to_threshold(val_accs: List[float], t: float) -> int:
        """Return first epoch (1-indexed) where val_acc >= t, else total epochs."""
        for i, acc in enumerate(val_accs):
            if acc >= t:
                return i + 1
        return len(val_accs)   # never reached

    cnn_epochs_to_threshold    = epochs_to_threshold(history_cnn.val_acc,    threshold)
    resnet_epochs_to_threshold = epochs_to_threshold(history_resnet.val_acc, threshold)

    results = {
        "Custom CNN": {
            "val_acc":         max(history_cnn.val_acc),
            "avg_epoch_time":  sum(history_cnn.epoch_times) / len(history_cnn.epoch_times),
            "epochs_to_80":    cnn_epochs_to_threshold,
        },
        "ResNet-50": {
            "val_acc":         max(history_resnet.val_acc),
            "avg_epoch_time":  sum(history_resnet.epoch_times) / len(history_resnet.epoch_times),
            "epochs_to_80":    resnet_epochs_to_threshold,
        },
    }

    # Pretty-print for report table
    print("\n" + "="*60)
    print("  PART C — MODEL COMPARISON TABLE")
    print("="*60)
    print(f"  {'Metric':<35} {'Custom CNN':>12} {'ResNet-50':>12}")
    print(f"  {'─'*35} {'─'*12} {'─'*12}")
    metrics_display = [
        ("Final Val Accuracy (%)",   "val_acc",        100),
        ("Avg Epoch Time (s)",        "avg_epoch_time", 1),
        (f"Epochs to {threshold*100:.0f}% Val Acc", "epochs_to_80",   1),
    ]
    for label, key, scale in metrics_display:
        cnn_v    = results["Custom CNN"][key] * scale
        resnet_v = results["ResNet-50"][key]  * scale
        winner   = "←" if resnet_v > cnn_v else ("←" if key == "avg_epoch_time" and resnet_v < cnn_v else "")
        print(f"  {label:<35} {cnn_v:>12.2f} {resnet_v:>12.2f}  {winner}")

    print("="*60)
    print("\n  Interpretation guide:")
    print("  • Higher val_acc = better model quality")
    print("  • Lower avg_epoch_time = faster training per epoch")
    print(f"  • Lower epochs_to_{threshold*100:.0f} = faster convergence\n")

    return results


# ══════════════════════════════════════════════
# 4.  SANITY CHECK
# ══════════════════════════════════════════════

if __name__ == "__main__":
    model = build_resnet50(num_classes=CONFIG["num_classes"])

    dummy = torch.randn(4, 3, 224, 224)
    out   = model(dummy)
    print(f"\nSmoke test — output shape: {out.shape}")
    assert out.shape == (4, CONFIG["num_classes"]), "Shape mismatch!"
    print("✓  ResNet-50 forward pass OK")
