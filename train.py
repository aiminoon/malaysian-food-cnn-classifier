"""
train.py — Master Training Script  (Parts B + C + D)
======================================================
WID3011 Individual Assignment — Malaysian Product CNN

Run order
─────────
  python train.py --part b          # Train custom CNN only
  python train.py --part c          # Train ResNet-50 only
  python train.py --part all        # Train both + generate all plots
  python train.py --part d          # Run misclassification analysis only
                                     # (requires trained checkpoints)
"""

import os
import sys
import argparse
import time
from pathlib import Path
from typing import List

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

# ── Local imports ─────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from utils import (
    CONFIG, LOGGER, set_seed, get_device,
    full_training_run, get_all_predictions,
    print_classification_report,
    plot_learning_curves, plot_confusion_matrix,
    plot_comparison_bar, GradCAM, overlay_gradcam,
    TrainingHistory,
)
from part_a_dataset  import get_dataloaders, get_transforms
from part_b_model    import MalaysianFoodNet, architecture_report
from part_c_resnet   import build_resnet50, get_resnet_optimiser, compute_comparison_metrics

set_seed()
DEVICE = get_device()
os.makedirs(CONFIG["checkpoints_dir"], exist_ok=True)
os.makedirs(CONFIG["plots_dir"],       exist_ok=True)
os.makedirs(CONFIG["results_dir"],     exist_ok=True)


# ══════════════════════════════════════════════
# HELPER — shared criterion + scheduler
# ══════════════════════════════════════════════

def get_criterion() -> nn.Module:
    """CrossEntropyLoss with label smoothing (0.1) — improves generalisation."""
    return nn.CrossEntropyLoss(label_smoothing=0.1)


def get_cnn_optimiser_and_scheduler(model):
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr           = CONFIG["cnn_lr"],
        weight_decay = CONFIG["cnn_weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max  = CONFIG["num_epochs"],
        eta_min = 1e-6,
    )
    return optimizer, scheduler


def get_resnet_scheduler(optimizer):
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode     = "min",
        factor   = 0.5,
        patience = 3,
    )


# ══════════════════════════════════════════════
# PART B — TRAIN CUSTOM CNN
# ══════════════════════════════════════════════

def run_part_b(
    train_loader, val_loader, test_loader, class_names
) -> MalaysianFoodNet:

    LOGGER.info("\n" + "★"*60)
    LOGGER.info("  PART B — Custom CNN Training")
    LOGGER.info("★"*60)

    model = MalaysianFoodNet(num_classes=CONFIG["num_classes"]).to(DEVICE)
    architecture_report(model)    # prints full architecture table

    criterion            = get_criterion()
    optimizer, scheduler = get_cnn_optimiser_and_scheduler(model)

    history = full_training_run(
        model_name   = "custom_cnn",
        model        = model,
        train_loader = train_loader,
        val_loader   = val_loader,
        criterion    = criterion,
        optimizer    = optimizer,
        scheduler    = scheduler,
        device       = DEVICE,
    )
    history.save(os.path.join(CONFIG["results_dir"], "history_cnn.json"))

    # ── Test set evaluation ────────────────────
    LOGGER.info("\nEvaluating Custom CNN on TEST set...")
    ckpt = os.path.join(CONFIG["checkpoints_dir"], "custom_cnn_best.pth")
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))

    y_true, y_pred, _ = get_all_predictions(model, test_loader, DEVICE)
    print_classification_report(y_true, y_pred, class_names)

    plot_confusion_matrix(
        y_true, y_pred, class_names,
        title     = "Custom CNN — Confusion Matrix (Test Set)",
        save_path = os.path.join(CONFIG["plots_dir"], "cm_custom_cnn.png"),
    )

    return model, history


# ══════════════════════════════════════════════
# PART C — TRAIN RESNET-50
# ══════════════════════════════════════════════

def run_part_c(
    train_loader, val_loader, test_loader, class_names,
    history_cnn: TrainingHistory = None,
) -> nn.Module:

    LOGGER.info("\n" + "★"*60)
    LOGGER.info("  PART C — ResNet-50 Fine-Tuning")
    LOGGER.info("★"*60)

    model     = build_resnet50(num_classes=CONFIG["num_classes"]).to(DEVICE)
    criterion = get_criterion()
    optimizer = get_resnet_optimiser(model)
    scheduler = get_resnet_scheduler(optimizer)

    history = full_training_run(
        model_name   = "resnet50",
        model        = model,
        train_loader = train_loader,
        val_loader   = val_loader,
        criterion    = criterion,
        optimizer    = optimizer,
        scheduler    = scheduler,
        device       = DEVICE,
    )
    history.save(os.path.join(CONFIG["results_dir"], "history_resnet.json"))

    # ── Test set evaluation ────────────────────
    LOGGER.info("\nEvaluating ResNet-50 on TEST set...")
    ckpt = os.path.join(CONFIG["checkpoints_dir"], "resnet50_best.pth")
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))

    y_true, y_pred, _ = get_all_predictions(model, test_loader, DEVICE)
    print_classification_report(y_true, y_pred, class_names)

    plot_confusion_matrix(
        y_true, y_pred, class_names,
        title     = "ResNet-50 Fine-Tuned — Confusion Matrix (Test Set)",
        save_path = os.path.join(CONFIG["plots_dir"], "cm_resnet50.png"),
    )

    # ── Learning curve comparison ──────────────
    if history_cnn is not None:
        plot_learning_curves(
            {"Custom CNN": history_cnn, "ResNet-50": history},
            save_path = os.path.join(CONFIG["plots_dir"], "learning_curves_comparison.png"),
        )
        results = compute_comparison_metrics(history_cnn, history)
        plot_comparison_bar(
            results,
            save_path = os.path.join(CONFIG["plots_dir"], "model_comparison.png"),
        )

    return model, history


# ══════════════════════════════════════════════
# PART D — MISCLASSIFICATION ANALYSIS
# ══════════════════════════════════════════════

def run_part_d(
    model:        nn.Module,
    test_loader,
    class_names:  List[str],
    model_name:   str = "custom_cnn",
    n_samples:    int = 10,
) -> None:
    """
    Part D: Find and visualise the 10 most-confidently wrong predictions.

    For each misclassified sample we show:
      - Original image
      - Grad-CAM heatmap overlay
      - True label vs Predicted label + confidence score
    """
    LOGGER.info("\n" + "★"*60)
    LOGGER.info("  PART D — Misclassification Analysis")
    LOGGER.info("★"*60)

    model.eval()

    # ── Collect all misclassified samples ─────
    misclassified = []    # (image_tensor, true_idx, pred_idx, confidence)

    with torch.no_grad():
        for images, labels in test_loader:
            images_dev = images.to(DEVICE)
            logits     = model(images_dev)
            probs      = torch.softmax(logits, dim=1)
            confs, preds = probs.max(1)

            for i in range(images.size(0)):
                if preds[i].item() != labels[i].item():
                    misclassified.append((
                        images[i].cpu(),          # normalised tensor
                        labels[i].item(),
                        preds[i].item(),
                        confs[i].item(),
                    ))

    # Sort by confidence (most-confidently wrong first — most interesting)
    misclassified.sort(key=lambda x: -x[3])
    misclassified = misclassified[:n_samples]

    LOGGER.info(f"Found {len(misclassified)} misclassified samples (showing top {n_samples})")

    if not misclassified:
        LOGGER.warning("No misclassified samples found on test set — model is perfect or test set is empty.")
        return

    # ── Grad-CAM setup ────────────────────────
    if isinstance(model, MalaysianFoodNet):
        target_layer = model.get_gradcam_target_layer()
    else:
        # For ResNet-50, target the last conv layer
        target_layer = "layer4.2.conv3"

    try:
        gradcam = GradCAM(model, target_layer_name=target_layer)
        use_gradcam = True
    except Exception as e:
        LOGGER.warning(f"Grad-CAM init failed ({e}). Showing images without heatmap.")
        use_gradcam = False

    # ── De-normalise helper ──────────────────
    import torchvision.transforms as T
    inv_mean = torch.tensor([-0.485/0.229, -0.456/0.224, -0.406/0.225])
    inv_std  = torch.tensor([1/0.229,      1/0.224,      1/0.225])
    inv_norm = T.Normalize(mean=inv_mean.tolist(), std=inv_std.tolist())

    def tensor_to_np(t):
        return inv_norm(t).clamp(0, 1).permute(1, 2, 0).numpy()

    # ── Plot grid ────────────────────────────
    cols = 2 if use_gradcam else 1    # original | gradcam
    fig, axes = plt.subplots(n_samples, cols, figsize=(6 * cols, 3.5 * n_samples))
    if n_samples == 1:
        axes = np.array([axes])
    if cols == 1:
        axes = axes[:, np.newaxis]

    for row, (img_t, true_idx, pred_idx, conf) in enumerate(misclassified):
        img_np   = tensor_to_np(img_t)
        true_lbl = class_names[true_idx].replace("_", " ").title()
        pred_lbl = class_names[pred_idx].replace("_", " ").title()
        title    = f"True: {true_lbl}\nPred: {pred_lbl}  ({conf*100:.1f}%)"

        # Original image
        axes[row, 0].imshow(img_np)
        axes[row, 0].set_title(title, fontsize=8, color="red", fontweight="bold")
        axes[row, 0].axis("off")

        # Grad-CAM overlay
        if use_gradcam:
            heatmap  = gradcam.generate(img_t.to(DEVICE), class_idx=pred_idx)
            overlaid = overlay_gradcam(img_np, heatmap)
            axes[row, 1].imshow(overlaid)
            axes[row, 1].set_title(f"Grad-CAM\n(attending to: {pred_lbl})", fontsize=8)
            axes[row, 1].axis("off")

    col_titles = ["Misclassified Image", "Grad-CAM Heatmap (what the model saw)"]
    for col, title in enumerate(col_titles[:cols]):
        axes[0, col].set_title(
            col_titles[col] + "\n" + axes[0, col].get_title(),
            fontsize=9
        )

    plt.suptitle(
        f"Part D — Top {n_samples} Misclassifications\n"
        f"Model: {model_name.replace('_', ' ').title()}",
        fontsize=12, fontweight="bold"
    )
    plt.tight_layout()

    save_path = os.path.join(CONFIG["plots_dir"], f"misclassified_{model_name}.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    LOGGER.info(f"[Plot] Misclassification grid saved → {save_path}")

    # ── Per-sample text report (paste into PDF) ─
    print("\n" + "="*65)
    print(f"  PART D — MISCLASSIFICATION ANALYSIS REPORT  [{model_name}]")
    print("="*65)
    print(f"\n  {'#':<4} {'True Label':<22} {'Predicted':<22} {'Conf':>6}")
    print(f"  {'─'*4} {'─'*22} {'─'*22} {'─'*6}")
    for i, (_, true_idx, pred_idx, conf) in enumerate(misclassified, 1):
        t = class_names[true_idx].replace("_", " ").title()
        p = class_names[pred_idx].replace("_", " ").title()
        print(f"  {i:<4} {t:<22} {p:<22} {conf*100:>5.1f}%")
    print()

    # ── Confusion pair analysis ───────────────
    from collections import Counter
    confusion_pairs = Counter(
        (class_names[t], class_names[p])
        for _, t, p, _ in misclassified
    )
    print("  Most confused pairs:")
    for (true_cls, pred_cls), count in confusion_pairs.most_common(5):
        print(f"    {true_cls.replace('_',' '):<22} → {pred_cls.replace('_',' '):<22}  ×{count}")
    print("="*65)


# ══════════════════════════════════════════════
# MAIN ENTRY POINT
# ══════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="WID3011 — Malaysian Product CNN Training")
    parser.add_argument(
        "--part",
        choices=["b", "c", "d", "all"],
        default="all",
        help="Which part to run: b=custom CNN, c=ResNet-50, d=analysis, all=everything"
    )
    parser.add_argument("--data_root",  default=CONFIG["data_root"])
    parser.add_argument("--batch_size", type=int, default=CONFIG["batch_size"])
    args = parser.parse_args()

    # ── Load data ──────────────────────────────
    LOGGER.info("Loading datasets...")
    train_loader, val_loader, test_loader, class_names = get_dataloaders(
        data_root  = args.data_root,
        batch_size = args.batch_size,
    )
    LOGGER.info(f"Classes: {class_names}")

    history_cnn    = None
    history_resnet = None
    model_cnn      = None
    model_resnet   = None

    # ── Part B ─────────────────────────────────
    if args.part in ("b", "all"):
        model_cnn, history_cnn = run_part_b(train_loader, val_loader, test_loader, class_names)

    # ── Part C ─────────────────────────────────
    if args.part in ("c", "all"):
        # Load existing CNN history for comparison if available
        if history_cnn is None:
            cnn_hist_path = os.path.join(CONFIG["results_dir"], "history_cnn.json")
            if os.path.exists(cnn_hist_path):
                history_cnn = TrainingHistory.load(cnn_hist_path)
                LOGGER.info("Loaded existing CNN training history for comparison.")

        model_resnet, history_resnet = run_part_c(
            train_loader, val_loader, test_loader, class_names, history_cnn
        )

    # ── Part D ─────────────────────────────────
    if args.part in ("d", "all"):
        # Use whichever model is available — prefer CNN for Part D
        if model_cnn is None:
            ckpt = os.path.join(CONFIG["checkpoints_dir"], "custom_cnn_best.pth")
            if os.path.exists(ckpt):
                model_cnn = MalaysianFoodNet(num_classes=CONFIG["num_classes"])
                model_cnn.load_state_dict(torch.load(ckpt, map_location=DEVICE))
                model_cnn = model_cnn.to(DEVICE)
            else:
                LOGGER.error("No trained CNN checkpoint found. Run --part b first.")

        if model_cnn is not None:
            run_part_d(model_cnn, test_loader, class_names, model_name="custom_cnn")

        # Also run Part D for ResNet if available
        if model_resnet is None:
            ckpt = os.path.join(CONFIG["checkpoints_dir"], "resnet50_best.pth")
            if os.path.exists(ckpt):
                model_resnet = build_resnet50(num_classes=CONFIG["num_classes"])
                model_resnet.load_state_dict(torch.load(ckpt, map_location=DEVICE))
                model_resnet = model_resnet.to(DEVICE)

        if model_resnet is not None:
            run_part_d(model_resnet, test_loader, class_names, model_name="resnet50")

    # ── Done ────────────────────────────────────
    LOGGER.info("\n" + "✓"*60)
    LOGGER.info(f"  All plots saved to: {CONFIG['plots_dir']}")
    LOGGER.info(f"  Checkpoints saved to: {CONFIG['checkpoints_dir']}")
    LOGGER.info("✓"*60)


if __name__ == "__main__":
    main()
