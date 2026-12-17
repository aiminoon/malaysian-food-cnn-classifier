"""
utils.py — Shared utilities for WID3011 Malaysian Product CNN Assignment
=========================================================================
Contains: config, reproducibility setup, logging, plotting helpers,
          metrics computation, and Grad-CAM implementation.
"""

import os
import random
import json
import time
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")           # headless-safe backend
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score
)

# ──────────────────────────────────────────────
# 0.  PROJECT-WIDE CONFIG
# ──────────────────────────────────────────────

CONFIG = {
    # Dataset
    "data_root":       "data/malaysian_food",
    "classes": [
        "nasi_lemak",
        "roti_canai",
        "char_kway_teow",
        "teh_tarik",
        "cendol",
    ],
    "img_size":        224,
    "num_classes":     5,

    # Training
    "batch_size":      32,
    "num_epochs":      30,
    "early_stop_patience": 7,
    "seed":            42,

    # Custom CNN
    "cnn_lr":          1e-3,
    "cnn_weight_decay": 1e-4,

    # ResNet-50
    "resnet_lr":       1e-4,           # low LR to avoid catastrophic forgetting
    "resnet_weight_decay": 1e-4,
    "resnet_unfreeze_blocks": ["layer3", "layer4", "fc"],

    # Paths
    "checkpoints_dir": "checkpoints",
    "results_dir":     "results",
    "plots_dir":       "results/plots",
}

# ── Auto-detect Google Colab and override paths ──────────────────────
def _detect_colab_paths():
    """If running in Colab with Drive mounted, redirect all paths to Drive."""
    drive_base = "/content/drive/MyDrive/WID3011"
    if os.path.isdir("/content/drive/MyDrive"):
        CONFIG["data_root"]       = f"{drive_base}/data/malaysian_food"
        CONFIG["checkpoints_dir"] = f"{drive_base}/checkpoints"
        CONFIG["results_dir"]     = f"{drive_base}/results"
        CONFIG["plots_dir"]       = f"{drive_base}/results/plots"
        # Ensure directories exist
        for d in [CONFIG["checkpoints_dir"], CONFIG["plots_dir"]]:
            os.makedirs(d, exist_ok=True)

_detect_colab_paths()


# ──────────────────────────────────────────────
# 1.  REPRODUCIBILITY
# ──────────────────────────────────────────────

def set_seed(seed: int = CONFIG["seed"]) -> None:
    """Fix all random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def get_device() -> torch.device:
    """Return GPU if available, else CPU."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using: {device}")
    if device.type == "cuda":
        print(f"         GPU  : {torch.cuda.get_device_name(0)}")
    return device


# ──────────────────────────────────────────────
# 2.  LOGGING
# ──────────────────────────────────────────────

def setup_logger(name: str = "cnn_project", log_file: str = "training.log") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")

    # Console handler
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler
    fh = logging.FileHandler(log_file)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger

LOGGER = setup_logger()


# ──────────────────────────────────────────────
# 3.  TRAINING HISTORY TRACKER
# ──────────────────────────────────────────────

class TrainingHistory:
    """Accumulates per-epoch metrics for later plotting/export."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.train_loss: List[float] = []
        self.val_loss:   List[float] = []
        self.train_acc:  List[float] = []
        self.val_acc:    List[float] = []
        self.epoch_times: List[float] = []   # seconds per epoch

    def update(self, tr_loss, vl_loss, tr_acc, vl_acc, epoch_time):
        self.train_loss.append(tr_loss)
        self.val_loss.append(vl_loss)
        self.train_acc.append(tr_acc)
        self.val_acc.append(vl_acc)
        self.epoch_times.append(epoch_time)

    def save(self, path: str):
        data = {
            "model":       self.model_name,
            "train_loss":  self.train_loss,
            "val_loss":    self.val_loss,
            "train_acc":   self.train_acc,
            "val_acc":     self.val_acc,
            "epoch_times": self.epoch_times,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        LOGGER.info(f"History saved → {path}")

    @classmethod
    def load(cls, path: str) -> "TrainingHistory":
        with open(path) as f:
            data = json.load(f)
        h = cls(data["model"])
        h.train_loss  = data["train_loss"]
        h.val_loss    = data["val_loss"]
        h.train_acc   = data["train_acc"]
        h.val_acc     = data["val_acc"]
        h.epoch_times = data["epoch_times"]
        return h


# ──────────────────────────────────────────────
# 4.  GENERIC TRAINING LOOP
# ──────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device) -> Tuple[float, float]:
    """One training epoch. Returns (avg_loss, accuracy)."""
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, preds   = outputs.max(1)
        correct    += preds.eq(labels).sum().item()
        total      += images.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device) -> Tuple[float, float]:
    """Validation / test evaluation. Returns (avg_loss, accuracy)."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss    = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        _, preds   = outputs.max(1)
        correct    += preds.eq(labels).sum().item()
        total      += images.size(0)

    return total_loss / total, correct / total


def full_training_run(
    model_name:  str,
    model:       nn.Module,
    train_loader: DataLoader,
    val_loader:  DataLoader,
    criterion:   nn.Module,
    optimizer,
    scheduler,
    device:      torch.device,
    num_epochs:  int = CONFIG["num_epochs"],
    patience:    int = CONFIG["early_stop_patience"],
    ckpt_dir:    str = CONFIG["checkpoints_dir"],
) -> TrainingHistory:
    """
    Complete training run with:
      - per-epoch logging
      - early stopping on val_loss
      - model checkpointing (best val_acc)
      - timing per epoch
    """
    os.makedirs(ckpt_dir, exist_ok=True)
    best_val_acc   = 0.0
    best_ckpt_path = os.path.join(ckpt_dir, f"{model_name}_best.pth")
    history        = TrainingHistory(model_name)
    patience_ctr   = 0
    best_val_loss  = float("inf")

    LOGGER.info(f"\n{'='*60}")
    LOGGER.info(f"  Training: {model_name}")
    LOGGER.info(f"  Epochs: {num_epochs}  |  Early-stop patience: {patience}")
    LOGGER.info(f"{'='*60}")

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()

        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        vl_loss, vl_acc = evaluate(model, val_loader, criterion, device)

        if scheduler is not None:
            # ReduceLROnPlateau needs a metric; StepLR does not
            if hasattr(scheduler, "step") and "metrics" in scheduler.step.__code__.co_varnames:
                scheduler.step(vl_loss)
            else:
                scheduler.step()

        epoch_time = time.time() - t0
        history.update(tr_loss, vl_loss, tr_acc, vl_acc, epoch_time)

        LOGGER.info(
            f"Ep {epoch:03d}/{num_epochs} | "
            f"Tr Loss {tr_loss:.4f} Acc {tr_acc*100:.2f}% | "
            f"Vl Loss {vl_loss:.4f} Acc {vl_acc*100:.2f}% | "
            f"{epoch_time:.1f}s"
        )

        # Checkpoint best model
        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save(model.state_dict(), best_ckpt_path)
            LOGGER.info(f"  ✓ New best val_acc = {best_val_acc*100:.2f}% — saved to {best_ckpt_path}")

        # Early stopping on val_loss
        if vl_loss < best_val_loss:
            best_val_loss = vl_loss
            patience_ctr  = 0
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                LOGGER.info(f"  Early stopping triggered at epoch {epoch}.")
                break

    LOGGER.info(f"\nTraining complete. Best val_acc = {best_val_acc*100:.2f}%")
    return history


# ──────────────────────────────────────────────
# 5.  METRICS & EVALUATION
# ──────────────────────────────────────────────

@torch.no_grad()
def get_all_predictions(model, loader, device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run inference on a DataLoader.
    Returns: (true_labels, predicted_labels, max_softmax_probs)
    """
    model.eval()
    all_labels, all_preds, all_probs = [], [], []

    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        probs  = F.softmax(logits, dim=1)
        _, preds = probs.max(1)

        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        all_probs.extend(probs.max(1).values.cpu().numpy())

    return (
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_probs),
    )


def print_classification_report(y_true, y_pred, class_names: List[str]):
    print("\n" + "="*60)
    print("CLASSIFICATION REPORT")
    print("="*60)
    print(classification_report(y_true, y_pred, target_names=class_names))
    print(f"Overall Accuracy : {accuracy_score(y_true, y_pred)*100:.2f}%")
    print(f"Macro F1-Score   : {f1_score(y_true, y_pred, average='macro')*100:.2f}%")


# ──────────────────────────────────────────────
# 6.  PLOTTING HELPERS
# ──────────────────────────────────────────────

def plot_learning_curves(
    histories: Dict[str, TrainingHistory],
    save_path: str = "results/plots/learning_curves.png",
):
    """
    Plot train/val loss and accuracy for multiple models on the same axes.
    histories = {"Custom CNN": h1, "ResNet-50": h2}
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colours   = ["#E63946", "#457B9D", "#2A9D8F", "#E9C46A"]
    styles    = ["-", "--", "-.", ":"]

    for idx, (name, h) in enumerate(histories.items()):
        epochs = range(1, len(h.train_loss) + 1)
        c, ls  = colours[idx % len(colours)], styles[idx % len(styles)]

        # Loss
        axes[0].plot(epochs, h.train_loss, color=c, linestyle=ls,   label=f"{name} Train")
        axes[0].plot(epochs, h.val_loss,   color=c, linestyle=":",  label=f"{name} Val",   alpha=0.7)

        # Accuracy
        axes[1].plot(epochs, [a*100 for a in h.train_acc], color=c, linestyle=ls,  label=f"{name} Train")
        axes[1].plot(epochs, [a*100 for a in h.val_acc],   color=c, linestyle=":", label=f"{name} Val",   alpha=0.7)

    for ax, title, ylabel in zip(
        axes,
        ["Training & Validation Loss", "Training & Validation Accuracy (%)"],
        ["Loss", "Accuracy (%)"]
    ):
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Learning curves saved → {save_path}")


def plot_confusion_matrix(
    y_true, y_pred, class_names: List[str],
    title: str = "Confusion Matrix",
    save_path: str = "results/plots/confusion_matrix.png",
):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm_pct, annot=True, fmt=".1f", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        linewidths=0.5, ax=ax
    )
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Confusion matrix saved → {save_path}")


def plot_comparison_bar(
    results: Dict[str, Dict],
    save_path: str = "results/plots/model_comparison.png",
):
    """
    results = {
        "Custom CNN": {"val_acc": 0.78, "avg_epoch_time": 12.4, "epochs_to_80": 18},
        "ResNet-50":  {"val_acc": 0.91, "avg_epoch_time": 18.2, "epochs_to_80": 5},
    }
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    metrics   = ["val_acc", "avg_epoch_time", "epochs_to_80"]
    labels    = ["Final Val Acc (%)", "Avg Epoch Time (s)", "Epochs to 80% Val Acc"]
    scales    = [100, 1, 1]           # multiply val_acc by 100 for %
    model_names = list(results.keys())
    x = np.arange(len(metrics))
    width = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    colors = ["#E63946", "#457B9D"]

    for i, (metric, label, scale) in enumerate(zip(metrics, labels, scales)):
        ax = axes[i]
        vals = [results[m][metric] * scale for m in model_names]
        bars = ax.bar(model_names, vals, color=colors, width=0.5, edgecolor="white", linewidth=1.5)
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_ylabel(label.split("(")[-1].replace(")", "") if "(" in label else "")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f"{v:.1f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylim(0, max(vals) * 1.2)

    plt.suptitle("Custom CNN vs ResNet-50 Fine-Tuned — Performance Comparison",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Comparison bar chart saved → {save_path}")


# ──────────────────────────────────────────────
# 7.  GRAD-CAM
# ──────────────────────────────────────────────

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping (Selvaraju et al., 2017).
    Works with any CNN that has a named convolutional layer.

    Usage:
        cam = GradCAM(model, target_layer_name="features.block4")
        heatmap = cam.generate(image_tensor, class_idx=2)
    """

    def __init__(self, model: nn.Module, target_layer_name: str):
        self.model       = model
        self.gradients   = None
        self.activations = None
        self._register_hooks(target_layer_name)

    def _register_hooks(self, layer_name: str):
        # Find the target layer by name
        target = dict(self.model.named_modules())[layer_name]

        def forward_hook(module, inp, out):
            self.activations = out.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        target.register_forward_hook(forward_hook)
        target.register_backward_hook(backward_hook)

    def generate(self, input_tensor: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
        """
        Returns a (H, W) heatmap in [0, 1].
        If class_idx is None, uses the predicted class.
        """
        self.model.eval()
        input_tensor = input_tensor.unsqueeze(0)   # add batch dim
        input_tensor.requires_grad = True

        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        self.model.zero_grad()
        score = output[0, class_idx]
        score.backward()

        # Global average pooling of gradients → channel weights
        weights     = self.gradients.mean(dim=[2, 3], keepdim=True)   # (1, C, 1, 1)
        cam         = (weights * self.activations).sum(dim=1).squeeze()  # (H, W)
        cam         = F.relu(cam)                                        # keep positive

        # Normalise to [0, 1]
        cam_np = cam.cpu().numpy()
        if cam_np.max() > 0:
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min())
        return cam_np


def overlay_gradcam(
    image_np: np.ndarray,          # (H, W, 3) uint8 or float [0,1]
    heatmap:  np.ndarray,          # (h, w) float [0,1]
    alpha:    float = 0.45,
) -> np.ndarray:
    """Overlay a Grad-CAM heatmap on an image. Returns (H, W, 3) uint8."""
    from PIL import Image as PILImage

    img = (image_np * 255).astype(np.uint8) if image_np.max() <= 1.0 else image_np.astype(np.uint8)
    h, w = img.shape[:2]

    # Resize heatmap to image size
    heatmap_resized = np.array(PILImage.fromarray((heatmap * 255).astype(np.uint8)).resize((w, h)))
    colormap = cm.jet(heatmap_resized / 255.0)[:, :, :3]   # RGB, drop alpha
    colormap = (colormap * 255).astype(np.uint8)

    blended = (alpha * colormap + (1 - alpha) * img).astype(np.uint8)
    return blended


# ──────────────────────────────────────────────
# 8.  PARAMETER COUNTING
# ──────────────────────────────────────────────

def count_parameters(model: nn.Module) -> Dict[str, int]:
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen    = total - trainable

    print(f"\n{'─'*40}")
    print(f"  Total parameters    : {total:,}")
    print(f"  Trainable params    : {trainable:,}")
    print(f"  Frozen params       : {frozen:,}")
    print(f"{'─'*40}\n")

    return {"total": total, "trainable": trainable, "frozen": frozen}


def receptive_field_analysis(
    layer_configs: List[Dict],          # list of {kernel, stride, dilation}
) -> List[int]:
    """
    Compute the cumulative receptive field after each convolutional layer.
    RF grows according to:  RF_new = RF_old + (kernel - 1) * cumulative_stride
    """
    rf, cumulative_stride = 1, 1
    rfs = []
    for cfg in layer_configs:
        k, s, d = cfg.get("kernel", 3), cfg.get("stride", 1), cfg.get("dilation", 1)
        effective_k = d * (k - 1) + 1
        rf              += (effective_k - 1) * cumulative_stride
        cumulative_stride *= s
        rfs.append(rf)
    return rfs
