"""
part_a_dataset.py — Dataset Preparation  (Part A · 25%)
=========================================================
WID3011 Individual Assignment — Malaysian Product CNN

What this file covers
─────────────────────
1. Folder structure expected on disk
2. Automated image download helper (Google Images via icrawler)
3. Custom PyTorch Dataset class with path inspection
4. Class-imbalance analysis and visualisation
5. WeightedRandomSampler for imbalanced training
6. Data augmentation pipeline (train / val / test)
7. DataLoader factory
8. Dataset statistics report
"""

import os
import sys
import shutil
import random
from pathlib import Path
from collections import Counter
from typing import List, Tuple, Dict, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler, random_split
import torchvision.transforms as T
from torchvision.datasets import ImageFolder

# ─── bring in shared config ───────────────────
sys.path.insert(0, str(Path(__file__).parent))
from utils import CONFIG, LOGGER, set_seed

set_seed()


# ══════════════════════════════════════════════
# 1.  EXPECTED FOLDER STRUCTURE
# ══════════════════════════════════════════════
"""
data/malaysian_food/
├── train/
│   ├── nasi_lemak/         (≥ 70 images)
│   ├── roti_canai/
│   ├── char_kway_teow/
│   ├── teh_tarik/
│   └── cendol/
├── val/
│   ├── nasi_lemak/         (≥ 15 images)
│   └── ...
└── test/
    ├── nasi_lemak/         (≥ 15 images)
    └── ...

Typical split: 70% train / 15% val / 15% test
Minimum per class in total: ≥ 100 images
"""

DATA_ROOT = CONFIG["data_root"]          # "data/malaysian_food"
CLASSES   = CONFIG["classes"]
IMG_SIZE  = CONFIG["img_size"]


# ══════════════════════════════════════════════
# 2.  AUTO-DOWNLOAD HELPER  (optional — run once)
# ══════════════════════════════════════════════

def download_images(
    classes:      List[str],
    output_dir:   str,
    max_per_class: int = 150,
) -> None:
    """
    Download images from Google using the `icrawler` library.
    Install: pip install icrawler

    Each class query is "<class_name> Malaysian food".
    Images are saved to output_dir/<class_name>/

    NOTE: Always manually review downloaded images — web images
    can contain mislabelled or low-quality samples.
    """
    try:
        from icrawler.builtin import GoogleImageCrawler
    except ImportError:
        LOGGER.error("icrawler not installed. Run: pip install icrawler")
        return

    for cls in classes:
        save_dir = os.path.join(output_dir, cls)
        os.makedirs(save_dir, exist_ok=True)

        query = f"{cls.replace('_', ' ')} Malaysian food"
        LOGGER.info(f"Downloading '{query}' → {save_dir}")

        crawler = GoogleImageCrawler(storage={"root_dir": save_dir})
        crawler.crawl(keyword=query, max_num=max_per_class)

    LOGGER.info("Download complete. Please manually inspect images.")


# ══════════════════════════════════════════════
# 3.  TRAIN / VAL / TEST SPLIT
# ══════════════════════════════════════════════

def create_splits(
    raw_dir:    str,          # flat dir: raw_dir/<class>/images
    output_dir: str,
    train_ratio: float = 0.70,
    val_ratio:   float = 0.15,
    # test_ratio is the remainder
    seed: int = CONFIG["seed"],
) -> Dict[str, int]:
    """
    Given a flat class-folder directory, split into train/val/test
    and copy files to output_dir/{train,val,test}/<class>/.

    Returns a dict of {split: total_images}.
    """
    random.seed(seed)
    split_counts = {"train": 0, "val": 0, "test": 0}

    for cls in os.listdir(raw_dir):
        cls_path = os.path.join(raw_dir, cls)
        if not os.path.isdir(cls_path):
            continue

        images = [
            f for f in os.listdir(cls_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        ]
        random.shuffle(images)

        n          = len(images)
        n_train    = int(n * train_ratio)
        n_val      = int(n * val_ratio)
        splits_map = {
            "train": images[:n_train],
            "val":   images[n_train : n_train + n_val],
            "test":  images[n_train + n_val :],
        }

        for split, files in splits_map.items():
            dest_dir = os.path.join(output_dir, split, cls)
            os.makedirs(dest_dir, exist_ok=True)
            for fname in files:
                shutil.copy(
                    os.path.join(cls_path, fname),
                    os.path.join(dest_dir, fname)
                )
            split_counts[split] += len(files)
            LOGGER.info(f"  {cls}/{split}: {len(files)} images")

    return split_counts


# ══════════════════════════════════════════════
# 4.  DATA AUGMENTATION PIPELINES
# ══════════════════════════════════════════════

# ImageNet normalisation stats (used for ResNet pre-trained weights)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def get_transforms(split: str) -> T.Compose:
    """
    Return torchvision transform pipeline for train / val / test.

    Training augmentations applied:
      ✓ RandomResizedCrop    — simulates different scales and compositions
      ✓ RandomHorizontalFlip — food dishes look the same flipped
      ✓ RandomRotation(±20°) — handles differently oriented shots
      ✓ ColorJitter          — varies brightness, contrast, saturation
      ✓ RandomGrayscale      — encourages shape over colour reliance
      ✓ GaussianBlur         — improves robustness to focus blur
      ✓ RandomErasing        — regularises by masking random patches
      ✓ Normalise (ImageNet) — required for pre-trained backbone

    Val/Test: only deterministic resize + centre crop + normalise.
    """
    if split == "train":
        return T.Compose([
            T.Resize((256, 256)),
            T.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0), ratio=(0.8, 1.25)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(degrees=20),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.08),
            T.RandomGrayscale(p=0.05),
            T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            T.RandomErasing(p=0.2, scale=(0.02, 0.15)),   # applied after ToTensor
        ])
    else:   # val / test — NO random transforms
        return T.Compose([
            T.Resize((256, 256)),
            T.CenterCrop(IMG_SIZE),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])


# ══════════════════════════════════════════════
# 5.  CLASS-IMBALANCE ANALYSIS
# ══════════════════════════════════════════════

def analyse_class_distribution(data_root: str, split: str = "train") -> Dict[str, int]:
    """
    Count images per class in data_root/<split>/<class>/ and
    print imbalance statistics.

    Returns {class_name: count}.
    """
    split_dir = os.path.join(data_root, split)
    counts    = {}

    for cls in sorted(os.listdir(split_dir)):
        cls_path = os.path.join(split_dir, cls)
        if not os.path.isdir(cls_path):
            continue
        n = len([
            f for f in os.listdir(cls_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        ])
        counts[cls] = n

    total     = sum(counts.values())
    max_count = max(counts.values())
    min_count = min(counts.values())
    imbalance_ratio = max_count / min_count

    print(f"\n{'─'*50}")
    print(f"  Class Distribution — {split.upper()} SET")
    print(f"{'─'*50}")
    for cls, n in sorted(counts.items(), key=lambda x: -x[1]):
        bar   = "█" * int(20 * n / max_count)
        print(f"  {cls:<22} {n:>4}  {bar}")
    print(f"{'─'*50}")
    print(f"  Total images      : {total}")
    print(f"  Imbalance ratio   : {imbalance_ratio:.2f}x  (max/min)")
    if imbalance_ratio > 2.0:
        print(f"  ⚠️  Imbalance detected (> 2×). WeightedRandomSampler recommended.")
    else:
        print(f"  ✓  Distribution is reasonably balanced (≤ 2×).")
    print(f"{'─'*50}\n")

    return counts


def plot_class_distribution(
    counts:    Dict[str, int],
    split:     str = "train",
    save_path: str = "results/plots/class_distribution.png",
) -> None:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    classes = list(counts.keys())
    values  = list(counts.values())
    colors  = plt.cm.Set2(np.linspace(0, 1, len(classes)))

    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.bar(classes, values, color=colors, edgecolor="white", linewidth=1.5)

    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
                str(v), ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.axhline(y=100, color="red", linestyle="--", linewidth=1.2, label="Min required (100)")
    ax.set_title(f"Class Distribution — {split.capitalize()} Set", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Images")
    ax.set_xlabel("Category")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, max(values) * 1.2)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Class distribution saved → {save_path}")


# ══════════════════════════════════════════════
# 6.  WEIGHTED RANDOM SAMPLER
# ══════════════════════════════════════════════

def make_weighted_sampler(dataset: ImageFolder) -> WeightedRandomSampler:
    """
    Create a WeightedRandomSampler so that under-represented classes
    are sampled more often per epoch.

    Strategy: weight_class = 1 / count_class
    All samples within the same class get the same weight.
    """
    class_counts = Counter(dataset.targets)                        # {class_idx: count}
    total        = sum(class_counts.values())
    class_weights = {
        cls_idx: total / count
        for cls_idx, count in class_counts.items()
    }
    sample_weights = torch.tensor(
        [class_weights[t] for t in dataset.targets],
        dtype=torch.float
    )

    sampler = WeightedRandomSampler(
        weights     = sample_weights,
        num_samples = len(sample_weights),
        replacement = True,
    )

    LOGGER.info("WeightedRandomSampler created:")
    for idx, cls_name in enumerate(dataset.classes):
        LOGGER.info(f"  {cls_name:<22} count={class_counts[idx]:>4}  weight={class_weights[idx]:.4f}")

    return sampler


# ══════════════════════════════════════════════
# 7.  DATALOADER FACTORY
# ══════════════════════════════════════════════

def get_dataloaders(
    data_root:  str          = DATA_ROOT,
    batch_size: int          = CONFIG["batch_size"],
    use_sampler: bool        = True,      # WeightedRandomSampler
    num_workers: int         = 4,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    """
    Build train / val / test DataLoaders from an ImageFolder structure.

    Returns: (train_loader, val_loader, test_loader, class_names)
    """
    train_dataset = ImageFolder(
        root      = os.path.join(data_root, "train"),
        transform = get_transforms("train"),
    )
    val_dataset  = ImageFolder(
        root      = os.path.join(data_root, "val"),
        transform = get_transforms("val"),
    )
    test_dataset = ImageFolder(
        root      = os.path.join(data_root, "test"),
        transform = get_transforms("test"),
    )

    class_names = train_dataset.classes
    LOGGER.info(f"Classes detected: {class_names}")
    LOGGER.info(f"Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")

    # Sampler (only for training)
    sampler   = make_weighted_sampler(train_dataset) if use_sampler else None
    shuffle   = not use_sampler    # mutually exclusive with sampler

    train_loader = DataLoader(
        train_dataset,
        batch_size  = batch_size,
        sampler     = sampler,
        shuffle     = shuffle,
        num_workers = num_workers,
        pin_memory  = True,
        drop_last   = True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = True,
    )

    return train_loader, val_loader, test_loader, class_names


# ══════════════════════════════════════════════
# 8.  DATASET SAMPLE VISUALISER
# ══════════════════════════════════════════════

def visualise_augmentations(
    data_root: str = DATA_ROOT,
    n_images:  int = 4,
    n_augments: int = 4,
    save_path: str = "results/plots/augmentation_grid.png",
) -> None:
    """
    For each of n_images original images, show n_augments augmented variants.
    Useful for verifying augmentation pipeline visually.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    train_tf = get_transforms("train")

    # Pick random images from training set
    train_dir = os.path.join(data_root, "train")
    all_imgs  = []
    for cls in os.listdir(train_dir):
        cls_path = os.path.join(train_dir, cls)
        if not os.path.isdir(cls_path):
            continue
        for f in os.listdir(cls_path):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                all_imgs.append((os.path.join(cls_path, f), cls))

    selected = random.sample(all_imgs, min(n_images, len(all_imgs)))

    # De-normalise for display
    inv_mean = torch.tensor([-m/s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)])
    inv_std  = torch.tensor([1/s for s in IMAGENET_STD])
    inv_tf   = T.Normalize(mean=inv_mean.tolist(), std=inv_std.tolist())

    def to_np(tensor):
        t = inv_tf(tensor).clamp(0, 1)
        return t.permute(1, 2, 0).numpy()

    fig, axes = plt.subplots(n_images, n_augments + 1, figsize=(3*(n_augments+1), 3*n_images))

    for row, (img_path, cls) in enumerate(selected):
        pil_img  = Image.open(img_path).convert("RGB")
        # Original (just resize + normalise)
        original = get_transforms("val")(pil_img)
        axes[row, 0].imshow(to_np(original))
        axes[row, 0].set_title(f"Original\n({cls})", fontsize=7)
        axes[row, 0].axis("off")

        # Augmented versions
        for col in range(n_augments):
            aug_img = train_tf(pil_img)
            axes[row, col+1].imshow(to_np(aug_img))
            axes[row, col+1].set_title(f"Aug #{col+1}", fontsize=7)
            axes[row, col+1].axis("off")

    plt.suptitle("Data Augmentation Visualisation — Training Pipeline", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Augmentation grid saved → {save_path}")


# ══════════════════════════════════════════════
# 9.  DATASET STATISTICS REPORT
# ══════════════════════════════════════════════

def dataset_report(data_root: str = DATA_ROOT) -> None:
    """Print a full dataset statistics report for the PDF appendix."""
    print("\n" + "="*60)
    print("  DATASET STATISTICS REPORT")
    print("  WID3011 — Malaysian Product CNN")
    print("="*60)

    total_all = 0
    for split in ["train", "val", "test"]:
        counts = analyse_class_distribution(data_root, split)
        total_all += sum(counts.values())

    print(f"\nTotal images across all splits : {total_all}")
    print(f"Number of classes              : {len(CLASSES)}")
    print(f"Input image size               : {IMG_SIZE} × {IMG_SIZE} × 3")
    print(f"Normalisation                  : ImageNet (μ={IMAGENET_MEAN}, σ={IMAGENET_STD})")
    print(f"Imbalance handling             : WeightedRandomSampler (1/class_count)\n")


# ══════════════════════════════════════════════
# MAIN — run Part A independently
# ══════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Part A — Dataset Preparation")
    parser.add_argument("--download",   action="store_true", help="Download images via icrawler")
    parser.add_argument("--split",      action="store_true", help="Create train/val/test splits")
    parser.add_argument("--analyse",    action="store_true", help="Print class distribution")
    parser.add_argument("--visualise",  action="store_true", help="Save augmentation grid")
    parser.add_argument("--data_root",  default=DATA_ROOT,   help="Dataset root directory")
    args = parser.parse_args()

    os.makedirs("results/plots", exist_ok=True)

    if args.download:
        download_images(CLASSES, output_dir="data/raw", max_per_class=150)

    if args.split:
        counts = create_splits(
            raw_dir    = "data/raw",
            output_dir = args.data_root,
        )
        print("Split summary:", counts)

    if args.analyse:
        for split in ["train", "val", "test"]:
            counts = analyse_class_distribution(args.data_root, split)
            plot_class_distribution(
                counts,
                split     = split,
                save_path = f"results/plots/class_dist_{split}.png",
            )

    if args.visualise:
        visualise_augmentations(data_root=args.data_root)

    if not any(vars(args).values()):
        dataset_report(args.data_root)
