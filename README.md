# Malaysian Food Classifier: Custom CNN vs ResNet-50

Image classifier for five Malaysian dishes, comparing a CNN built from scratch in PyTorch with a fine-tuned ResNet-50. Includes Grad-CAM analysis of what each model looks at when it gets a dish wrong.

**Classes:** nasi lemak, roti canai, char kway teow, teh tarik, cendol

## Results (test set)

| Metric | Custom CNN | ResNet-50 |
|---|---|---|
| Test accuracy | 81.38% | **97.24%** |
| Macro F1 | 81.49% | **97.24%** |
| Best validation accuracy | 88.89% | 99.26% |
| Epochs to reach 80% validation accuracy | 11 | 1 |
| Trainable parameters | 1,307,365 | 23,115,781 |

![Learning curves](results/plots/learning_curves_comparison.png)

| Custom CNN | ResNet-50 |
|---|---|
| ![Custom CNN confusion matrix](results/plots/cm_custom_cnn.png) | ![ResNet-50 confusion matrix](results/plots/cm_resnet50.png) |

## Dataset

- 930 images in total, 186 per class, collected with the Bing image crawler (`icrawler`) using 9 search queries per class, topped up with manual downloads
- Split 70/15/15 (650 train, 135 validation, 145 test), seed 42, perfectly balanced
- Training augmentation: random resized crop, flip, rotation, colour jitter, grayscale, Gaussian blur and random erasing

The images are not included in this repo because they come from the web. `part_a_dataset.py` can crawl and split a new set.

## Models

**Custom CNN (MalaysianFoodNet)**
- 4 VGG-style double-convolution blocks (32, 64, 128, 256 channels), each with BatchNorm and ReLU
- Global average pooling, then 2 fully connected layers
- 1.31M parameters, He and Xavier initialisation

**ResNet-50 (transfer learning)**
- ImageNet weights, with conv1 to layer2 frozen and layer3 and layer4 fine-tuned
- New head: Linear(2048, 512), BatchNorm, ReLU, Dropout(0.4), Linear(512, 5)
- Differential learning rates: 1e-4 for the backbone, 1e-3 for the head

**Shared training setup:** AdamW, cross-entropy with label smoothing 0.1, batch size 32, up to 30 epochs, early stopping with patience 7, trained on a Tesla T4 GPU (Google Colab).

## What the errors show

Grad-CAM shows the custom CNN focuses on small local textures instead of the whole dish. Its most common mistake is predicting nasi lemak for char kway teow and roti canai. ResNet-50 makes far fewer errors, but still mixes up char kway teow and roti canai when they're plated similarly. Adding Squeeze-and-Excitation blocks is proposed as the next improvement.

## How to run

```bash
pip install -r requirements.txt

# Part A: crawl, split and analyse the dataset
python part_a_dataset.py --download --split --analyse

# Parts B to D: train both models and run the analysis
python train.py --part all
```

Use `--part b` (custom CNN), `c` (ResNet-50) or `d` (analysis) to run one part. On Google Colab, the scripts use `/content/drive/MyDrive/WID3011` automatically when Drive is mounted.

## Files

| File | What it does |
|---|---|
| `part_a_dataset.py` | Image crawler, train/val/test split, augmentation, class distribution |
| `part_b_model.py` | Custom CNN architecture and layer report |
| `part_c_resnet.py` | ResNet-50 fine-tuning setup |
| `train.py` | Main script that trains and evaluates both models |
| `utils.py` | Config, training loop, Grad-CAM and plotting helpers |
| `notebook.ipynb` | Full run on Colab with outputs |
| `results/` | Training histories and plots |

## Tech

Python, PyTorch, torchvision, scikit-learn, matplotlib, seaborn, icrawler

Built for WID3011 Deep Learning, Universiti Malaya.

## Licence

MIT
