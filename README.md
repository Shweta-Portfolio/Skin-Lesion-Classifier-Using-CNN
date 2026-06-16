# Skin Lesion Classification — Custom CNN from Scratch
### HAM10000 Dataset | Baseline CNN vs Optimised CNN vs Transfer Learning (ResNet50)

![Python](https://img.shields.io/badge/Python-3.12-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.10-orange) ![License](https://img.shields.io/badge/License-MIT-green) ![Dataset](https://img.shields.io/badge/Dataset-HAM10000-red)

---

## Project Overview

This project trains two custom CNNs from scratch on the HAM10000 dataset as a
systematic comparison against the ResNet50 transfer learning approach built in
[Project 2 — Transfer Learning Classifier](../skin-lesion-resnet50).

The core research question:

> *How much does transfer learning matter for medical image classification with limited data (~10,000 images)?*

> **Important framing:** This is a research/educational project, not a diagnostic tool. Clinical deployment would require prospective validation, dermatologist oversight, and regulatory approval.

---

## Dataset

| Property | Detail |
|----------|--------|
| Name | HAM10000 (Human Against Machine with 10000 training images) |
| Source | [Kaggle — skin-cancer-mnist-ham10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) |
| Total images | 10,015 dermatoscopic images |
| Classes | 7 skin lesion types |
| Key challenge | Severe class imbalance (nv: 66.9% vs df: 1.1%) |

### Class Distribution

| Code | Condition | Type | Count | % |
|------|-----------|------|-------|---|
| nv | Melanocytic nevi (mole) | Benign | 6705 | 66.9% |
| mel | Melanoma | Malignant | 1113 | 11.1% |
| bkl | Benign keratosis-like lesions | Benign | 1099 | 11.0% |
| bcc | Basal cell carcinoma | Malignant | 514 | 5.1% |
| akiec | Actinic keratoses | Pre-cancerous | 327 | 3.3% |
| vasc | Vascular lesions | Benign | 142 | 1.4% |
| df | Dermatofibroma | Benign | 115 | 1.1% |

---

## Models Built

### CNN V1 — Baseline (64×64, 3 blocks)
- 3 convolutional blocks: 32 → 64 → 128 filters
- BatchNorm + Dropout per block
- 2.4M parameters
- Trained for 20 epochs at lr=1e-3

### CNN V2 — Optimised (128×128, 4 blocks)
- 4 convolutional blocks: 32 → 64 → 128 → 256 filters
- Larger classifier head: 512 → 256 units
- 9.7M parameters
- Trained for 30 epochs at lr=3e-4

### Optimisations Applied (V1 → V2)
| Change | V1 | V2 |
|--------|----|----|
| Image size | 64×64 | 128×128 |
| Conv blocks | 3 | 4 |
| Max filters | 128 | 256 |
| Parameters | 2.4M | 9.7M |
| Learning rate | 1e-3 | 3e-4 |
| Epochs | 20 | 30 |

---

## Class Imbalance Handling

Weighted cross-entropy loss applied across all models — assigning higher penalty
to mistakes on rare classes, directly mirroring the methodology from published
cervical cancer risk prediction and ICU outcome modelling work:

| Class | Weight |
|-------|--------|
| df | 12.441 |
| vasc | 10.040 |
| akiec | 4.369 |
| bcc | 2.785 |
| bkl | 1.302 |
| mel | 1.286 |
| nv | 0.213 |

---

## Results

### Overall Performance

| Model | Accuracy | Balanced Acc | Epochs | Parameters |
|-------|----------|--------------|--------|------------|
| CNN V1 (baseline) | 46% | 39.5% | 20 | 2.4M |
| CNN V2 (optimised) | 50% | 42.1% | 30 | 9.7M |
| ResNet50 (Project 2) | 80% | 83.8% | 10 | 25M |

### Per-Class Recall Comparison

| Class | CNN V1 | CNN V2 | ResNet50 |
|-------|--------|--------|----------|
| akiec | 15% | 20% | 91% |
| bcc | 46% | 44% | 85% |
| bkl | 30% | 35% | 69% |
| df | 0% | 0% | 96% |
| mel | 62% | 43% | 72% |
| nv | 48% | 55% | 81% |
| vasc | 75% | 89% | 93% |

---

## Visualisations

### Model Progression — Old vs New Comparison
![Model Progression](model_progression_comparison.png)

Top row shows the original 2-model comparison (CNN V1 vs ResNet50).
Bottom row shows the full 3-model comparison after optimisation.

### Per-Class Recall — All Three Models
![Three Model Comparison](three_model_comparison.png)

### CNN V1 Confusion Matrix
![CNN V1 Confusion Matrix](cnn_confusion_matrix.png)

### CNN V2 Confusion Matrix
![CNN V2 Confusion Matrix](cnn_v2_confusion_matrix.png)

---

## Key Findings

1. **Transfer learning dominates** — ResNet50 achieved 83.8% balanced accuracy
   in just 10 epochs vs CNN V2's 42.1% in 30 epochs. Pretrained ImageNet features
   give an enormous head start on medical image classification.

2. **df (dermatofibroma) is a critical failure case** — both scratch CNNs scored
   0% recall on df (only 92 training images), while ResNet50 achieved 96%. This
   single result demonstrates why transfer learning is essential for rare classes
   in small medical datasets.

3. **Optimisation helped but couldn't close the gap** — CNN V2 improved balanced
   accuracy from 39.5% to 42.1% through larger images, more layers, and a lower
   learning rate, but remained far below ResNet50.

4. **vasc is learnable from scratch** — both CNNs performed reasonably on vasc
   (75% and 89% recall), likely because vascular lesions have highly distinctive
   visual features (bright red/purple spots) that don't require deep pretrained
   knowledge to detect.

5. **10,000 images is insufficient for scratch CNN training** — published research
   typically requires 100,000+ images for custom CNNs to compete with transfer
   learning on medical imaging tasks.

---

## Limitations

- Both CNNs were still improving at their final epoch — further training may yield
  small additional gains
- Patient-level splitting not performed — same patient may appear in train and test
- More aggressive augmentation on rare classes (df, vasc) could improve rare-class recall
- A larger dataset would likely close the performance gap with transfer learning

---

## Research Context

This project directly extends methodology from published work:

| Paper | Connection |
|-------|-----------|
| Cervical cancer risk prediction (SMOTE/ADASYN) | Same class imbalance problem — weighted loss is the image equivalent |
| ICU patient outcome modelling (AUROC/AUPRC) | Same evaluation philosophy — balanced metrics over raw accuracy |

The comparison between scratch CNNs and transfer learning mirrors findings in
published HAM10000 literature, where transfer learning consistently outperforms
custom architectures on this dataset size.


