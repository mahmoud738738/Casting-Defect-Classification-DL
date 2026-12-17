# Casting Defect Classification & Automated Visual Inspection (DL)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x%20%7C%20Keras-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Gaussian%20%2B%20CLAHE-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![MobileNetV2](https://img.shields.io/badge/MobileNetV2%20Test%20Acc-100.00%25-2EA44F)](#experimental-results)
[![University](https://img.shields.io/badge/NINU-Faculty%20of%20Engineering-24314D)](#team--academic-context)

An end-to-end, leak-free **Deep Learning & Computer Vision** system for automated visual inspection of cast metal impellers (`ok_front` vs. `def_front`), combining **byte-level MD5 deduplication**, deterministic **Gaussian + CIE LAB CLAHE** image enhancement, a controlled **Custom CNN vs. Two-Phase MobileNetV2** benchmark, **Grad-CAM** explainability, and a **4-sided reflective pyramid hologram** export.

---

## Overview

Manual visual inspection of machined cast metal impellers suffers from fatigue, subjectivity, and specular glare. This project delivers a reproducible 5-stage inspection pipeline:

1. **Data Indexing & MD5 Data Leakage Prevention:** Computes 128-bit MD5 checksums across all 7,348 raw images (indexing `train/` before `test/`) and drops **64 exact byte-level duplicates**, guaranteeing **0% train–val–test overlap**.
2. **Deterministic Image Processing:** Applies `3×3` Gaussian denoising followed by **CIE LAB CLAHE** (`clipLimit=2.0`, `tileGridSize=8×8`) strictly on the luminance (`L`) channel to sharpen subtle rim notches and pinholes without color distortion.
3. **Controlled Dual-Model Benchmark:** Compares a lightweight **Custom CNN** trained from scratch (`110,018` parameters) against **Two-Phase Fine-Tuned MobileNetV2** (`2,427,330` parameters: 10 frozen-head epochs + 10 selective fine-tuning epochs on the last 30 layers with frozen BatchNorm).
4. **Quantitative Evaluation & Error Analysis:** Evaluates Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrices on strictly unseen test parts, exporting False Positive / False Negative failure pairs for root-cause analysis.
5. **Explainable AI (Grad-CAM) & 4-Sided Hologram:** Extracts Grad-CAM saliency heatmaps (`conv3_last` & `out_relu`) and exports a `1524×1524` 4-sided cross hologram PNG for reflective pyramid inspection displays.

**Classification Target (Binary):**
- `ok_front` (`Class 0 — Pass`): Defect-free cast impeller
- `def_front` (`Class 1 — Defective`): Rim notches, pinholes, blowholes, burrs, or cracks

---

## Dataset

Built on the **Casting Product Image Data for Quality Inspection** dataset (`300×300` RGB JPEG images) with strict byte-level MD5 deduplication (`SEED = 42`):

| Split | Image Count | Details |
| :--- | :---: | :--- |
| **Raw Source Dataset** | 7,348 | Original `train/` + `test/` images |
| **MD5 Duplicates Removed** | -64 | Byte-identical cross-split & intra-split duplicates dropped |
| **Training Set** | 5,638 | 85% of deduplicated train pool + train-only augmentation |
| **Validation Set** | 995 | Stratified 15% of train pool for EarlyStopping & LR decay |
| **Held-Out Test Set** | 651 | `453 def_front` / `198 ok_front` (strictly unseen) |
| **Total Unique Images** | **7,284** | **0 train / val / test overlap** |

> **Dataset Source:** [Casting Product Image Data for Quality Inspection on Kaggle](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product)  
> **Note:** The raw image folder (`data/`) is excluded from GitHub via `.gitignore` due to size. Download the dataset from Kaggle and place it under `data/` before re-running training.

---

## Pipeline Architecture

```
Raw 300×300 Casting Images (7,348)
               |
               v
Stage 1: Byte-Level MD5 Deduplication (-64 dupes -> 7,284 unique)
         └── Stratified Split: 5,638 Train / 995 Val / 651 Test (0% Leakage)
               |
               v
Stage 2: Deterministic OpenCV Enhancement
         ├── 3×3 Gaussian Blur (speckle noise suppression)
         ├── BGR -> CIE LAB -> CLAHE on L-channel (clip=2.0, grid=8×8)
         └── Resize 224×224 (INTER_AREA) + Train-Only Augmentation
               |
       +-------+-------+
       |               |
       v               v
Custom CNN Baseline   MobileNetV2 (Two-Phase Transfer Learning)
(110K Params, 20 ep)  (2.43M Params: 10 ep Head + 10 ep Fine-Tune)
       |               |
       +-------+-------+
               |
               v
Stage 4 & 5: Evaluation (n=651), FP/FN Export, Grad-CAM & 4-Sided Hologram
```

---

## Experimental Results

Evaluated on the held-out leak-free test set (**`n = 651` unique parts**):

| Model | Parameters | Test Accuracy | Defect Precision | Defect Recall | Defect F1 | ROC-AUC | Errors |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Custom CNN (Baseline)** | 110,018 | 80.49% | 84.24% | 88.52% | 86.33% | 89.93% | 127 / 651 |
| **MobileNetV2 (Fine-Tuned)** | **2,427,330** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **0 / 651** |

> **Key Takeaway:** Two-phase fine-tuned **MobileNetV2** achieved **+19.51% higher test accuracy**, **+11.48% higher defect recall**, and **zero False Positives / zero False Negatives** on all 651 held-out test parts.

---

## Visual Analysis

### Training & Validation Curves (Accuracy & Loss)
![Training Curves](outputs/training_curves.png)

### Confusion Matrices — Custom CNN vs. MobileNetV2
| Custom CNN (Baseline) | MobileNetV2 (Fine-Tuned) |
| :---: | :---: |
| ![Custom CNN CM](outputs/custom_cnn_confusion_matrix.png) | ![MobileNetV2 CM](outputs/mobilenetv2_confusion_matrix.png) |

### Explainable AI — Grad-CAM Saliency Overlays
#### Custom CNN (`conv3_last`)
![Custom CNN Grad-CAM](outputs/custom_cnn/gradcam/gradcam_examples.png)

#### MobileNetV2 (`out_relu`)
![MobileNetV2 Grad-CAM](outputs/mobilenetv2/gradcam/gradcam_examples.png)

### 4-Sided Reflective Pyramid Hologram Export (`1524 × 1524 px`)
![4-Sided Hologram](outputs/custom_cnn_hologram_4sided.png)

---

## Project Structure

```
Casting-Defect-Classification-DL/
├── casting_defect_classification .ipynb             # End-to-end training, MD5 dedup, Grad-CAM & hologram notebook
├── Casting_Defect_Classification_Proposal .pdf      # Project Proposal & 8-Week Work Plan (10 pages)
├── Casting_Defect_Classification_Report .pdf        # Final Technical Course Project Report (13 pages)
├── Casting_Defect_Classification_power point.pptx   # Defense Presentation Deck (15 slides)
├── requirements.txt                                 # Python dependencies
└── outputs/
    ├── custom_cnn_baseline.keras                    # Baseline Custom CNN model
    ├── custom_cnn_best.keras                        # Best checkpoint Custom CNN
    ├── mobilenetv2_best.keras                       # Best checkpoint MobileNetV2
    ├── mobilenetv2_finetuned.keras                  # Fine-tuned MobileNetV2 model (100% test acc)
    ├── model_comparison.csv                         # Quantitative benchmark metrics
    ├── training_curves.png                          # Accuracy & loss trajectories
    ├── custom_cnn_confusion_matrix.png              # Custom CNN confusion matrix
    ├── mobilenetv2_confusion_matrix.png             # MobileNetV2 confusion matrix
    ├── custom_cnn_hologram_4sided.png               # 1524×1524 4-sided pyramid hologram
    ├── custom_cnn/                                  # Custom CNN Grad-CAM & misclassified FP/FN exports
    └── mobilenetv2/                                 # MobileNetV2 Grad-CAM exports
```

---

## Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/mahmoud738738/Casting-Defect-Classification-DL.git
cd Casting-Defect-Classification-DL
```

### 2. Install Dependencies
```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Run the Notebook
```bash
jupyter notebook "casting_defect_classification .ipynb"
```

---

## Documentation & Deliverables

- **Project Proposal (PDF):** [`Casting_Defect_Classification_Proposal .pdf`](Casting_Defect_Classification_Proposal%20.pdf)
- **Final Technical Report (PDF):** [`Casting_Defect_Classification_Report .pdf`](Casting_Defect_Classification_Report%20.pdf)
- **Presentation Deck (PPTX):** [`Casting_Defect_Classification_power point.pptx`](Casting_Defect_Classification_power%20point.pptx)
- **Jupyter Notebook:** [`casting_defect_classification .ipynb`](casting_defect_classification%20.ipynb)

---

## Team & Academic Context

**Institution:** Faculty of Engineering, New Ismailia National University (NINU), Egypt  
**Course:** Image Processing & Deep Learning  
**Instructor:** Dr. Ahmed Magdy  
**Supervising TAs:** Eng. Sondos Ahmed Hamdi • Eng. Omar Alhossiny • Eng. Samaa Hany  

**Project Team:**
1. **Mahmoud Khaled Elsayed Nabawy (Team Leader)** — Explainable AI (Grad-CAM), Hologram & Docs Lead
2. **Mostafa Mohamed Ahmed Abdelnaby** — Data Engineering & MD5 Hygiene Lead
3. **Ammar Abdelfattah Gouda Saleh** — Image Processing & Augmentation Lead
4. **Mohamed Elsayed Ibrahim Mohamed** — Baseline CNN & Training Pipeline Lead
5. **Mohamed Hussein Salah Hassan** — Transfer Learning & Evaluation Lead
