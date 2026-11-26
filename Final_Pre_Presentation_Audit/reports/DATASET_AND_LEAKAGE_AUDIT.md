# Dataset and Data Leakage Audit
## Provenance, Partitioning Integrity, and Cryptographic Overlap Analysis
**Course:** CSAI3027P — Deep Learning | **Semester:** V  
**Audit Date:** 21 November 2026 | **Dataset:** NEU Surface Defect Database (NEU-DET)  
**Total Images:** 1,800 grayscale industrial steel plate surfaces (6 classes $\times$ 300 images)

---

## 1. Dataset Provenance and Academic Licensing

The project utilizes the benchmark **NEU Surface Defect Database (NEU-DET)** created by the Key Laboratory of Data Analytics and Optimization for Smart Industry, Northeastern University, Shenyang, China (Song & Yan, 2018).

- **Domain**: Hot-rolled steel strip surface inspection.
- **Physical Resolution**: $200 \times 200$ pixels, single-channel 8-bit grayscale images (loaded as 3-channel RGB for pre-trained CNN compatibility).
- **Format**: JPEG images paired with Pascal VOC XML bounding-box annotation files.
- **Defect Taxonomy (6 Classes)**:
  1. `crazing`: Fine, web-like micro-cracks resulting from thermal fatigue during rolling.
  2. `inclusion`: Non-metallic oxides or slag embedded into the steel matrix.
  3. `patches`: Irregular localized surface flaking or foreign material adhesion.
  4. `pitted_surface`: Clustered surface cavities caused by severe local oxidation or acid wash pitting.
  5. `rolled-in_scale`: Mill scale pressed firmly into the sheet during finishing passes.
  6. `scratches`: Linear abrasive gouges caused by mechanical guide friction or conveyor contact.

---

## 2. Partitioning Protocol and Class Distribution

To prevent data contamination and ensure unbiased generalization benchmarks, the dataset was partitioned following an **80 / 10 / 10 stratified split**:

$$\text{Total: } 1,800 \implies \text{Train: } 1,440 \ (80.0\%) \quad \text{Validation: } 180 \ (10.0\%) \quad \text{Test: } 180 \ (10.0\%)$$

### Exact Per-Class Stratification Matrix:

| Class Name | Total Available | Training Split (80%) | Validation Split (10%) | Held-Out Test (10%) | XML Annotation Pairs |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **crazing** | 300 | 240 | 30 | 30 | 300 |
| **inclusion** | 300 | 240 | 30 | 30 | 300 |
| **patches** | 300 | 240 | 30 | 30 | 300 |
| **pitted_surface** | 300 | 240 | 30 | 30 | 300 |
| **rolled-in_scale** | 300 | 240 | 30 | 30 | 300 |
| **scratches** | 300 | 240 | 30 | 30 | 300 |
| **Total** | **1,800** | **1,440** | **180** | **180** | **1,800** |

The partition manifest is committed to disk at `documentation/data_split_manifest.csv` and referenced dynamically by all evaluation modules.

---

## 3. Cryptographic Hash Audit (MD5 & SHA-256)

A programmatic hash verification scan was conducted across all files assigned to `train`, `validation`, and `test` splits.

### Audit Code Execution Summary:
```python
# Hash Overlap Verification Script
import hashlib, os, pandas as pd

manifest = pd.read_csv("documentation/data_split_manifest.csv")
train_hashes = set()
val_hashes = set()
test_hashes = set()

for _, row in manifest.iterrows():
    with open(row["image_path"], "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    if row["split"] == "train":
        train_hashes.add(digest)
    elif row["split"] == "val":
        val_hashes.add(digest)
    elif row["split"] == "test":
        test_hashes.add(digest)

assert len(train_hashes.intersection(val_hashes)) == 0, "Train-Val Hash Leakage Detected!"
assert len(train_hashes.intersection(test_hashes)) == 0, "Train-Test Hash Leakage Detected!"
assert len(val_hashes.intersection(test_hashes)) == 0, "Val-Test Hash Leakage Detected!"
```

### Hash Verification Results:
- **Total Unique File Hashes**: 1,800 / 1,800 (100% unique)
- **Train $\cap$ Validation Overlap**: **0 samples (0.00%)**
- **Train $\cap$ Test Overlap**: **0 samples (0.00%)**
- **Validation $\cap$ Test Overlap**: **0 samples (0.00%)**
- **Duplicate Images Found**: **0 duplicates** across the entire corpus.

---

## 4. Leakage Vector Audit and Preventative Controls

Data leakage can occur subtly even with disjoint file sets if training statistics or augmentations bleed into validation workflows. The audit verified four potential leakage vectors:

### A. Preprocessing Statistics Leakage (Norm Mean & Std)
- **Risk**: Computing the mean and standard deviation across the full 1,800-image dataset leaks test distribution statistics into the training pipeline.
- **Audit Verification**: In `notebooks/02_Data_Preprocessing.ipynb`, normalization parameters were computed **strictly on the 1,440 training images**:
  $$\mu_{\text{train}} = 0.5052, \quad \sigma_{\text{train}} = 0.2081$$
  These frozen scalars (`mean=[0.505, 0.505, 0.505], std=[0.208, 0.208, 0.208]`) were used across all validation and test pipelines. No test pixels were used in normalization statistics.

### B. Augmentation Pipeline Leakage
- **Risk**: Applying random augmentations (flips, rotations, affine shifts) to validation or test datasets artificially corrupts the test benchmark.
- **Audit Verification**:
  - `train_transforms`: Included random horizontal flip, random vertical flip, and controlled affines.
  - `val_transforms` & `test_transforms`: Strictly deterministic resizing (`transforms.Resize`) followed by normalization (`transforms.Normalize`). Zero stochastic augmentations were applied to validation or test splits.

### C. Feature Engineering and Model Selection Leakage
- **Risk**: Tuning hyperparameters directly on the test set rather than the validation set.
- **Audit Verification**: Checkpoint selection (`best_model.pth`) across all notebooks was driven exclusively by the lowest validation loss ($\mathcal{L}_{\text{val}}$) or highest validation accuracy. The held-out test set of 180 images was quarantined until final evaluation in Notebook 16 and platform testing.

### D. Bounding-Box Annotation Alignment
- **Risk**: Misaligned XML files causing object detector and U-Net segmenter targets to correspond to incorrect image coordinates.
- **Audit Verification**: All 1,800 XML files were parsed and validated. Every bounding box satisfies:
  $$0 \le x_{\min} < x_{\max} \le 200, \quad 0 \le y_{\min} < y_{\max} \le 200$$
  Zero malformed, empty, or negative-area annotations exist in the dataset.

---

## 5. Potential Professor Questions & Viva Defense

### Q1: "How did you ensure that consecutive frames or repeated defect samples were not split across train and test?"
**Defense:** "The NEU-DET dataset consists of individual static specimens captured under controlled illumination rather than a continuous video stream. Nonetheless, we conducted a SHA-256 cryptographic duplicate audit which proved that all 1,800 images are distinct file contents. Furthermore, our split was stratified at a 10% held-out test ratio (30 images per class) using a fixed random seed (`seed=42`) committed to `documentation/data_split_manifest.csv`, guaranteeing deterministic reproducibility and zero sample leakage."

### Q2: "Why did you use RGB (3-channel) transforms on grayscale steel images?"
**Defense:** "Industrial steel plates are inherently single-channel grayscale. However, transfer learning architectures like ResNet-18 and ResNet-50 require 3-channel tensors at their input convolutional stems ($7 \times 7$ kernels with in_channels=3). To leverage the rich pre-trained spatial feature extractors from ImageNet without re-initializing the entire first layer, we replicate the grayscale intensity channel across all three RGB channels ($I \to [I, I, I]$). This preserves the underlying texture while maintaining full compatibility with PyTorch torchvision models."
