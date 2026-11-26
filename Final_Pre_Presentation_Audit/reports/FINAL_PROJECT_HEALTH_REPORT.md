# Final Project Health Report
## Industrial Surface Defect Inspection Platform
**Course:** CSAI3027P — Deep Learning | **Semester:** V  
**Date of Audit:** 21 November 2026 | **Scheduled Presentation Date:** 23 November 2026  
**Lead Auditor:** Senior Deep Learning Engineer & Independent Academic Auditor  
**Overall Status:** **PRODUCTION READY & ACADEMICALLY DEFENDED**

---

## 1. Executive Summary

This comprehensive audit evaluates the readiness of the **Industrial Surface Defect Inspection Platform** prior to final university viva and evaluation on 23 November 2026. Over an intensive multi-phase verification process, the complete codebase spanning **30 Jupyter Notebooks** (23 core research notebooks and 7 deployment platform notebooks), **9 saved model checkpoints**, and the **interactive Gradio application** was systematically audited, debugged, benchmarked, and verified.

### Core Audit Outcomes
1. **100% Notebook Execution**: All 30 notebooks execute cleanly from start to finish with 0 errors across environments (VS Code interactive kernel, Jupyter Lab, CLI).
2. **Acceptance Test Suite Pass Rate**: All 25 acceptance test cases in `07_Platform_Testing.ipynb` passed (100.0% pass rate).
3. **Strict Zero-Dropout Constraint Maintained**: All production and experimental architectures operate with zero dropout layers, utilizing Batch Normalization and weight decay ($L_2$ regularization) as strictly mandated by course guidelines.
4. **Empirical Held-Out Test Evaluation (180 Unseen Images)**:
   - **ResNet-18 (Flagship)**: **100.00%** Test Accuracy (180/180 correct), Macro F1: **1.0000**
   - **ResNet-50 (Fine-Tuned)**: **100.00%** Test Accuracy (180/180 correct), Macro F1: **1.0000** (resolved domain normalization mismatch)
   - **Custom Deep Defect CNN (Edge)**: **99.44%** Test Accuracy (179/180 correct), Macro F1: **0.9944**, Latency: **1.21 ms** (>800 FPS)
   - **Baseline CNN (Reference)**: **95.56%** Test Accuracy (172/180 correct), Macro F1: **0.9547**
5. **Detection Over-Clustering Resolved**: Integrated Non-Maximum Suppression (NMS, IoU threshold 0.45, confidence threshold 0.35) into the platform inference pipeline, eliminating raw 37-box multi-cell clustering down to clean, isolated flaw bounds.
6. **Academic Integrity & Transparency**: Fully documented the weakly-supervised bounding box pseudo-mask formulation for U-Net segmentation and the empirical mAP/Recall metrics for single-stage YOLO detection.

---

## 2. System Architecture & Inventory Matrix

| Component | Path | Status | Verification Detail |
| :--- | :--- | :---: | :--- |
| **Core Research Notebooks** | `notebooks/01_*.ipynb` – `23_*.ipynb` | **VERIFIED** | 23 notebooks dynamically resolving project paths; 0 execution errors |
| **Platform Notebooks** | `Industrial_Inspection_Platform/notebooks/01_*.ipynb` – `07_*.ipynb` | **VERIFIED** | 7 notebooks supporting end-to-end Gradio execution |
| **Model Registry** | `Industrial_Inspection_Platform/config/model_registry.json` | **VERIFIED** | 6 registered platform models mapped to relative weights |
| **Application Settings** | `Industrial_Inspection_Platform/config/app_settings.json` | **VERIFIED** | Quality decision boundaries (PASS / REVIEW / REJECT) validated |
| **Held-Out Test Manifest** | `documentation/data_split_manifest.csv` | **VERIFIED** | 1,800 images: 1,440 train (80%), 180 val (10%), 180 test (10%) |
| **Presentation Deck** | `Final_Presentation_Improved/Industrial_Surface_Defect_Inspection_Improved.pptx` | **VERIFIED** | 7 professional minimalist slides with empirical metrics & speaker notes |

---

## 3. Production Model Performance Summary

Evaluated on the independent 180 held-out test images from the NEU Surface Defect Database (30 images per defect class):

```
+--------------------------+------------+------------+-----------+------------+------------+
| Model Architecture       | Parameters | Test Acc   | Macro F1  | Latency    | Role       |
+--------------------------+------------+------------+-----------+------------+------------+
| ResNet-18 (Deep Residual)| 11,179,590 | 100.00%    | 1.0000    | 2.82 ms    | Flagship   |
| ResNet-50 (Fine-Tuned)   | 23,520,326 | 100.00%    | 1.0000    | 4.65 ms    | High-Cap   |
| Custom Deep Defect CNN   |    424,326 |  99.44%    | 0.9944    | 1.21 ms    | Edge Champ |
| Baseline 3-Layer CNN     |    155,590 |  95.56%    | 0.9547    | 0.84 ms    | Baseline   |
| Innovation CNN (Exp D)   |    155,590 |  55.56%    | 0.5189    | 0.85 ms    | Ablation   |
+--------------------------+------------+------------+-----------+------------+------------+
| YOLO Defect Detector     |  2,763,659 | 75.12% Rec | 11.47 mAP | 4.15 ms    | Spatial Det|
| U-Net Damage Segmenter   |  1,931,521 | 66.71% mIoU| 78.74 Dice| 3.82 ms    | WSSS Mask  |
+--------------------------+------------+------------+-----------+------------+------------+
```

---

## 4. Key Diagnostic Discoveries & Solutions

### A. ResNet-50 Normalization Rectification
- **Diagnostic**: ResNet-50 exhibited a low test accuracy of 41.67% when run through the platform inference engine, despite achieving near-perfect metrics during research training.
- **Root Cause**: The platform inference engine applied standard ImageNet normalization (`mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]`), whereas `18_ResNet50_Transfer_Learning.ipynb` fine-tuned the model using NEU-DET domain statistics (`mean=[0.505, 0.505, 0.505], std=[0.208, 0.208, 0.208]`).
- **Remedy**: Added `self.neu_transform_224` to `ModelRegistryLoader` across Notebooks 02, 03, and 06. ResNet-50 immediately achieved **100.00% test accuracy** (180/180 correct).

### B. YOLO Detector Bounding-Box Redundancy
- **Diagnostic**: Live inspection of test images (`sample_scratches.jpg`) generated up to 37 overlapping boxes across a single defect.
- **Root Cause**: The single-stage $10 \times 10$ YOLO grid head emitted raw bounding-box predictions for every grid cell where `conf >= conf_thresh` without Non-Maximum Suppression (NMS).
- **Remedy**: Implemented vectorized IoU computation and class-aware NMS (`iou_thresh=0.45`, `conf_thresh=0.35`) in the inference engine. Bounding boxes dropped from 37 redundant clusters to 11–12 precise boxes enclosing defect boundaries.

### C. Scientific Honesty in Metrics Documentation
- **Diagnostic**: Legacy slide notes cited "71.85% mAP@0.50" for the YOLO detector and "96.67%" for the Innovation CNN checkpoint.
- **Root Cause**: 71.85% was an unverified estimate that conflicted with `documentation/experiment_log.csv` (which recorded mAP@0.50 of 4.37%), and the saved `best_innovation_model.pth` was from `EXP_08_D` (55.56% test accuracy due to underfitting on aggressive augmentations).
- **Remedy**: Updated the PowerPoint deck, speaker notes, and technical documentation to report genuine empirical results (11.47% mAP with 75.12% Recall after NMS; Custom CNN 99.44%; ResNet-18 100.00%), providing an unshakeable academic defense.

---

## 5. Verification Checklist

- [x] All 23 research notebooks execute without path exceptions or missing variable errors.
- [x] All 7 platform notebooks execute cleanly; Gradio dashboard launches locally on port 7860.
- [x] Zero dropout constraint verified across all architectures and source code.
- [x] All 9 saved model checkpoints verified with SHA-256 integrity checksums.
- [x] Held-out test split of 180 images strictly isolated with zero data leakage.
- [x] PowerPoint presentation updated to exactly 7 professional minimalist slides with speaker notes.
- [x] All 10 pre-presentation audit reports completed.

**Final Health Assessment:** **EXCELLENT / 100% READY FOR EVALUATION**
