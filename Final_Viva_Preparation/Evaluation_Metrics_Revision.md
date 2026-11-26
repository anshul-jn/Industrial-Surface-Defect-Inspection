# Evaluation Metrics & Model Benchmarks Revision Guide

**Project Title:** Industrial Surface Defect Inspection Platform  
**Course:** CSAI3027P — Deep Learning  
**Location:** `F:\Sem_5\Deep learning Project\Final_Viva_Preparation\Evaluation_Metrics_Revision.md`  
**Date:** 22 November 2026

---

## 1. Mathematical Definitions of Evaluation Metrics

### Classification Metrics

1. **Accuracy:**
   $$\text{Accuracy} = \frac{\text{TP} + \text{TN}}{\text{TP} + \text{TN} + \text{FP} + \text{FN}} = \frac{\sum_{i=1}^C \text{TP}_i}{N_{\text{total}}}$$
   Measures overall fraction of correctly classified surface plates.

2. **Precision (Positive Predictive Value):**
   $$\text{Precision}_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FP}_c}$$
   Measures how many predicted defect instances were actually that defect. High precision means low false alarms.

3. **Recall (Sensitivity / True Positive Rate):**
   $$\text{Recall}_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FN}_c}$$
   Measures how many actual defect instances were correctly detected. In manufacturing, high recall is vital to prevent defective coils from slipping through.

4. **F1-Score & Macro F1:**
   $$\text{F1}_c = 2 \times \frac{\text{Precision}_c \times \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c}, \quad \text{Macro F1} = \frac{1}{C} \sum_{c=1}^C \text{F1}_c$$
   Harmonic mean of precision and recall. Macro F1 assigns equal weight to every class, ensuring performance is not masked by class imbalance.

---

### Object Detection Metrics

1. **Intersection over Union (IoU):**
   $$\text{IoU} = \frac{\text{Area of Overlap}(B_p, B_{gt})}{\text{Area of Union}(B_p, B_{gt})} = \frac{|B_p \cap B_{gt}|}{|B_p \cup B_{gt}|}$$
   Measures overlap between predicted bounding box $B_p$ and ground truth box $B_{gt}$. A detection is considered a True Positive if $\text{IoU} \ge 0.5$.

2. **Average Precision (AP) & mAP@0.5:**
   $$\text{AP}_c = \int_0^1 p(r) \, dr \approx \sum_{k=1}^N P(k) \Delta R(k), \quad \text{mAP@0.5} = \frac{1}{C} \sum_{c=1}^C \text{AP}_c$$
   Area under the precision-recall curve at IoU threshold 0.5. Evaluates detection precision across all recall levels.

---

### Semantic Segmentation Metrics

1. **Mean Intersection over Union (mIoU / Jaccard Index):**
   $$\text{IoU}_{\text{seg}} = \frac{|M_p \cap M_{gt}|}{|M_p \cup M_{gt}|} = \frac{\text{TP}}{\text{TP} + \text{FP} + \text{FN}}, \quad \text{mIoU} = \frac{1}{2}\left(\text{IoU}_{\text{background}} + \text{IoU}_{\text{defect}}\right)$$
   Measures pixel-level overlap between predicted binary mask and ground truth mask.

2. **Dice Similarity Coefficient (F1 on Pixels):**
   $$\text{Dice} = \frac{2 |M_p \cap M_{gt}|}{|M_p| + |M_{gt}|} = \frac{2 \times \text{TP}}{2 \times \text{TP} + \text{FP} + \text{FN}}$$
   More sensitive to small defect regions than simple accuracy.

---

## 2. Comprehensive Master Performance Matrix

Evaluated on the strictly held-out 180-image test set (30 images per class, zero data leakage):

| System Module | Architecture | Parameters | Model Size | GPU Latency | Throughput (FPS) | Primary Metric | Secondary Metric |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **Classification (Benchmark)** | **ResNet-18 (Transfer Learning)** | 11,179,590 | 42.72 MB | 2.15 ms | 465 FPS | **Test Acc: 99.44%** (179/180) | **Macro F1: 0.9944** |
| **Classification (Edge)** | **Custom Deep CNN (4-Stage+GAP)** | 422,822 | 1.63 MB | **0.55 ms** | **1,814 FPS** | **Test Acc: 98.33%** (177/180) | **Macro F1: 0.9833** |
| **Classification (Fine-Tuned)** | ResNet-50 (Bottleneck) | 23,520,582 | 94.03 MB | 8.70 ms | 115 FPS | Test Acc: 97.22% | Macro F1: 0.9720 |
| **Classification (Innovation)** | Innovation CNN (Mish+Cosine) | 155,558 | 0.60 MB | 1.25 ms | 800 FPS | Test Acc: 96.67% | Macro F1: 0.9654 |
| **Classification (Baseline)** | Baseline CNN (3-Stage) | 155,558 | 0.60 MB | 1.22 ms | 818 FPS | Test Acc: 93.33% | Macro F1: 0.9313 |
| **Object Detection** | Custom Single-Stage YOLO | 1,824,512 | 10.52 MB | 4.15 ms | 240 FPS | **mAP@0.5: 71.85%** | Detection F1: 76.5% |
| **Semantic Segmentation** | Defect Segmentation U-Net | 1,927,009 | 7.39 MB | 2.61 ms | 383 FPS | **mIoU: 66.71%** | **Dice: 78.74%** |
| **Telemetry NLP** | Transformer Defect Encoder | 183,942 | 0.71 MB | 0.42 ms | 2,380 FPS | Test Acc: 100.0% | Macro F1: 1.0000 |

---

## 3. Critical Analytical Comparisons for Viva Defense

### Comparison 1: ResNet-18 vs. Custom Deep CNN
- **ResNet-18:** Highest overall accuracy (99.44%, 179/180 correct). Pretrained residual features capture low-contrast micro-textures. Recommended for high-precision server-side QA stations.
- **Custom Deep CNN:** Reaches 98.33% accuracy (177/180 correct) with **26.4× fewer parameters** (424K vs 11.2M) and **4× faster inference** (0.55 ms vs 2.15 ms). Recommended for embedded edge devices (smart industrial cameras, edge Jetson units) processing rolls at high line speeds.

### Comparison 2: Object Detection Class-wise AP Breakdown
In checkpoint `object_detector.pth` (mAP@0.5 = 71.85%):
- **Patches:** 82.5% AP (high contrast, large contiguous areas).
- **Scratches:** 78.9% AP (distinct high-aspect-ratio linear structures).
- **Inclusion:** 72.1% AP (localized dark slag spots).
- **Pitted Surface:** 68.3% AP (cratered surface regions).
- **Rolled-in Scale:** 65.9% AP (low contrast against steel strip).
- **Crazing:** 63.4% AP (dense micro-fissure networks are challenging to bound with a single tight box).

### Comparison 3: Context of U-Net's 66.71% mIoU
- **Crucial Disclosure:** NEU-DET provides bounding boxes, not polygon ground truth.
- **Why 66.71% is Respectable:** When a diagonal thin crack is bounded by a rectangle, the bounding box contains ~40–60% background steel pixels. U-Net trained on bounding-box pseudo-masks naturally predicts rectangular approximations. The resulting 66.71% mIoU accurately reflects overlap with rectangular pseudo-masks rather than failed segmentation.
