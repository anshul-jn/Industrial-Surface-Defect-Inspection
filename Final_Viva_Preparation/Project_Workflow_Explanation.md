# Project Workflow & System Architecture Explanation

**Project Title:** Industrial Surface Defect Inspection Platform  
**Application Name:** Industrial Surface Quality Intelligence Platform  
**Course:** CSAI3027P — Deep Learning  
**Location:** `F:\Sem_5\Deep learning Project\Final_Viva_Preparation\Project_Workflow_Explanation.md`  
**Date:** 22 November 2026

---

## 1. End-to-End System Workflow Diagram

```
                 [ Raw Steel Strip Surface Plate ]
               (User Upload: JPG/PNG, Grayscale/RGB)
                                 │
                                 ▼
                 [ Pipeline Preprocessing Module ]
             1. Check & Convert to 1-Channel Grayscale
             2. Bilinear Resize to Exactly 200 × 200
             3. Standardize: x_norm = (x - 0.505) / 0.208
             4. Convert to PyTorch Tensor [1, 1, 200, 200]
                                 │
         ┌───────────────────────┼───────────────────────┐
         ▼                       ▼                       ▼
  [ Branch 1: Classifier ]  [ Branch 2: Detector ]  [ Branch 3: Segmenter ]
  - Custom Deep CNN (0.55ms) - Custom YOLO (4.15ms)  - U-Net (2.61ms)
  - Output: 6-Class Probs    - 7x7 Spatial Grid      - Output: Pixel Heatmap
  - e.g., Crazing (99.0%)    - Bounding Boxes [x,y,w,h]- Damage Area (e.g. 69.9%)
         │                       │                       │
         └───────────────────────┼───────────────────────┘
                                 ▼
                [ Quality Intelligence Engine ]
         - Rule-Based Engineering Heuristic Evaluation:
           * If Structural Flaw (Crazing/Scale) > 80% OR Area > 20% -> REJECT (Scrap)
           * If Surface Blemish (Patches/Pitted/Scratch) & 5-20% Area -> REVIEW (Buff)
           * If Defect Confidence < 50% AND Damage Area < 5% -> PASS (Package)
                                 │
                                 ▼
             [ Actionable Manufacturing QA Dossier ]
       1. Visual Inspection Plate with Bounding Boxes
       2. Translucent Damage Mask Overlay & Heatmap
       3. Posterior Confidence Bar Chart
       4. Quality Decision Badge (PASS / REVIEW / REJECT)
       5. One-Click Exportable Markdown Inspection Certificate
```

---

## 2. Step-by-Step Technical Breakdown

### Step 1: Image Ingestion & Input Validation
- **Input Flexibility:** Accepts arbitrary single-plate surface images in `.jpg`, `.jpeg`, or `.png` formats, as well as pre-staged benchmark samples.
- **Color Format Handling:** Converts RGBA (4 channels) or RGB (3 channels) to single-channel 8-bit grayscale via `PIL.Image.convert('L')`.
- **Spatial Conformity:** Resizes images to fixed $200 \times 200$ dimensions using bilinear interpolation.

### Step 2: Distribution Standardization
- Normalization is performed using parameters calculated exclusively on the training partition:
  $$x_{\text{norm}} = \frac{x - 0.5052}{0.2081}$$
- Inputs are cast to `torch.float32` and unsqueezed into batch shape `[1, 1, 200, 200]`.
- The tensor is transferred to the active execution device (CUDA GPU or CPU).

### Step 3: Tri-Modal Multi-Task Inference
All models run inside a `torch.inference_mode()` context manager to disable gradient computation and optimize GPU kernel dispatch:

1. **Classification Backbone:**
   - Evaluates the plate through the selected model (Custom Deep CNN, ResNet-18, Baseline CNN, Innovation CNN, or ResNet-50).
   - Generates logits $\mathbf{z} \in \mathbb{R}^6$, squashed via Softmax:
     $$P(y = c \mid \mathbf{x}) = \frac{e^{z_c}}{\sum_{j=1}^6 e^{z_j}}$$
   - Determines the primary defect class and full posterior probability distribution.

2. **Custom Single-Stage YOLO Object Detector:**
   - Evaluates the plate across a $7 \times 7$ grid.
   - For each cell, predicts box coordinates $(x, y, w, h)$, objectness confidence, and class probabilities.
   - Non-Maximum Suppression (NMS) with an IoU threshold of 0.5 and confidence threshold of 0.25 filters duplicate overlapping boxes, returning final verified defect locations.

3. **U-Net Semantic Segmentation:**
   - Generates raw output logits of shape `[1, 1, 200, 200]`.
   - Sigmoid activation yields continuous pixel defect probabilities $p_{i,j} \in [0, 1]$.
   - Binary thresholding ($p_{i,j} \ge 0.5$) generates the defect mask.
   - Computes damaged surface area percentage:
     $$\text{Damaged Area (\%)} = \frac{\sum_{i,j} \mathbb{I}(p_{i,j} \ge 0.5)}{200 \times 200} \times 100\%$$

### Step 4: Quality Intelligence Decision Mapping
The quality grade is assigned through deterministic engineering rules:
- **REJECT:** Critical metallurgical flaw that causes structural failure (Crazing, Rolled-in Scale) with confidence $> 80\%$, OR overall surface damage $> 20\%$. Recommended mill action: Scrap and divert to furnace melt.
- **REVIEW:** Localized surface blemish (Patches, Pitted Surface, Scratches, Inclusion) with damage coverage between $5\%$ and $20\%$. Recommended mill action: Surface buffing / secondary grinding station.
- **PASS:** Defect confidence $< 50\%$ and surface damage $< 5\%$. Recommended mill action: Approved for packaging and customer shipment.

### Step 5: Report Synthesis & Gradio UI Rendering
- Combines predicted classes, confidence distributions, bounding boxes, damage overlays, and decision badges into a clean reactive UI.
- Generates a timestamped, cryptographically hashable Markdown inspection audit report exportable to plant Manufacturing Execution Systems (MES).

---

## 3. Key Viva Defense Highlights
- **Total Latency:** End-to-end model inference takes under 10 ms on GPU (Custom CNN 0.55 ms, YOLO 4.15 ms, U-Net 2.61 ms). UI rendering adds ~150–250 ms, keeping total user turnaround comfortably under 500 ms.
- **Modularity:** An operator can run classification alone for ultra-fast sorting (>1,800 FPS), triggering detection and segmentation only when an anomaly is flagged.
