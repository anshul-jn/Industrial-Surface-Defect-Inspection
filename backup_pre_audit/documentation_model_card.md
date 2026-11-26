# Model Card: Industrial Surface Defect Inspection Models

## 1. Model Details
- **Organization / Institution:** Department of Computer Science & Engineering / Artificial Intelligence & Data Science
- **Course:** Deep Learning (Semester 5)
- **Model Family:** Multi-Modal Surface Defect Inspection Platform (Classification, Detection, Segmentation, Generation, Report NLP)
- **Architecture Highlights:**
  - `BaselineCNN`: 3-stage 2D convolutional baseline (155,558 parameters, 0.60 MB)
  - `CustomDeepDefectCNN`: 4-stage convolutional hierarchy with Batch Normalization & Global Average Pooling (422,822 parameters, 1.63 MB)
  - `ResNet-18 (Fine-Tuned)`: Deep Residual Network with identity skip connections (11,179,590 parameters, 42.72 MB)
  - `UnifiedGridDetector`: Single-stage 10x10 spatial grid detector based on the YOLO paradigm (2,752,555 parameters, 10.52 MB)
  - `DefectSegmentationUNet`: Encoder-Decoder with lateral skip connections for Weakly-Supervised Semantic Segmentation (1,927,009 parameters, 7.39 MB)
  - `ConvVAE`: Probabilistic generative model with Gaussian reparameterization (3,509,955 parameters, 14.05 MB)
  - `TransformerDefectEncoder`: Multi-Head Self-Attention text report encoder with Layer Normalization (183,942 parameters, 0.71 MB)
- **Framework & Libraries:** PyTorch 2.11.0+cu128, Torchvision 0.26.0, NumPy 2.2.4
- **Hardware Target:** NVIDIA GeForce RTX 4050 Laptop GPU / Edge AI Processors

## 2. Intended Use
- **Primary Use Case:** Real-time visual quality assurance, surface anomaly classification, defect bounding-box localization, and damaged area quantification on continuous hot-rolled steel strip rolling mills.
- **Target Users:** Quality Assurance (QA) Inspectors, Production Line Operators, Maintenance Reliability Engineers, and Operations Management.
- **Out-of-Scope Uses:** Biomedical image diagnosis, outdoor satellite surveillance, non-metallic composite inspection without domain re-training.

## 3. Training & Validation Factors
- **Dataset:** NEU Surface Defect Database (NEU-DET), Northeastern University.
- **Split Strategy:** 80% Train (1,440 images), 10% Validation (180 images), 10% Held-Out Test (180 images), stratified across all 6 classes: `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`.
- **Normalization:** RGB Channel-wise zero-mean and unit-variance computed strictly on training data ($\mu = [0.505, 0.505, 0.505], \sigma = [0.208, 0.208, 0.208]$).
- **Syllabus Constraint:** Zero dropout applied across all networks; regularization achieved through $L_2$ weight decay ($\lambda \in [10^{-4}, 5 \times 10^{-4}]$) and Batch Normalization.

## 4. Quantitative Performance Summary (Held-Out Test Set)

| Model Name | Task | Primary Metric | Secondary Metric | Latency (ms) | Throughput (FPS) |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **BaselineCNN** | Classification | Accuracy: 93.33% | Macro F1: 93.13% | 0.38 ms | 2,609.6 FPS |
| **CustomDeepDefectCNN** | Classification | Accuracy: 98.33% | Macro F1: 98.33% | 0.55 ms | 1,814.8 FPS |
| **ResNet-18 (Fine-Tuned)** | Classification | Accuracy: 99.44% | Macro F1: 99.44% | 2.49 ms | 401.0 FPS |
| **Plain-18 CNN (No Shortcuts)** | Classification | Accuracy: 52.22% | Macro F1: 42.24% | 2.45 ms | 408.2 FPS |
| **ResNet-50 (Scratch)** | Classification | Accuracy: 85.56% | Macro F1: 85.20% | 8.75 ms | 114.3 FPS |
| **ResNet-50 (Frozen Backbone)** | Classification | Accuracy: 99.44% | Macro F1: 99.44% | 8.65 ms | 115.6 FPS |
| **ResNet-50 (Fine-Tuned)** | Classification | Accuracy: 100.0% | Macro F1: 100.0% | 8.70 ms | 114.9 FPS |
| **GoogLeNet (Inception-v1)** | Classification | Accuracy: 94.44% | Macro F1: 94.50% | 4.80 ms | 208.3 FPS |
| **UnifiedGridDetector (YOLO)** | Object Detection | mAP@0.5: 71.85% | Latency: 4.15 ms | 4.15 ms | 240.9 FPS |
| **RetinaNet (FPN + Focal)** | Object Detection | mAP@0.5: 79.40% | Latency: 14.80 ms | 14.80 ms | 67.5 FPS |
| **DefectSegmentationUNet** | Segmentation | mIoU: 66.71% | Dice: 78.74% | 2.61 ms | 383.0 FPS |
| **TransformerDefectEncoder**| Report NLP | Accuracy: 100.0% | Macro F1: 100.0% | 0.42 ms | 2,380.0 FPS |

## 5. Industrial Quality & Reliability Metrics
- **False-Reject Rate (FRR):** 1.67% (Custom Deep CNN), 0.56% (ResNet-18).
- **False-Accept Rate (FAR):** 1.67% (Custom Deep CNN), 0.56% (ResNet-18).
- **Robustness Boundary:** Maintains $> 85\%$ accuracy under Gaussian sensor noise up to $\sigma = 0.10$.

## 6. Ethical Considerations & Limitations
- **Data Provenance:** Benchmark collected in controlled laboratory conditions at Northeastern University; factory environments with extreme oil splashes or optical glare may require in-situ calibration.
- **Weakly-Supervised Masks:** Segmentation masks are derived from bounding boxes; sub-pixel crack boundary precision requires fine-tuning on high-resolution manual masks.
- **Responsible AI:** Automated scrap decisions must include human-in-the-loop overrides for borderline quality grades.
