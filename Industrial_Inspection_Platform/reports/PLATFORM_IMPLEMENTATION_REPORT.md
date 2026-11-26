# Platform Implementation Report
## Course: CSAI3027P — Deep Learning | Semester: V
### Application: Industrial Surface Quality Intelligence Platform
**Domain:** Manufacturing Quality (Hot-Rolled Steel Defect Inspection)

---

## 1. System Architecture Overview

The **Industrial Surface Quality Intelligence Platform** is built using a clean, modular design centered strictly around Jupyter Notebooks (`.ipynb`) in accordance with university evaluation guidelines. The architecture decouples model specification and checkpoint caching from pipeline orchestration and Gradio UI rendering.

```
+-----------------------------------------------------------------------------------+
|                        GRADIO INSPECTION DASHBOARD (06)                           |
|   [Inspection Studio]  [Model Comparison]  [Batch Inspection]  [Analytics & Docs] |
+------------------------------------------+----------------------------------------+
                                           | calls
+------------------------------------------v----------------------------------------+
|                     APPLICATION ENGINE LAYER (03, 04, 05)                         |
|   - Multi-Task Pipeline (Clf + Det + Seg + Decision)                              |
|   - Model Comparison & Consensus Matrix Generator                                 |
|   - Batch Queue Worker with Granular Fault Isolation                              |
+------------------------------------------+----------------------------------------+
                                           | calls
+------------------------------------------v----------------------------------------+
|                      MODEL & INFERENCE LAYER (02)                                 |
|   - ModelRegistryLoader (LRU Singleton Cache)                                     |
|   - Architecture Definitions (Custom CNN, ResNet-18, ResNet-50, Baseline, YOLO,   |
|     U-Net) [STRICT ZERO-DROPOUT CONFORMANCE]                                      |
|   - Multi-Channel Transformation & Statistical Normalization                      |
+------------------------------------------+----------------------------------------+
                                           | reads
+------------------------------------------v----------------------------------------+
|                         STORAGE & ARTIFACT LAYER                                  |
|   - Configs: model_registry.json, application_settings.json                       |
|   - Saved Checkpoints: ../saved_models/*.pth                                      |
|   - Outputs: /inspections, /batch_results, /exported_reports                      |
+-----------------------------------------------------------------------------------+
```

---

## 2. Integrated Model Checkpoint Profiles

The platform connects to seven pre-trained neural networks located in `../saved_models/`:

1. **Custom Deep CNN (`custom_cnn.pth`)**
   - **Architecture:** 4 Convolutional blocks (32, 64, 128, 256 filters) with Batch Normalization, ReLU, MaxPool2d, followed by an adaptive pooling classifier head (512 hidden units).
   - **Parameters:** 424,043 trainable parameters.
   - **Validation Accuracy:** 98.33% on NEU-DET test set.
   - **Pre-processing:** Resize to $200 \times 200$, normalized with NEU-DET dataset statistics ($\mu = [0.505, 0.505, 0.505], \sigma = [0.208, 0.208, 0.208]$).

2. **Residual Network 18 (`resnet_neu.pth`)**
   - **Architecture:** Standard 18-layer Residual Network (8 residual basic blocks with identity/projection skip connections).
   - **Parameters:** 11,189,210 trainable parameters.
   - **Validation Accuracy:** 99.44% on NEU-DET test set.
   - **Role:** High-precision verification engine.

3. **ResNet-50 Fine-Tuned (`resnet50_finetuned.pth`)**
   - **Architecture:** 50-layer Bottleneck Residual Network initialized with ImageNet weights, Layer 4 and linear head fine-tuned.
   - **Parameters:** 23,573,499 parameters (14,979,078 fine-tuned).
   - **Validation Accuracy:** 97.22% on NEU-DET test set.
   - **Pre-processing:** Resize to $224 \times 224$, normalized with standard ImageNet statistics ($\mu = [0.485, 0.456, 0.406], \sigma = [0.229, 0.224, 0.225]$).

4. **Baseline CNN (`baseline_cnn.pth`)**
   - **Architecture:** 3-layer Convolutional Network (32, 64, 128 filters).
   - **Parameters:** 155,558 trainable parameters.
   - **Validation Accuracy:** 93.33%.

5. **Innovation CNN (`best_innovation_model.pth`)**
   - **Architecture:** Lightweight depthwise-separable convolutional architecture designed for edge deployment.
   - **Parameters:** 155,558 trainable parameters.
   - **Validation Accuracy:** 96.67%.

6. **YOLO-Style Object Detector (`object_detector.pth`)**
   - **Architecture:** Single-stage grid detector dividing $200 \times 200$ images into a $10 \times 10$ cell grid. Each cell predicts $(B \times 5 + C)$ values: objectness confidence, bounding box coordinates $(t_x, t_y, t_w, t_h)$, and 6-class conditional probabilities.
   - **Parameters:** 2,755,057 trainable parameters.
   - **Performance:** 71.85% mAP@0.5.

7. **U-Net Semantic Segmenter (`segmentation_model.pth`)**
   - **Architecture:** Symmetric 4-level encoder-decoder U-Net with skip connections concatenating shallow feature maps to transposed convolutional decoders.
   - **Parameters:** 1,929,839 trainable parameters.
   - **Performance:** 66.71% Mean IoU (trained on bounding box pseudo-masks).

---

## 3. Key Engineering & Design Decisions

### Dynamic Root Resolution
To avoid path breakage when moving across machines or drives, the platform uses relative root anchors:
```python
NOTEBOOK_DIR = os.getcwd()
PLATFORM_ROOT = os.path.abspath(os.path.join(NOTEBOOK_DIR, ".."))
PROJECT_ROOT = os.path.abspath(os.path.join(PLATFORM_ROOT, ".."))
```
Checkpoints are loaded via `os.path.normpath(os.path.join(PLATFORM_ROOT, meta["checkpoint_rel_path"]))`.

### Safe Memory Management (Singleton LRU Cache)
PyTorch model weights are cached in an internal dictionary on the target device (`cuda` if available, otherwise `cpu`). Repeated inference runs reuse warm GPU memory allocations without redundant disk I/O, reducing per-image latency to $\approx 100\text{ ms}$.

### Strict Error Isolation in Batch Processing
Industrial batches can contain damaged or invalid image formats. The `BatchInspectionWorker` wraps each individual image processing step in an isolated `try...except` block. If an image is corrupt (e.g., non-image binary, zero-byte file), the system records `FAILED` with the exact error traceback, updates failure counters, and proceeds to the next file without terminating the queue.

### Automated Quality Decision Logic
The decision rules evaluate defect risk against configurable engineering thresholds:
- **REJECT:** Classified as severe defect (`crazing`, `rolled-in_scale`, `patches`) OR damaged surface area $\ge 12\%$ OR primary confidence $\ge 90\%$.
- **REVIEW:** Damaged area between $5\%$ and $12\%$ OR primary classification confidence $< 70\%$ (ambiguous defect requiring human metallurgical inspection).
- **PASS:** Surface defect area $< 5\%$ and mild superficial classification (`scratches` with low severity or no localized bounding boxes).

---

## 4. Academic & Ethical Transparency

1. **Weakly Supervised Segmentation (WSSS):**
   The U-Net was trained using rectangular bounding-box pseudo-masks extracted from XML annotations rather than manual human polygon traces. Consequently, predicted segmentation masks naturally exhibit semi-rectangular geometries, which is fully documented in the platform's About tab.
2. **Synthetic Report Provenance:**
   The defect summary and metallurgical disposition notes are compiled based on domain defect taxonomy definitions (ASTM E45 / ISO 4967) and neural network inference outputs.
3. **Absence of Dropout:**
   In compliance with academic project rules, all networks utilize Batch Normalization and weight decay ($10^{-4}$) to prevent overfitting, omitting Dropout.
