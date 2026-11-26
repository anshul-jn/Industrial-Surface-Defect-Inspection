# Industrial Surface Quality Intelligence Platform
## Course: CSAI3027P — Deep Learning (Semester V)
### Domain: Manufacturing Quality — Hot-Rolled Steel Defect Inspection

---

## 1. Project Overview

The **Industrial Surface Quality Intelligence Platform** is an enterprise-grade, browser-based inspection system developed to demonstrate deep learning solutions for automated quality assurance on hot-rolled steel strip surfaces. Powered by the Northeastern University Surface Defect Database (NEU-DET), the platform unifies classification, multi-defect localization, semantic damage segmentation, multi-model consensus, and batch processing into an interactive **Gradio** web dashboard.

The platform is housed within its own self-contained directory (`Industrial_Inspection_Platform`) and interacts with trained PyTorch models residing in `saved_models/` through relative path resolution.

---

## 2. Platform Architecture & Directory Structure

```
Industrial_Inspection_Platform/
├── assets/
│   ├── icons/                          # UI icons and symbols
│   ├── logo/                           # Platform visual headers
│   └── sample_images/                  # 6 verified held-out defect specimens (NEU-DET)
│       ├── sample_crazing.jpg
│       ├── sample_inclusion.jpg
│       ├── sample_patches.jpg
│       ├── sample_pitted_surface.jpg
│       ├── sample_rolled-in_scale.jpg
│       └── sample_scratches.jpg
├── config/
│   ├── application_settings.json       # Decision thresholds (PASS/REVIEW/REJECT), themes
│   └── model_registry.json             # Model metadata, checkpoint paths, architectures
├── notebooks/
│   ├── 01_Platform_Setup.ipynb         # Environment verification, paths, hardware checks
│   ├── 02_Model_Loader_and_Inference.ipynb # PyTorch architectures, cached loader, inference
│   ├── 03_Inspection_Engine.ipynb      # Multi-task inspection pipeline & visual overlays
│   ├── 04_Model_Comparison_Engine.ipynb # Side-by-side model comparison & consensus engine
│   ├── 05_Batch_Inspection_Engine.ipynb # Batch queue processing with strict error isolation
│   ├── 06_Gradio_Inspection_Dashboard.ipynb # Main interactive Gradio dashboard
│   └── 07_Platform_Testing.ipynb       # 25-test acceptance verification test suite
├── outputs/
│   ├── batch_results/                  # Batch inspection CSV logs and summary charts
│   ├── detection_overlays/             # Bounding-box annotated inspection images
│   ├── exported_reports/               # Downloadable Markdown quality inspection reports
│   ├── inspections/                    # Inspection visual records and comparison charts
│   └── segmentation_overlays/          # Pixel-level damaged region overlay masks
├── reports/
│   ├── PLATFORM_IMPLEMENTATION_REPORT.md # Technical implementation details & design decisions
│   ├── PLATFORM_TESTING_REPORT.md      # Full 25-point empirical acceptance matrix (100% pass)
│   ├── PLATFORM_USER_GUIDE.md          # Operator & academic evaluator walkthrough guide
│   └── PLATFORM_FINAL_COMPLETION_REPORT.md # Final project sign-off and academic delivery
└── requirements.txt                    # Python environment specifications
```

---

## 3. Integrated Deep Learning Models

| Model Key | Architecture | Parameters | Test Accuracy / Metric | Primary Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `custom_cnn` | Custom Deep CNN (4 Conv + BN) | 424,043 | **98.33% Acc** | Primary High-Speed Classifier |
| `resnet18` | Deep Residual Network (ResNet-18) | 11,189,210 | **99.44% Acc** | Heavyweight Golden Classifier |
| `resnet50` | ResNet-50 Fine-Tuned (ImageNet) | 23,573,499 | **97.22% Acc** | Transfer Learning Benchmark |
| `baseline_cnn` | Baseline CNN (3 Conv) | 155,558 | **93.33% Acc** | Lightweight Reference Model |
| `innovation_cnn` | Innovation CNN (Depthwise Separable) | 155,558 | **96.67% Acc** | Architectural Efficiency Benchmark |
| `yolo_detector` | Single-Stage Defect Detector | 2,755,057 | **71.85% mAP@0.5** | Multi-Defect Spatial Localization |
| `unet_segmenter`| Symmetric U-Net (Encoder-Decoder) | 1,929,839 | **66.71% mIoU** | Damaged Area Surface Quantification |

*Note: All models strictly adhere to the academic syllabus constraint excluding Dropout layers, utilizing Batch Normalization and L2 weight decay.*

---

## 4. How to Launch and Use the Application

### Prerequisites
1. Python 3.10+ (tested on Python 3.13)
2. PyTorch 2.0+ (CUDA GPU acceleration recommended, CPU supported)
3. Gradio 5.x / 6.x

### Launch Instructions
1. Open Jupyter Lab / Notebook in your terminal:
   ```bash
   cd "F:\Sem_5\Deep learning Project\Industrial_Inspection_Platform\notebooks"
   jupyter notebook
   ```
2. Open [`06_Gradio_Inspection_Dashboard.ipynb`](notebooks/06_Gradio_Inspection_Dashboard.ipynb).
3. Execute the notebook cells sequentially (**Cell -> Run All**).
4. The notebook will initialize the unified inspection engine, pre-load models into GPU VRAM, and launch the Gradio web server.
5. Click on the local URL provided (typically `http://127.0.0.1:7860`) to interact with the full dashboard.

---

## 5. Verification & Testing

The platform includes an automated 25-point acceptance testing suite located in [`07_Platform_Testing.ipynb`](notebooks/07_Platform_Testing.ipynb).
- **Execution Result:** **25/25 Tests Passed (100.0%)**
- Detailed records are preserved in [`reports/PLATFORM_TESTING_REPORT.md`](reports/PLATFORM_TESTING_REPORT.md).
