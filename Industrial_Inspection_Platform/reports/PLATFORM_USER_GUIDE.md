# Industrial Surface Quality Intelligence Platform — User Guide
## Course: CSAI3027P — Deep Learning | Semester: V

---

## 1. Quick Start

### Step 1: Launch the Environment
Open a terminal in the platform notebooks folder and launch Jupyter:
```bash
cd "F:\Sem_5\Deep learning Project\Industrial_Inspection_Platform\notebooks"
jupyter notebook
```

### Step 2: Run Notebook 06
Open [`06_Gradio_Inspection_Dashboard.ipynb`](../notebooks/06_Gradio_Inspection_Dashboard.ipynb) and select **Cell -> Run All**.
The notebook will execute the initialization cell, load the pipeline, and output the local Gradio server URL:
```
Running on local URL:  http://127.0.0.1:7860
```
Open this URL in Google Chrome, Microsoft Edge, or Firefox.

---

## 2. Navigating the 6 Platform Modules

### 🔍 Tab 1: Inspection Studio (Core Single-Plate Inspection)
- **Input Area:** Drag and drop an industrial steel plate surface image into the upload box (or click on one of the pre-loaded examples at the bottom).
- **Controls:**
  - **Classifier Selection:** Choose between `Custom Deep CNN` (fastest), `ResNet-18` (highest accuracy), `ResNet-50` (transfer learning), `Baseline CNN`, or `Innovation CNN`.
  - **Enable Defect Detection:** Toggle YOLO bounding-box visualization on/off.
  - **Enable Damage Segmentation:** Toggle U-Net damaged area mask on/off.
  - **Detection Threshold Slider:** Adjust confidence cutoff ($0.10$ to $0.90$).
  - **Segmentation Threshold Slider:** Adjust mask binarization threshold ($0.10$ to $0.90$).
- **Click "Analyze Surface":**
  - **Visual Overlays:** View the original image, localized bounding boxes (green/orange/red), and semantic heatmap overlay.
  - **Inspection Disposition Badge:** Instant PASS / REVIEW / REJECT verdict with confidence meter.
  - **Quantitative Metrics:** Primary defect class, confidence percentage, detected box count, and estimated damaged surface area percentage.
  - **Classification Probabilities:** Full horizontal distribution chart across all 6 classes.
  - **Export Report:** Click "Export Inspection Report (.md)" to save a timestamped audit report to `outputs/exported_reports/`.

---

### ⚖️ Tab 2: Model Comparison Lab
- **Purpose:** Compare multi-architecture predictions on the same steel surface specimen.
- **How to Use:**
  1. Upload or choose a sample image.
  2. Select 2 or more models (e.g., Custom CNN, ResNet-18, ResNet-50).
  3. Click **"Compare Models"**.
- **Results:**
  - **Consensus Analysis:** Displays whether the models agree unanimously or identify ambiguity.
  - **Comparison Matrix:** Tabular breakdown of Top Prediction, Probability, Inference Latency (ms), and Parameter Count.
  - **Visual Comparison Chart:** Bar charts comparing confidence levels and execution speeds side by side.

---

### 📦 Tab 3: Batch Inspection Queue
- **Purpose:** Process high-throughput manufacturing image queues with error isolation.
- **How to Use:**
  1. Upload multiple `.jpg`/`.png` files simultaneously into the file queue.
  2. Select the processing model.
  3. Click **"Process Batch Inspection"**.
- **Output:**
  - Dynamic progress bar updates as images are processed.
  - Summary KPI cards: Total Plates, Passed, Review Required, Rejected, Failure Rate.
  - Tabular results view with per-file status, confidence, and inspection timestamp.
  - **Download CSV:** Click "Download Batch Results (CSV)" to download the full inspection batch log.

---

### 📊 Tab 4: Quality Analytics
- Provides operational session telemetry:
  - Total inspected plates across the current session.
  - Overall yield rate and defect distribution pie/bar charts.
  - Mean model inference latency and hardware load indicators.

---

### ℹ️ Tab 5: Model Information
- Architectural specifications, layer topologies, parameter counts, and training loss functions for all 7 deep learning models.
- Explanations of core syllabus concepts:
  - Skip connections and gradient highway dynamics ($F(x) + x$).
  - Batch normalization versus dropout in industrial computer vision.
  - Single-stage YOLO grid regression formulation.
  - U-Net encoder-decoder skip concatenation.

---

### 📖 Tab 6: About the Project
- Academic metadata (Course code, university guidelines, project objective).
- Defect Taxonomy Reference: Visual and metallurgical descriptions of the 6 NEU-DET surface defect classes:
  1. **Crazing (Cr):** Network of micro-fissures caused by thermal fatigue.
  2. **Inclusion (In):** Non-metallic oxide/slag entrapment from casting.
  3. **Patches (Pa):** Localized surface oxidation or mechanical imprint.
  4. **Pitted Surface (Ps):** Cavitation and localized scale erosion.
  5. **Rolled-in Scale (Rs):** Embedded iron oxide flakes pressed during rolling.
  6. **Scratches (Sc):** Longitudinal mechanical abrasion gouges.
- Responsible AI & Ethical Disclosures regarding weakly-supervised masks and heuristic decision limits.
