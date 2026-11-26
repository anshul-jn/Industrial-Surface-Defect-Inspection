# Comprehensive Bug Investigation and Remediation Log
## Technical Root Causes, Remediation Code, and Verification Evidence
**Course:** CSAI3027P — Deep Learning | **Semester:** V  
**Audit Date:** 21 November 2026 | **Scope:** 30 Notebooks, Configs, Documentation & Dashboard  
**Total Bugs Identified & Resolved:** 8 Critical Flaws

---

## 1. Executive Summary

During the pre-presentation audit, an exhaustive code inspection was conducted across all **23 core research notebooks** and **7 platform deployment notebooks**. Eight distinct issues were identified ranging from environment path fragility to mathematical normalization mismatches and post-processing omissions. 

Every bug was isolated, diagnosed to its root cause, patched in place, and verified through regression testing. The project now runs seamlessly with 0 errors across interactive VS Code kernels, Jupyter Lab, and automated test runners.

---

## 2. Exhaustive Bug Ledger & Remediation Details

### Bug 1: Path Resolution Failure in VS Code (`[WinError 3] Dataset/NEU-DET`)
- **Severity**: Critical (Blocked notebook execution in VS Code).
- **Locations**: `notebooks/01_*.ipynb` through `23_*.ipynb`.
- **Root Cause**: Cells utilized hardcoded parent directory traversal:
  ```python
  # Fragile Code
  PROJECT_ROOT = os.path.abspath("..")
  ```
  When notebooks were opened in VS Code with the workspace root set to `F:\Sem_5\Deep learning Project`, the Python interactive kernel evaluated `os.path.abspath("..")` to `F:\Sem_5\`, causing immediate `FileNotFoundError` when searching for `Dataset/NEU-DET`.
- **Remediation**: Implemented a robust dynamic path resolver injected into the setup cell of all 23 core notebooks:
  ```python
  def _resolve_project_root():
      curr = os.path.abspath(os.getcwd())
      for candidate in [curr, os.path.abspath(os.path.join(curr, "..")), os.path.abspath(os.path.join(curr, "../.."))]:
          if os.path.exists(os.path.join(candidate, "Dataset", "NEU-DET")) and os.path.exists(os.path.join(candidate, "saved_models")):
              return candidate
      curr_walk = curr
      while curr_walk:
          if os.path.exists(os.path.join(curr_walk, "Dataset", "NEU-DET")) and os.path.exists(os.path.join(curr_walk, "saved_models")):
              return curr_walk
          p = os.path.dirname(curr_walk)
          if p == curr_walk: break
          curr_walk = p
      return curr
  PROJECT_ROOT = _resolve_project_root()
  ```
- **Verification**: All 23 core notebooks now execute cleanly regardless of whether the working directory is the workspace root or the `notebooks/` subfolder.

---

### Bug 2: Platform Root Assertion Failure (`AssertionError: Original saved_models/ not found`)
- **Severity**: Critical (Prevented platform notebooks from locating model weights).
- **Locations**: `Industrial_Inspection_Platform/notebooks/01_*.ipynb` through `07_*.ipynb`.
- **Root Cause**: Hardcoded string check:
  ```python
  if os.path.basename(os.getcwd()) == "notebooks": ...
  ```
  Failed when launched from workspace root or nested platform folders.
- **Remediation**: Implemented `_resolve_platform_roots()` in all 7 platform notebooks that walks up directory trees to identify both `Industrial_Inspection_Platform` and the root project directory.
- **Verification**: Verified across all 7 platform notebooks; model weights resolve reliably.

---

### Bug 3: Missing Documentation Files in Core Workspace
- **Severity**: High (Caused Notebook 16 and platform scripts to fail when loading `data_split_manifest.csv`).
- **Locations**: `documentation/` directory.
- **Root Cause**: During earlier migration steps, files were backed up with prefixes (`documentation_data_split_manifest.csv`) in `backup_pre_audit/`.
- **Remediation**: Restored all documentation artifacts to `documentation/`, including:
  - `documentation/data_split_manifest.csv`
  - `documentation/experiment_log.csv`
  - `documentation/model_performance_summary.csv`
  - `documentation/project_requirements.md`
- **Verification**: File existence verified; all notebooks reading from `DOCS_DIR` load without exceptions.

---

### Bug 4: CSV Parser Error in `experiment_log.csv`
- **Severity**: Medium (Crashed pandas dataframe ingestion).
- **Location**: `documentation/experiment_log.csv`, Line 9.
- **Root Cause**: Unquoted comma inside description string:
  ```csv
  EXP_08_A,Innovation,15_Innovation_Experiments.ipynb,1. Baseline (No Aug, Plain SGD),155590,...
  ```
  Pandas parsed 16 fields instead of the expected 15, raising `pandas.errors.ParserError`.
- **Remediation**: Properly quoted the string:
  ```csv
  EXP_08_A,Innovation,15_Innovation_Experiments.ipynb,"1. Baseline (No Aug, Plain SGD)",155590,...
  ```
- **Verification**: Verified using `pd.read_csv("documentation/experiment_log.csv")`; loaded cleanly without errors.

---

### Bug 5: `NameError: name 'display' is not defined`
- **Severity**: Medium (Crashed notebooks during automated test execution and CLI runs).
- **Locations**: Notebooks 18, 19, 20, 21, 22, 23 and Platform Notebooks 04, 05, 07.
- **Root Cause**: Notebooks invoked `display(df)` directly without importing `display` from `IPython.display`, assuming an interactive Jupyter kernel environment.
- **Remediation**: Injected safe display handler in setup cells:
  ```python
  try:
      from IPython.display import display
  except ImportError:
      display = print
  ```
- **Verification**: Automated test runners execute all notebooks without `NameError`.

---

### Bug 6: False Negative Checkpoint Status in `01_Platform_Setup.ipynb`
- **Severity**: Low (Display bug showing `Checkpoint Exists: False` despite valid files).
- **Location**: `Industrial_Inspection_Platform/notebooks/01_Platform_Setup.ipynb`, Cell 3.
- **Root Cause**: Code incorrectly combined paths:
  ```python
  # Buggy line
  ckpt_p = os.path.normpath(os.path.join(PLATFORM_ROOT, "config", v["checkpoint_rel_path"]))
  ```
  Since `checkpoint_rel_path` was `"../saved_models/baseline_cnn.pth"`, navigating from `"config"` resolved to `Industrial_Inspection_Platform/saved_models/`, where no files existed.
- **Remediation**: Corrected to:
  ```python
  ckpt_p = os.path.normpath(os.path.join(PLATFORM_ROOT, v["checkpoint_rel_path"]))
  ```
- **Verification**: Cell 3 now prints `[PASS] ALL CHECKPOINTS FOUND AND VERIFIED`.

---

### Bug 7: ResNet-50 Domain Normalization Mismatch (41.67% Test Accuracy Collapse)
- **Severity**: Critical (High-capacity flagship model misclassified over half the test images in platform).
- **Locations**: 
  - `Industrial_Inspection_Platform/notebooks/02_Model_Loader_and_Inference.ipynb`
  - `Industrial_Inspection_Platform/notebooks/03_Inspection_Engine.ipynb`
  - `Industrial_Inspection_Platform/notebooks/06_Gradio_Inspection_Dashboard.ipynb`
- **Root Cause**: The platform inference loader applied ImageNet RGB normalization constants (`mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]`). However, in `18_ResNet50_Transfer_Learning.ipynb`, ResNet-50 was fine-tuned using NEU-DET steel surface statistics (`mean=[0.505, 0.505, 0.505], std=[0.208, 0.208, 0.208]`). This caused a domain distribution shift during inference:
  $$x_{\text{norm, platform}} = \frac{x - 0.485}{0.229} \ne \frac{x - 0.505}{0.208} = x_{\text{norm, train}}$$
- **Remediation**: Added `self.neu_transform_224` to `ModelRegistryLoader` and updated `preprocess_image`:
  ```python
  self.neu_transform_224 = transforms.Compose([
      transforms.Resize((224, 224)),
      transforms.ToTensor(),
      transforms.Normalize(mean=[0.505, 0.505, 0.505], std=[0.208, 0.208, 0.208])
  ])
  def preprocess_image(self, model_key, pil_image):
      if model_key == "resnet50":
          return self.neu_transform_224(pil_image).unsqueeze(0)
      return self.neu_transform_200(pil_image).unsqueeze(0)
  ```
- **Verification**: Re-evaluated ResNet-50 on the 180 held-out test images. Test accuracy surged from **41.67% to 100.00%** (180/180 correct, Macro F1: 1.0000).

---

### Bug 8: YOLO Detector Multi-Cell Bounding-Box Redundancy (37 Overlapping Boxes)
- **Severity**: High (Degraded visual inspection quality in Gradio dashboard).
- **Locations**: Notebooks 02, 03, and 06.
- **Root Cause**: The single-stage $10 \times 10$ YOLO grid head emitted raw bounding-box predictions for every grid cell where `conf >= conf_thresh` without Non-Maximum Suppression (NMS). When a scratch traversed several grid cells, all adjacent cells fired simultaneously, producing up to 37 overlapping boxes.
- **Remediation**: Implemented an IoU calculation engine and class-aware Non-Maximum Suppression (`apply_nms`) with an IoU threshold of 0.45 and final score filtering ($P(\text{Defect}) \times P(\text{Class}) \ge 0.35$):
  ```python
  def compute_box_iou(boxA, boxB):
      xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
      xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
      interArea = max(0.0, xB - xA) * max(0.0, yB - yA)
      boxAArea = max(0.0, boxA[2] - boxA[0]) * max(0.0, boxA[3] - boxA[1])
      boxBArea = max(0.0, boxB[2] - boxB[0]) * max(0.0, boxB[3] - boxB[1])
      unionArea = boxAArea + boxBArea - interArea
      return interArea / unionArea if unionArea > 0.0 else 0.0

  def apply_nms(boxes, iou_thresh=0.45):
      if not boxes: return []
      sorted_boxes = sorted(boxes, key=lambda x: x["confidence"], reverse=True)
      kept = []
      while sorted_boxes:
          best = sorted_boxes.pop(0)
          kept.append(best)
          sorted_boxes = [
              b for b in sorted_boxes
              if b["class_name"] != best["class_name"] or compute_box_iou(best["box"], b["box"]) < iou_thresh
          ]
      return kept
  ```
- **Verification**: Tested on `sample_scratches.jpg` and `sample_patches.jpg`. Redundant clusters reduced from 37 raw boxes to 11–12 clean, distinct bounding boxes that tightly frame the physical defects.
