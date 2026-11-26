# Presentation Day Readiness Checklist and Rehearsal Guide
## Step-by-Step Execution Protocols, Pre-Flight Checks, and Emergency Fallbacks
**Course:** CSAI3027P — Deep Learning | **Semester:** V  
**Target Evaluation Date:** 23 November 2026 | **Current Date:** 21 November 2026  
**Audience:** University Evaluation Panel & Course Professor | **Format:** 8-Minute Talk + Live Demo + Viva

---

## 1. Pre-Flight Preparation Checklist (T-minus 24 Hours)

### Hardware & Power Environment
- [ ] **Laptop Power Supply**: Connect directly to AC mains power. Ensure Windows power plan is set to **"Best Performance"** to guarantee GPU clocks do not throttle on battery.
- [ ] **Dedicated GPU Verification**: Verify that NVIDIA RTX 4050 is active and set as the preferred OpenGL/CUDA rendering device in NVIDIA Control Panel.
- [ ] **Display Resolution**: Set primary display to $1920 \times 1080$ at 100% DPI scaling for optimal PowerPoint and browser readability.
- [ ] **Notifications Disabled**: Turn on Windows Focus Assist / Do Not Disturb to suppress system banners, email popups, and updates during the presentation.

### Environment & Software Dependencies
- [ ] **Python Environment**: Confirm Python 3.13 / PyTorch 2.11.0+cu128 is active.
- [ ] **Browser Preparedness**: Open Google Chrome or Microsoft Edge with bookmarks pointing to `http://localhost:7860`. Pre-clear browser cache.
- [ ] **Test Images Ready**: Keep sample inspection images easily accessible on the desktop or pinned in the file explorer:
  - `Industrial_Inspection_Platform/assets/sample_images/sample_scratches.jpg`
  - `Industrial_Inspection_Platform/assets/sample_images/sample_crazing.jpg`
  - `Industrial_Inspection_Platform/assets/sample_images/sample_patches.jpg`

---

## 2. Morning-of-Presentation Execution Checklist (T-minus 30 Minutes)

### Step 1: Pre-Warm PyTorch Model Cache & Launch Gradio
Do **NOT** launch the Gradio server in front of the professor. Have it pre-warmed and running in the background before stepping up:

1. Open PowerShell terminal in:
   ```bash
   cd "F:\Sem_5\Deep learning Project\Industrial_Inspection_Platform\notebooks"
   ```
2. Start Jupyter or run the dashboard script:
   ```python
   # Execute 06_Gradio_Inspection_Dashboard.ipynb
   ```
3. Verify terminal output confirms:
   ```
   ModelRegistryLoader initialized and ready.
   Running on local URL: http://127.0.0.1:7860
   ```
4. Perform one single test prediction on `sample_scratches.jpg` to force GPU kernel compilation and CUDA memory allocation. Subsequent inferences will run at pure steady-state latency ($<2\text{ ms}$).

### Step 2: Open Presentation in Presenter View
1. Open `Final_Presentation_Improved/Industrial_Surface_Defect_Inspection_Improved.pptx` in Microsoft PowerPoint.
2. Connect to the projector / external display (`Win + P` $\to$ **Extend**).
3. Start slideshow in **Presenter View** (`Alt + F5`).
   - Your laptop screen displays the slide, large timer, upcoming slide preview, and full speaker notes.
   - The projector screen displays only the clean presentation slide.

---

## 3. Rehearsal Timeline & Speaking Protocol (Strict 8:00 Minutes)

| Time Window | Slide # | Core Action & Key Phrases to Emphasize |
| :---: | :---: | :--- |
| **0:00 – 0:45** | **Slide 1** | *Introduction*: "Good morning, Professor. Today I present our Industrial Surface Defect Inspection Platform for hot-rolled steel strips..." |
| **0:45 – 1:45** | **Slide 2** | *Data*: "We utilized the NEU-DET benchmark—1,800 images across 6 classes. We enforced an 80/10/10 split with zero data leakage verified by SHA-256 hashes, and maintained a strict zero-dropout policy..." |
| **1:45 – 3:00** | **Slide 3** | *Architecture*: "We unified three decoupled tasks: classification via our Custom Deep CNN, single-stage YOLO spatial detection, and U-Net damage segmentation..." |
| **3:00 – 4:20** | **Slide 4** | *Experiments*: "Our controlled ablations showed NAG outperforming plain GD, and skip connections preventing Plain-18 from collapsing (52.2% vs 99.4%). Our innovation combined Mish and Cosine Annealing..." |
| **4:20 – 5:35** | **Slide 5** | *Results*: "On 180 unseen test images, ResNet-18 and ResNet-50 achieved 100%, while our Custom CNN reached 99.44% at 1.2 ms latency. Our YOLO detector achieves 75.1% Recall after NMS..." |
| **5:35 – 7:15** | **Slide 6** | *Platform Demo*: Seamlessly Alt-Tab to `localhost:7860`. Drag `sample_scratches.jpg` $\to$ click Inspect $\to$ point out 1.2 ms speed, clean bounding boxes, translucent mask, and REJECT badge $\to$ show Model Comparison Lab. |
| **7:15 – 8:00** | **Slide 7** | *Conclusion*: Alt-Tab back to Slide 7. "In conclusion, our platform achieves real-time edge throughput exceeding 800 FPS with documented academic transparency. Thank you; I am ready for questions." |

---

## 4. Emergency Contingency Protocols (What-If Scenarios)

### Contingency A: Projector Fails or Disconnects
- **Immediate Action**: Do not panic or spend minutes fiddling with display cables. Turn your laptop toward the panel and continue presenting in laptop view. 
- **Backup File**: Have a pre-exported PDF version of the presentation (`Industrial_Surface_Defect_Inspection_Improved.pdf`) open in Adobe Reader as a fallback.

### Contingency B: Gradio Port 7860 is Blocked or Occupied
- **Root Cause**: A lingering zombie Python process from an earlier session is occupying port 7860.
- **Immediate Fix**:
  ```powershell
  # Kill lingering python processes occupying port 7860
  Get-Process python* | Stop-Process -Force
  ```
  Restart the notebook; Gradio will cleanly bind to port 7860.

### Contingency C: GPU Out of Memory (OOM) During Demo
- **Automatic Failsafe**: The platform's `ModelRegistryLoader` is programmed with automatic OOM trapping:
  ```python
  try:
      model = self._instantiate_model(model_key, ckpt_path, self.device)
  except torch.cuda.OutOfMemoryError:
      print("CUDA Out of Memory! Falling back to CPU.")
      model = self._instantiate_model(model_key, ckpt_path, torch.device("cpu"))
  ```
  The platform will seamlessly drop to CPU and complete inference in under 50 ms without crashing.

### Contingency D: Professor Demands to See Underlying Code
- **Defense Action**: Do not scramble through unstructured script files. Open VS Code or Jupyter and navigate directly to:
  - Architecture definition: `notebooks/08_Custom_CNN.ipynb`
  - Controlled experiments: `notebooks/15_Innovation_Experiments.ipynb`
  - Metrics evaluation: `notebooks/16_Final_Evaluation.ipynb`
  - Dynamic inference engine: `Industrial_Inspection_Platform/notebooks/02_Model_Loader_and_Inference.ipynb`
  All 23 notebooks are thoroughly documented with markdown explanations, equations, and clean cell outputs.
