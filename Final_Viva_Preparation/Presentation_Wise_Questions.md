# Presentation-Wise Viva Questions & Defenses

**Project Title:** Industrial Surface Defect Inspection Platform  
**Target Deck:** `Industrial_Surface_Defect_Inspection_Verified_Final.pptx`  
**Location:** `F:\Sem_5\Deep learning Project\Final_Viva_Preparation\Presentation_Wise_Questions.md`  
**Date:** 22 November 2026

---

## Slide 1: Project Introduction & Problem Formulation

### Q1.1: What exact industrial problem does your project solve?
**Answer:**  
In continuous hot-rolled steel manufacturing, visual inspection is performed manually by operators on lines moving at speeds exceeding 10 m/s. Manual inspection is slow, subjective, and prone to severe operator fatigue. Sub-visual micro-defects—such as crazing networks and rolled-in scale—can easily be missed, leading to catastrophic structural failures in downstream automotive and construction pipelines. Our project automates this inspection using a multi-task deep learning platform.

### Q1.2: Why do you call your quality decisions "prototype recommendations"?
**Answer:**  
NEU-DET consists exclusively of 1,800 defect images across six classes and does not contain certified defect-free control plates. Therefore, our PASS/REVIEW/REJECT quality grades are rule-based engineering heuristics mapped from predicted defect class, posterior confidence, and damage area percentage to demonstrate how AI integrates into a plant's Manufacturing Execution System (MES), rather than certified ASTM standards.

---

## Slide 2: Dataset and Preprocessing Pipeline

### Q2.1: How did you ensure there is no data leakage across your partitions?
**Answer:**  
We enforced three strict protocols:
1. The class-stratified 80/10/10 split (1,440 train, 180 val, 180 test) was executed once using a fixed seed (`seed=42`) and saved as an immutable manifest file before any preprocessing.
2. Normalization parameters ($\mu = 0.5052, \sigma = 0.2081$) were calculated strictly on the 1,440 training images and applied frozen to validation and test sets.
3. Data augmentations (random horizontal and vertical flips) were applied dynamically only to the training DataLoader; test images were never augmented.

### Q2.2: Why are $\mu = 0.505$ and $\sigma = 0.208$ different from standard ImageNet normalization?
**Answer:**  
ImageNet normalization values ($[0.485, 0.456, 0.406]$) are derived from 3-channel RGB natural photographs. Our dataset consists of 1-channel grayscale industrial steel strip images. Computing distribution parameters strictly on our training images ensures the input features are centered around zero and scaled properly according to the actual lighting conditions of hot-rolled steel.

---

## Slide 3: Proposed System Architecture

### Q3.1: Why did you implement a custom YOLO detector instead of using an official library like Ultralytics YOLOv8?
**Answer:**  
Our project objective was to deeply understand and implement computer vision architectures from foundational tensor principles. We designed and trained a single-stage grid detector in pure PyTorch following the original YOLO paradigm (dividing a $200 \times 200$ image into a $7 \times 7$ grid, predicting coordinates, objectness, and class probabilities directly with a custom multi-part loss function). This allows complete transparent inspection of gradients and loss dynamics without opaque library abstractions.

### Q3.2: Why do you state that U-Net is "weakly supervised"?
**Answer:**  
NEU-DET only provides rectangular bounding-box coordinates in Pascal VOC XML format, not pixel-level polygon masks. We generated training masks by filling the bounding box rectangles (pseudo-masks). Because rectangular boxes around diagonal scratches or crack fissures contain substantial background steel pixels, U-Net learned from approximate rectangular boundaries. Openly stating this weak supervision is an essential demonstration of scientific honesty.

---

## Slide 4: Training Experiments and Improvements

### Q4.1: Why did learning rate $\eta = 10^{-2}$ oscillate rather than diverge to NaN?
**Answer:**  
Mathematical divergence occurs when update steps drive weights to infinity, yielding `NaN` loss. In our experiment with $\eta = 0.01$, the step size exceeded the radius of curvature of the loss surface. The optimizer continuously overshot the local minimum and bounced between the steep walls of the loss ravine. The validation loss oscillated between 0.93 and 6.47 with a high standard deviation ($\sigma = 0.6512$), plateauing at an inferior 73.89% test accuracy.

### Q4.2: What was the exact conclusion of your plain vs. residual skip connection study?
**Answer:**  
Under identical training configurations, Plain-18 CNN achieved only 52.22% test accuracy with a 35.07% generalization gap due to gradient attenuation in deep stacked layers. Residual-18 CNN with identity shortcuts achieved 76.67% test accuracy (+24.45% boost) and narrowed the generalization gap to 14.10%. This empirically confirms that identity shortcuts ($\mathbf{y} = \mathcal{F}(\mathbf{x}) + \mathbf{x}$) preserve gradient flow ($\mathbf{I}$ term in backpropagation), mitigating the degradation problem.

### Q4.3: What was the innovation experiment and what were its results?
**Answer:**  
We evaluated whether modernizing the activation function and learning rate schedule could improve a compact baseline CNN (155K parameters) without adding any parameters. By replacing ReLU and constant learning rate with the smooth, non-monotonic Mish activation function ($x \tanh(\ln(1 + e^x))$) and a Cosine Annealing learning rate schedule, test accuracy improved from 93.33% to 96.67% (+3.34% gain).

---

## Slide 5: Model Comparison and Results

### Q5.1: If ResNet-18 achieved 99.44% accuracy, why is Custom Deep CNN important?
**Answer:**  
ResNet-18 requires 11.2 million parameters (42.7 MB) and 2.15 ms latency. In factory environments, models must often run directly on embedded edge devices (smart industrial cameras or edge Jetson units) processing continuous coils at high line speeds. Our Custom Deep CNN achieves 98.33% accuracy (only 2 misclassified plates out of 180) with only 424,000 parameters (1.63 MB)—a **26.4× smaller parameter footprint**—and an inference latency of just 0.55 ms (1,814 FPS). It represents an optimal Pareto trade-off between accuracy and computational cost.

### Q5.2: What does 99.44% test accuracy represent in terms of raw plate count?
**Answer:**  
On our held-out test set of 180 images (30 per class), 99.44% accuracy corresponds to exactly 179 correct predictions out of 180. The single error was an inclusion sample with high surface roughness misclassified as pitted surface due to visual textural overlap.

---

## Slide 6: Industrial Surface Quality Intelligence Platform

### Q6.1: What are the three operational steps of your Gradio application?
**Answer:**  
1. **Input Surface Plate:** Upload user image (JPG/PNG) or select a pre-staged NEU-DET sample.
2. **Multi-Model Inference:** Select classification backbone; toggle YOLO bounding boxes and U-Net defect segmentation overlay.
3. **Actionable Quality Dossier:** Inspect predicted class probabilities, annotated bounding boxes, damage area percentage, prototype Pass/Review/Reject quality grade, and export a Markdown inspection audit report.

### Q6.2: How does the application handle arbitrary unseen images?
**Answer:**  
The preprocessing module dynamically validates uploaded files: if an image is RGBA (4 channels) or RGB (3 channels), it converts it to single-channel 8-bit grayscale, resizes it to $200 \times 200$ using bilinear interpolation, normalizes it using training parameters ($\mu=0.505, \sigma=0.208$), unsqueezes a batch dimension, and executes inference under `torch.inference_mode()`.

---

## Slide 7: Conclusion, Documented Limitations & Future Scope

### Q7.1: What are the four documented limitations of your project?
**Answer:**  
1. **Closed-Set Assumption:** Trained exclusively on 6 NEU-DET classes; unknown anomalies (holes, oil stains) are forced into one of the 6 classes by softmax.
2. **Weak Supervision:** U-Net was trained on bounding-box pseudo-masks, introducing rectangular background noise.
3. **Prototype Quality Rules:** Pass/Review/Reject decisions are heuristic thresholds, not certified ASTM mill standards.
4. **Static Offline Images:** Tested on static $200 \times 200$ image crops rather than continuous high-speed roll video streams.

### Q7.2: What are your immediate future research priorities?
**Answer:**  
1. Collect pixel-level polygon ground-truth annotations to train fully supervised instance segmentation.
2. Expand the dataset to multi-material surfaces including aluminum, stainless steel, and ceramics.
3. Quantize model weights to INT8 and export to ONNX runtime for sub-millisecond embedded edge deployment.
4. Benchmark streaming video feeds for temporal defect tracking on production lines.
