# Final Quick Revision Cheat Sheet

**Project Title:** Industrial Surface Defect Inspection Platform  
**Target:** 5-Minute Rapid Pre-Viva Revision  
**Location:** `F:\Sem_5\Deep learning Project\Final_Viva_Preparation\Final_Quick_Revision_Cheat_Sheet.md`  
**Date:** 22 November 2026

---

## 1. Master Project Numbers (Memorize These!)

| Parameter | Exact Value | Where Used / Source |
| :--- | :--- | :--- |
| **Total Images** | **1,800 images** (Grayscale, $200 \times 200$) | NEU Surface Defect Database |
| **Defect Classes** | **6 classes** (300 images each) | Crazing, Inclusion, Patches, Pitted, Scale, Scratches |
| **Stratified Split** | **80% / 10% / 10%** | **1,440 Train**, **180 Val**, **180 Held-Out Test** |
| **Normalization** | **$\mu = 0.5052$, $\sigma = 0.2081$** | Calculated strictly on 1,440 training images |
| **ResNet-18 Accuracy** | **99.44% Test Acc** (179/180 correct) | Macro F1: **0.9944**, 11.2M params, 2.15 ms latency |
| **Custom Deep CNN** | **98.33% Test Acc** (177/180 correct) | Macro F1: **0.9833**, **424K params**, **0.55 ms latency** (1,814 FPS) |
| **Innovation CNN** | **96.67% Test Acc** (+3.34% boost) | 155K params, **Mish activation + Cosine Annealing** |
| **Baseline CNN** | **93.33% Test Acc**, 155K params | 3-stage Conv + ReLU + Flatten + Linear |
| **Custom YOLO Detector** | **71.85% mAP@0.5**, 4.15 ms latency | 7×7 spatial grid, pure PyTorch single-stage detector |
| **U-Net Segmenter** | **66.71% mIoU**, **78.74% Dice** | 2.61 ms latency, weakly supervised on pseudo-masks |
| **Dropout** | **0.0% (Zero Dropout)** | Prohibited by project constraints; used BatchNorm + L2 |
| **Weight Decay** | **$\lambda = 10^{-4}$ (1e-4)** | L2 regularization across all PyTorch optimizers |

---

## 2. The One-Minute Project Elevator Pitch (Verbatim)

> *"Good morning, Professor. My project is the **Industrial Surface Defect Inspection Platform**, an automated computer vision system for manufacturing quality control on hot-rolled steel strips.  
>
> In high-speed steel rolling, manual visual inspection is slow, subjective, and prone to severe operator fatigue, allowing microscopic flaws like crazing and rolled-in scale to escape into automotive and construction pipelines.  
>
> To solve this, we built a multi-task deep learning platform combining three complementary models:  
> 1. A classification backbone—where our fine-tuned **ResNet-18** achieved a benchmark **99.44% accuracy** (179/180 correct) and our lightweight **Custom Deep CNN** achieved **98.33% accuracy** with only **424K parameters** and **0.55 ms latency**.  
> 2. A custom single-stage **YOLO grid detector** reaching **71.85% mAP@0.5** to localize defect clusters.  
> 3. A **U-Net encoder-decoder** achieving **66.71% mIoU** under weak supervision to estimate surface damage percentage.  
>
> Finally, we integrated these models into an interactive **Gradio web platform** that executes multi-modal inference in under 500 milliseconds, displaying annotated bounding boxes, a translucent damage overlay, exportable Markdown audit reports, and prototype Pass/Review/Reject quality recommendations."*

---

## 3. Top 5 Key Empirical Takeaways

1. **Learning Rate Stability:** $\eta = 10^{-2}$ caused severe loss oscillation ($\sigma = 0.6512$, 73.89% test acc) due to step overshooting, but did **not** produce `NaN`. $\eta = 10^{-3}$ was the optimal learning rate (91.67% test acc, $\sigma = 0.2909$).
2. **Skip Connections Mitigate Degradation:** Residual-18 achieved 76.67% test accuracy and a 14.1% generalization gap, outperforming Plain-18 (52.22% acc, 35.1% gap) by +24.45% by preserving gradient flow via identity shortcuts ($\mathbf{y} = \mathcal{F}(\mathbf{x}) + \mathbf{x}$).
3. **Optimizers Evaluated:** Batch GD, Mini-Batch SGD, Momentum SGD, and Nesterov AG. Nesterov AG achieved the fastest robust descent due to look-ahead gradient evaluation. (AdamW was not tested).
4. **Architectural Innovation:** Replacing ReLU with smooth Mish activation ($x \tanh(\ln(1+e^x))$) and applying a Cosine Annealing learning rate schedule boosted compact CNN accuracy from 93.33% to 96.67% (+3.34%) with zero added parameters.
5. **Custom CNN Efficiency:** 4 stages + BatchNorm + LeakyReLU + Global Average Pooling (GAP) achieved 98.33% accuracy while being **26.4× smaller** and **4× faster** than ResNet-18, making it an optimal candidate for resource-constrained edge devices.

---

## 4. The 3 Golden Viva Rules

1. **Rule 1: Always quantify your statements.** Don't say "It was very fast." Say "It achieved 0.55 millisecond inference latency, equivalent to over 1,800 frames per second on GPU."
2. **Rule 2: Never claim perfection.** Acknowledge the four documented boundaries: 6 closed-set classes, weak supervision on pseudo-masks, prototype heuristic triage rules, and static offline crops.
3. **Rule 3: Frame trade-offs, not absolutes.** If asked why you need Custom CNN when ResNet-18 is 99.44%, explain the Pareto trade-off between academic accuracy and embedded edge compute budgets.
