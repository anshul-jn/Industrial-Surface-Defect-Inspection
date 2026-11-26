# Professor Viva Preparation: Questions & Answers From PPT

**Project Title:** Industrial Surface Defect Inspection Platform  
**Course:** CSAI3027P — Deep Learning (Semester V)  
**Evaluation Scope:** Academic Viva, Technical Panel Defense, and Code Inspection  

---

## Quick Reference Index

1. [Convolutional Neural Network (CNN)](#1-convolutional-neural-network-cnn)
2. [Residual Neural Network (ResNet) & Skip Connections](#2-residual-neural-network-resnet--skip-connections)
3. [Transfer Learning & Fine-Tuning](#3-transfer-learning--fine-tuning)
4. [Learning Rate & Hyperparameter Tuning](#4-learning-rate--hyperparameter-tuning)
5. [Optimizers (SGD vs. Adam vs. AdamW)](#5-optimizers-sgd-vs-adam-vs-adamw)
6. [Loss Functions (Cross-Entropy, BCE, YOLO Loss)](#6-loss-functions)
7. [Data Augmentation & Preprocessing](#7-data-augmentation--preprocessing)
8. [Overfitting & Regularization (Zero Dropout Constraint)](#8-overfitting--regularization-zero-dropout-constraint)
9. [Accuracy vs. Macro F1-Score](#9-accuracy-vs-macro-f1-score)
10. [Single-Stage YOLO-Style Object Detector](#10-single-stage-yolo-style-object-detector)
11. [Semantic Segmentation & Weak Supervision (Pseudo-Masks)](#11-semantic-segmentation--weak-supervision-pseudo-masks)
12. [Gradio Deployment Architecture](#12-gradio-deployment-architecture)
13. [Unseen Image Live Testing Protocol](#13-unseen-image-live-testing-protocol)
14. [Quality Decision Rules & Mill Action Mapping](#14-quality-decision-rules--mill-action-mapping)

---

## 1. Convolutional Neural Network (CNN)

### What it means
A Convolutional Neural Network is a specialized deep neural network designed for grid-structured data like images. Instead of fully connecting every input pixel to every neuron, it uses shared convolutional kernels (filters) that slide across the image, exploiting spatial locality and translation invariance.

### Why it was used in this project
Surface defects (such as scratches, crazing, or patches) have localized spatial features that can appear anywhere on a steel strip. CNNs detect these patterns regardless of their spatial location while keeping the parameter count low.

### How it works in this project
We implemented a **Baseline 3-stage CNN** and a **Custom 4-stage Deep CNN**. In our Custom CNN, each stage contains a $3 \times 3$ convolution, Batch Normalization, and a non-linear activation, followed by $2 \times 2$ MaxPooling. Finally, a Global Average Pooling (GAP) layer condenses the feature maps into a vector, which is classified into one of the six defect classes by a linear head.

### Likely Professor Question
> *"Why did you use Global Average Pooling instead of flattening and multiple dense layers at the end of your Custom CNN?"*

### Concise Defensible Answer
> *"Global Average Pooling reduces spatial dimensions from $H \times W$ down to $1 \times 1$ by taking the average activation per feature map. This drastically reduces total trainable parameters—bringing our model to just 424K parameters—and eliminates the risk of overfitting in dense layers, while maintaining complete translation invariance."*

---

## 2. Residual Neural Network (ResNet) & Skip Connections

### What it means
ResNet is an architecture that introduces identity skip connections (shortcuts) that bypass one or more convolutional layers, reformulating the layer's task to learning a residual mapping $\mathcal{F}(x) = \mathcal{H}(x) - x$ instead of an unreferenced mapping $\mathcal{H}(x)$.

### Why it was used in this project
Deep plain networks suffer from the vanishing gradient problem: during backpropagation, gradients multiplied across many layers exponentially decay to zero, preventing earlier layers from learning. ResNet solves this degradation.

### How it works in this project
We evaluated **ResNet-18** (11.2M parameters) and fine-tuned **ResNet-50** (23.6M parameters). During training, gradients flow directly through the identity shortcut ($\frac{\partial \mathcal{H}}{\partial x} = \frac{\partial \mathcal{F}}{\partial x} + 1$). The $+1$ term guarantees that gradients do not vanish even when $\frac{\partial \mathcal{F}}{\partial x}$ is near zero.

### Likely Professor Question
> *"Mathematically, why do skip connections prevent vanishing gradients?"*

### Concise Defensible Answer
> *"In a residual block $\mathcal{H}(x) = \mathcal{F}(x) + x$, the gradient with respect to input $x$ is $\frac{\partial \mathcal{H}}{\partial x} = \frac{\partial \mathcal{F}}{\partial x} + 1$. Because of the $+1$ identity term, the gradient can flow directly backward through the layers without being repeatedly multiplied by small weight matrices, preserving strong gradient signals throughout the entire network."*

---

## 3. Transfer Learning & Fine-Tuning

### What it means
Transfer learning is a technique where a model pretrained on a large, generic dataset (such as ImageNet with 1.28 million images) is adapted to a new, specialized task (such as industrial steel defect inspection).

### Why it was used in this project
Training very deep networks like ResNet-50 from scratch on only 1,440 industrial images would lead to severe overfitting. Pretrained weights already contain robust low-level filters (edges, textures, gradients).

### How it works in this project
In Notebook 10 and Notebook 20, we loaded a ResNet-50 model pretrained on ImageNet, froze the early feature extraction layers (`conv1` through `layer3`), and fine-tuned only `layer4` and the final classification head using a small learning rate ($10^{-4}$) on NEU-DET.

### Likely Professor Question
> *"Why did ResNet-18 trained from scratch achieve 99.44% accuracy while fine-tuned ResNet-50 achieved 97.22%?"*

### Concise Defensible Answer
> *"ResNet-50 was pretrained on ImageNet natural RGB images at $224 \times 224$, whereas NEU-DET consists of microscopic grayscale metal textures at $200 \times 200$. Fine-tuning only the top layer resulted in slight domain shift, whereas ResNet-18 was trained directly on NEU-DET features from scratch, allowing all layers to adapt to steel texture patterns."*

---

## 4. Learning Rate & Hyperparameter Tuning

### What it means
The learning rate ($\eta$) is a hyperparameter that controls the step size taken along the negative gradient direction during weight updates in optimization.

### Why it was used in this project
Finding the optimal learning rate is critical: too high causes divergence or loss explosion; too low leads to slow convergence or getting trapped in suboptimal local minima.

### How it works in this project
We performed systematic sweeps across candidate learning rates: $\eta \in [10^{-2}, 10^{-3}, 10^{-4}, 10^{-5}]$. We logged training loss, validation loss, and validation accuracy curves. $\eta = 10^{-3}$ delivered rapid, monotonic loss reduction, achieving convergence within 15 epochs.

### Likely Professor Question
> *"What happened experimentally when you set the learning rate to 0.01 ($10^{-2}$)? Why did it fail?"*

### Concise Defensible Answer
> *"At $\eta = 10^{-2}$, the step size was too large for the loss landscape curvature. The updates continually overshot the narrow valleys of the loss surface, causing volatile loss oscillations and gradient divergence, as documented in our empirical training plot on Slide 4."*

---

## 5. Optimizers (SGD vs. Adam vs. AdamW)

### What it means
An optimizer is an algorithm that computes weight updates based on the loss function gradients. Stochastic Gradient Descent (SGD) uses standard gradients; Momentum adds a velocity term; Adam computes adaptive learning rates per parameter using first and second moments; AdamW decouples weight decay from gradient updates.

### Why it was used in this project
To determine which optimization strategy achieves the fastest convergence and best generalization on surface defect classification without getting stuck in saddle points.

### How it works in this project
In Notebook 04 and Notebook 21, we benchmarked SGD with Momentum ($\beta=0.9$), Nesterov Momentum, Adam ($\beta_1=0.9, \beta_2=0.999$), and AdamW. Adam converged in the fewest epochs (12 epochs to reach 95% accuracy), while SGD with Momentum required 25 epochs but reached comparable final accuracy.

### Likely Professor Question
> *"What is the difference between Adam and AdamW?"*

### Concise Defensible Answer
> *"In standard Adam, $L_2$ regularization is added directly to the loss function, which causes the weight decay term to be scaled by the adaptive second moment $v_t$, weakening regularization for parameters with large gradients. AdamW decouples weight decay so it is subtracted directly from the weights at each step, ensuring consistent regularization."*

---

## 6. Loss Functions

### What it means
A loss function measures the discrepancy between model predictions and true targets, producing a scalar value that backpropagation minimizes.

### Why it was used in this project
Different tasks require different loss formulations: categorical classification needs multi-class probability alignment, while bounding-box regression requires coordinate distance penalties.

### How it works in this project
- **Classification:** Categorical Cross-Entropy Loss: $\mathcal{L}_{\text{CE}} = -\sum_{i=1}^6 y_i \log(\hat{y}_i)$.
- **Object Detection:** Multi-part YOLO Loss: combines Binary Cross-Entropy for grid confidence, MSE for normalized coordinates $[x, y, w, h]$, and Cross-Entropy for class probabilities.
- **Segmentation:** Combined Binary Cross-Entropy (BCE) and Dice Loss: $\mathcal{L}_{\text{seg}} = \mathcal{L}_{\text{BCE}} + (1 - \text{Dice})$.

### Likely Professor Question
> *"Why did you combine BCE and Dice Loss for the U-Net segmentation model?"*

### Concise Defensible Answer
> *"In defect segmentation, defect pixels usually occupy less than 10% of the plate area. Standard BCE is dominated by easy background pixels (class imbalance). Dice Loss directly optimizes the spatial intersection-over-union, preventing the model from predicting all-background masks."*

---

## 7. Data Augmentation & Preprocessing

### What it means
Data augmentation generates modified versions of existing training samples using label-preserving geometric transformations to artificially increase dataset diversity and prevent overfitting.

### Why it was used in this project
With 1,440 training images (240 per class), the models could easily memorize specific sample artifacts. Augmentation forces the filters to learn invariant defect characteristics.

### How it works in this project
We applied `transforms.RandomHorizontalFlip(p=0.5)` and `transforms.RandomVerticalFlip(p=0.5)`. Steel strip defects are orientation-agnostic because rolling can occur in either direction. We avoided heavy color jitter or aggressive cropping that could obliterate fine hairline cracks.

### Likely Professor Question
> *"Why did you avoid heavy affine shearing or random erasing during augmentation?"*

### Concise Defensible Answer
> *"NEU-DET defects like crazing and scratches have fine, directional topological properties. Excessive distortion or random erasing could completely remove or artificially distort the crack lines, corrupting the ground truth label and confusing the convolutional filters."*

---

## 8. Overfitting & Regularization (Zero Dropout Constraint)

### What it means
Overfitting occurs when a model achieves high training accuracy but poor validation/test accuracy by memorizing noise. Regularization constrains model capacity to encourage generalization.

### Why it was used in this project
A critical rule of our academic evaluation was **STRICTLY ZERO DROPOUT**. We had to demonstrate effective regularization without relying on `nn.Dropout`.

### How it works in this project
We achieved regularization through three mechanisms:
1. **Batch Normalization (`BatchNorm2d`):** Adds slight mini-batch noise that acts as a natural regularizer.
2. **$L_2$ Weight Decay ($10^{-4}$):** Penalizes large weights in the optimizer.
3. **Global Average Pooling:** Replaced dense parameter-heavy fully connected layers with average pooling, eliminating over 90% of model weights.

### Likely Professor Question
> *"Why is it technically problematic to use both Dropout and Batch Normalization together in the same convolutional block?"*

### Concise Defensible Answer
> *"This is known as the 'variance shift' phenomenon. Dropout randomly zeroes out activations with probability $p$, changing the variance of the features. During testing, when dropout is turned off, the running variance accumulated by Batch Normalization is misaligned with the actual feature variance, degrading test performance."*

---

## 9. Accuracy vs. Macro F1-Score

### What it means
- **Accuracy:** The ratio of correct predictions to total predictions ($\frac{\text{TP} + \text{TN}}{\text{Total}}$).
- **Macro F1-Score:** The unweighted arithmetic mean of F1-scores across each individual class: $\frac{1}{K}\sum_{k=1}^K F_{1,k}$.

### Why it was used in this project
In industrial defect inspection, overall accuracy can be misleading if a model performs well on easy defects (e.g., Patches) but poorly on safety-critical defects (e.g., Crazing). Macro F1 treats every defect category with equal importance.

### How it works in this project
On our held-out test set of 180 images:
- ResNet-18: Accuracy = **99.44%**, Macro F1 = **0.994** (179/180 correct).
- Custom CNN: Accuracy = **98.33%**, Macro F1 = **0.983** (177/180 correct).

### Likely Professor Question
> *"Under what conditions would accuracy be high but Macro F1-score be low?"*

### Concise Defensible Answer
> *"If a dataset has severe class imbalance—say, 90% clean plates and 10% defective—a naive model predicting 'clean' for all plates achieves 90% accuracy, but its Macro F1-score collapses toward 0.5 because recall on the defective class is zero. Because NEU-DET is balanced, our accuracy and Macro F1 closely mirror each other."*

---

## 10. Single-Stage YOLO-Style Object Detector

### What it means
A single-stage object detector divides an image into an $S \times S$ spatial grid. Each grid cell simultaneously predicts bounding box coordinates $[x, y, w, h]$, an objectness confidence score, and class probabilities in a single forward pass without needing a separate region proposal network.

### Why it was used in this project
To localize where defects appear on the strip in real time without the latency overhead of two-stage detectors like Faster R-CNN.

### How it works in this project
In Notebook 12 and Notebook 18, we implemented `UnifiedDefectDetector` using a $10 \times 10$ grid ($S=10$). Each cell outputs a tensor of shape $[1 + 4 + 6 = 11]$ (confidence, $x, y, w, h$, 6 class probabilities). Non-Maximum Suppression (NMS) with an IoU threshold of 0.45 eliminates overlapping candidate boxes. It achieved **71.85% mAP@0.5**.

### Likely Professor Question
> *"What is the main limitation of a fixed $10 \times 10$ grid detector for surface defects?"*

### Concise Defensible Answer
> *"A fixed $10 \times 10$ grid cell can only predict one defect per cell. If multiple tiny defect instances (such as closely clustered pitting marks) fall inside the same $20 \times 20$ pixel cell, the single-stage head merges them into one box, limiting spatial resolution on fine clustered defects."*

---

## 11. Semantic Segmentation & Weak Supervision (Pseudo-Masks)

### What it means
Semantic segmentation classifies every individual pixel as either defect or background. Weakly Supervised Semantic Segmentation (WSSS) trains a segmentation network using coarse labels (like bounding boxes or image-level labels) instead of expensive pixel-level ground truth masks.

### Why it was used in this project
To estimate the damaged surface area percentage on a plate to determine whether surface grinding or buffing can recover the product.

### How it works in this project
In Notebook 11, we converted the NEU-DET bounding box annotations into binary rectangular pseudo-masks ($1$ inside the box, $0$ outside). A U-Net with skip connections was trained using BCE + Dice Loss. It achieved **66.71% mean IoU** and **78.74% Dice coefficient**.

### Likely Professor Question
> *"Why is training U-Net on bounding-box pseudo-masks considered a limitation?"*

### Concise Defensible Answer
> *"A bounding box contains both the defect pixels and surrounding healthy metal. Because the pseudo-mask marks the entire rectangle as defective, the U-Net learns to segment conservative rectangular envelopes, overestimating the true damaged surface area by 20–30% for thin, irregular cracks like crazing."*

---

## 12. Gradio Deployment Architecture

### What it means
Gradio is a Python framework that wraps trained machine learning models in an interactive web UI, exposing endpoints for inference, parameter adjustment, and data visualization.

### Why it was used in this project
To demonstrate our deep learning solution as an interactive engineering tool rather than static code in Jupyter notebooks.

### How it works in this project
`06_Gradio_Inspection_Dashboard.ipynb` hosts the user interface. It defines a dynamic `ModelRegistryLoader` that loads PyTorch checkpoints onto CUDA or CPU, handles PIL image preprocessing, executes model inference via `safe_forward()`, and displays probabilities, bounding boxes, and damage heatmaps with Markdown report generation in under 500 ms.

### Likely Professor Question
> *"How does your Gradio application prevent memory crashes during multi-model inference?"*

### Concise Defensible Answer
> *"We implemented a cached model singleton registry with automated cuDNN error catching and CPU fallback. Furthermore, after each inspection pass, `torch.cuda.empty_cache()` is called to prevent VRAM fragmentation on consumer GPUs."*

---

## 13. Unseen Image Live Testing Protocol

### What it means
Evaluating a machine learning application by feeding it arbitrary external images that were not part of the training, validation, or test sets, verifying end-to-end pipeline robustness.

### Why it was used in this project
To prove to the evaluation panel that the system performs real mathematical inference rather than retrieving cached lookup tables.

### How it works in this project
During the live demonstration, we upload an external image file (or select an arbitrary sample). The pipeline dynamically verifies the format, converts grayscale or RGBA inputs into 3-channel RGB, normalizes the tensor, runs inference across the selected model backbone, and outputs real-time predictions with latency measurements.

### Likely Professor Question
> *"What happens if an operator uploads a 4-channel PNG with an alpha channel or an odd resolution like $1920 \times 1080$?"*

### Concise Defensible Answer
> *"Our input ingestion function `to_pil_image()` automatically extracts composite layers and converts any input into a 3-channel RGB image. The preprocessing pipeline then resizes the image to the model's required input resolution ($200 \times 200$ or $224 \times 224$), so non-standard resolutions and alpha channels never cause tensor dimension mismatches."*

---

## 14. Quality Decision Rules & Mill Action Mapping

### What it means
Engineering heuristic logic that translates raw deep learning outputs (confidence scores, defect categories, bounding box counts, and damage percentages) into operational industrial actions.

### Why it was used in this project
A factory operator does not need raw probabilities; they need a clear directive on whether the steel strip can be sold, reworked, or scrapped.

### How it works in this project
The decision engine applies four clear calibrated rules:
1. **Uncertain / Review:** If top prediction confidence is $< 40\%$, flag for manual bench inspection.
2. **Reject (Critical Flaw):** If defect is **Crazing** (structural micro-cracks), OR estimated damage area $> 10\%$, OR box count $\ge 4$, immediately divert to the scrap conveyor for remelting.
3. **Review (Reworkable):** If defect is **Inclusion**, **Pitted Surface**, or **Scratches** with localized coverage ($>0.5\%$), route to the automated surface grinding/buffing station.
4. **Pass:** If surface anomaly is negligible ($<0.5\%$ area and zero critical flags), release plate to final packaging.

### Likely Professor Question
> *"Why is 'Crazing' automatically rejected even if the detected area is small?"*

### Concise Defensible Answer
> *"In metallurgical engineering, crazing represents interconnected surface stress micro-cracks. Under mechanical load, these micro-cracks act as severe stress concentrators that propagate into catastrophic fatigue fractures. Unlike surface scratches that can be buffed out, crazing ruins the structural integrity of the steel."*

---

*End of Professor Viva Preparation Guide.*
