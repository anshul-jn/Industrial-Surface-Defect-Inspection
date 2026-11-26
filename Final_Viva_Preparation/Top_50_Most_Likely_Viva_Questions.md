# Top 50 Most Likely Viva Questions & Defenses

**Project Title:** Industrial Surface Defect Inspection Platform  
**Course:** CSAI3027P — Deep Learning  
**Location:** `F:\Sem_5\Deep learning Project\Final_Viva_Preparation\Top_50_Most_Likely_Viva_Questions.md`  
**Date:** 22 November 2026

---

## Category 1: Deep Learning Foundations (Q1 – Q10)

### 1. What is the fundamental difference between an Artificial Neuron and a biological neuron?
An artificial neuron is an abstract mathematical simplification: it computes a linear combination of inputs with weights ($z = \mathbf{w}^T \mathbf{x} + b$) and passes it through an activation function. Biological neurons communicate via continuous electrochemical action potentials and complex temporal spike-timing dynamics.

### 2. Why is non-linearity required in deep neural networks?
Without non-linear activation functions, stacking multiple dense or convolutional layers collapses mathematically into a single linear transformation ($W_2(W_1\mathbf{x}) = (W_2 W_1)\mathbf{x} = W'\mathbf{x}$). Non-linearities enable networks to act as universal function approximators for non-linear decision boundaries.

### 3. What is the vanishing gradient problem?
During backpropagation, gradients are computed via the chain rule as products of layer Jacobians. When activations (like Sigmoid or Tanh) have derivatives $< 1$, or weight matrices have small singular values, gradients shrink exponentially toward early layers, preventing them from learning.

### 4. How does ReLU address the vanishing gradient problem?
For all positive inputs ($z > 0$), the derivative of ReLU is exactly 1 ($\frac{d}{dz}\text{ReLU}(z) = 1$). Gradients pass backward through active neurons without numerical shrinkage.

### 5. What is the "Dying ReLU" problem, and how did your project address it?
If a neuron receives large negative updates, its output becomes zero and its gradient becomes zero for all training inputs, effectively killing the neuron permanently. In our Custom CNN, we utilized **LeakyReLU(0.1)**, which provides a small non-zero slope ($\alpha = 0.1$) for negative values. In our Innovation CNN, we used **Mish**, which is smooth and non-zero across the negative domain.

### 6. What is the difference between batch gradient descent and stochastic gradient descent?
Batch GD computes the true gradient over the entire dataset before each update (slow, deterministic, high memory). SGD updates parameters after each individual sample (high variance, noisy descent). Mini-Batch SGD (batch size 32) strikes the optimal balance between gradient accuracy and GPU parallelization.

### 7. How does Momentum accelerate gradient descent?
Momentum introduces a velocity vector $v_t = \gamma v_{t-1} + \eta \nabla \mathcal{L}$. It accumulates velocity in directions of persistent gradient and dampens oscillations in orthogonal directions, accelerating traversal across shallow ravines.

### 8. What is the difference between standard Momentum and Nesterov Accelerated Gradient?
Standard Momentum evaluates the gradient at the current position $\theta_t$. Nesterov AG computes the gradient at the predicted "look-ahead" position $(\theta_t - \gamma v_{t-1})$, serving as an adaptive brake that reduces overshooting before reaching the local minimum.

### 9. What is weight decay mathematically?
Weight decay adds an L2 regularization penalty $\frac{\lambda}{2} \sum \|W\|^2$ to the loss function. When differentiating, the update becomes $W \leftarrow W(1 - \eta \lambda) - \eta \nabla \mathcal{L}$, which exponentially shrinks weight magnitudes toward zero and discourages complex, overfitted feature co-adaptation.

### 10. Why is Batch Normalization placed before or after activation?
In modern architectures (including our Custom CNN), BatchNorm is placed immediately after convolution and before the non-linearity. This standardizes pre-activations to zero mean and unit variance, preventing inputs from landing in extreme saturation zones.

---

## Category 2: CNNs & Architectural Mechanics (Q11 – Q20)

### 11. What is the receptive field of a convolutional neuron?
The receptive field is the spatial area in the input image that directly influences the activation of a particular neuron in a deeper feature map. Stacking $3 \times 3$ convolutions linearly expands the receptive field (two stacked $3\times 3$ layers cover a $5\times 5$ region; three cover $7\times 7$) while using fewer parameters than a single large filter.

### 12. Why are two $3 \times 3$ convolutions preferred over one $5 \times 5$ convolution?
1. **Fewer Parameters:** A $5\times 5$ filter has 25 weights per channel. Two stacked $3\times 3$ filters have $9 + 9 = 18$ weights—a 28% parameter reduction.
2. **More Non-Linearity:** Two convolutions introduce two non-linear activation functions instead of one, increasing feature expressiveness.

### 13. What is the formula for CNN output spatial dimensions?
For input spatial size $W$, kernel size $K$, padding $P$, and stride $S$:
$$W_{\text{out}} = \left\lfloor \frac{W - K + 2P}{S} \right\rfloor + 1$$
Example in our Stage 1: $W=200, K=3, P=1, S=1 \implies W_{\text{out}} = \lfloor \frac{200 - 3 + 2}{1} \rfloor + 1 = 200$. Subsequent MaxPool ($K=2, S=2$) reduces this to 100.

### 14. What is the purpose of padding in convolutional networks?
Padding prevents the progressive spatial shrinkage of feature maps and ensures that peripheral border pixels contribute equally to convolutional features rather than being discarded.

### 15. What is the difference between Max Pooling and Average Pooling?
Max Pooling extracts the most prominent feature (e.g., sharpest scratch edge or highest pixel intensity) within the window, providing translational invariance. Average Pooling smooths the feature map, preserving spatial context.

### 16. What is Global Average Pooling (GAP)?
GAP replaces the traditional flatten layer by computing the spatial mean of each feature map. A feature map of shape $[C, H, W]$ is collapsed to $[C, 1, 1]$. In our Custom CNN, it reduced $12 \times 12 \times 256$ to 256 scalars, slashing parameters by 85%.

### 17. How does a Residual Block function?
A residual block reformulates layer mapping from $\mathcal{H}(\mathbf{x})$ to $\mathcal{F}(\mathbf{x}) + \mathbf{x}$. The network only needs to learn the residual difference $\mathcal{F}(\mathbf{x}) = \mathcal{H}(\mathbf{x}) - \mathbf{x}$. If an identity mapping is optimal, weights are easily driven to zero.

### 18. What is the difference between a BasicBlock and a Bottleneck Block in ResNet?
- **BasicBlock (ResNet-18/34):** Two stacked $3\times 3$ convolutions.
- **Bottleneck Block (ResNet-50/101/152):** Three stacked convolutions ($1\times 1 \to 3\times 3 \to 1\times 1$). The first $1\times 1$ reduces channel depth, $3\times 3$ performs spatial filtering, and the second $1\times 1$ restores channel depth, allowing much deeper networks with manageable FLOPs.

### 19. Why did your project prohibit dropout?
Course instructions explicitly mandated zero dropout ($p = 0.0$). We achieved robust regularization through Batch Normalization, L2 weight decay ($10^{-4}$), Global Average Pooling, and data augmentation.

### 20. What is the computational cost difference between Custom CNN and ResNet-18?
- Custom CNN: 422,822 parameters (~1.63 MB), 0.55 ms GPU latency (1,814 FPS).
- ResNet-18: 11,179,590 parameters (~42.7 MB), 2.15 ms GPU latency (465 FPS).
- Custom CNN is **26.4× smaller** and **4× faster**.

---

## Category 3: Training Experiments & Hyperparameters (Q21 – Q30)

### 21. What learning rates were tested in Notebook 20?
We swept $\eta \in [0.01, 0.001, 0.0001, 0.00001]$ ($10^{-2}$ to $10^{-5}$) under identical 6-epoch Baseline CNN setups.

### 22. What happened at $\eta = 0.01$?
The model did not diverge to NaN, but suffered from severe training instability. Validation loss oscillated wildly between 0.93 and 6.47 with a high standard deviation ($\sigma = 0.6512$), reaching an inferior 73.89% test accuracy.

### 23. Why was $\eta = 0.001$ determined to be the optimal learning rate?
It achieved smooth, monotonic loss descent with low volatility ($\sigma = 0.2909$), reaching 91.67% test accuracy within 6 epochs.

### 24. What happened at $\eta = 10^{-5}$?
The update step was too small. The model underfitted, achieving only 86.67% test accuracy within the budget.

### 25. What was the exact finding of your Plain-18 vs. Residual-18 experiment?
Plain-18 reached 52.22% test accuracy with a 35.07% generalization gap. Residual-18 reached 76.67% test accuracy with a 14.10% generalization gap. Skip connections improved accuracy by +24.45% and mitigated deep network degradation.

### 26. What was the Innovation CNN experiment in Notebook 15?
We tested whether replacing ReLU and constant LR with the **Mish activation function** and a **Cosine Annealing LR schedule** could improve our compact baseline CNN (155K parameters). Test accuracy improved from 93.33% to 96.67% (+3.34%) with zero added parameters.

### 27. What is the mathematical formula for the Mish activation function?
$$f(x) = x \cdot \tanh(\text{softplus}(x)) = x \cdot \tanh(\ln(1 + e^x))$$
It is smooth, non-monotonic, self-regularized, and continuously differentiable ($C^\infty$).

### 28. What is Cosine Annealing?
A learning rate schedule that decays $\eta$ following a half-cosine curve:
$$\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\left(\frac{t}{T_{\max}}\pi\right)\right)$$
It enables broad exploration in early epochs and fine-grained convergence in late epochs.

### 29. What loss function was used for multi-class classification?
Categorical Cross-Entropy:
$$\mathcal{L}_{\text{CE}} = -\sum_{c=1}^C y_c \ln(\hat{y}_c)$$
Combined with PyTorch's `nn.CrossEntropyLoss()`, which fuses `LogSoftmax` and `NLLLoss` for numerical stability.

### 30. What optimizers were benchmarked in Notebook 05?
Batch Gradient Descent, Mini-Batch SGD, Momentum SGD, and Nesterov Accelerated Gradient. Nesterov AG achieved the fastest robust descent.

---

## Category 4: Object Detection & Segmentation (Q31 – Q38)

### 31. What is the fundamental difference between classification and object detection?
Classification predicts *what* defect is present in the entire image (single label). Object detection predicts *what* defects are present, *where* they are located (spatial bounding boxes $[x, y, w, h]$), and *how many* instances exist.

### 32. How is your custom YOLO detector formulated?
The $200 \times 200$ image is partitioned into a $7 \times 7$ grid. If a defect center falls within a cell, that cell predicts $B=2$ bounding boxes (5 values each: $x, y, w, h$, confidence) plus $C=6$ class probabilities. Total output tensor shape: $[N, 7, 7, 16]$.

### 33. How does Non-Maximum Suppression (NMS) work?
NMS eliminates redundant overlapping boxes. It sorts candidate boxes by confidence, selects the highest-scoring box, suppresses all other boxes with IoU $> 0.5$ relative to it, and repeats until only non-overlapping detections remain.

### 34. What result did your custom YOLO detector achieve?
It achieved **71.85% mAP@0.5** with an inference latency of **4.15 ms** (240 FPS).

### 35. What is the difference between semantic segmentation and instance segmentation?
- **Semantic Segmentation:** Classifies every pixel into a class category without distinguishing individual instances.
- **Instance Segmentation:** Delineates individual defect instances separately at the pixel level.

### 36. How does U-Net's encoder-decoder work?
The encoder progressively halves spatial resolution while doubling channel depth to capture abstract context. The decoder progressively up-samples spatial resolution via transpose convolutions and concatenates encoder skip features to restore fine spatial boundary details.

### 37. What is "weak supervision" in your U-Net model?
NEU-DET only provides bounding-box XMLs, not polygon ground truth. We trained U-Net using rectangular bounding-box pseudo-masks. The network learns to predict rectangular regions, explaining why the mIoU is 66.71%.

### 38. What loss function was used to train U-Net?
A combined Binary Cross-Entropy and Soft Dice Loss:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{BCE}} + \left(1 - \frac{2 \sum \hat{y} y + \epsilon}{\sum \hat{y} + \sum y + \epsilon}\right)$$

---

## Category 5: Dataset & Evaluation Metrics (Q39 – Q45)

### 39. What are the six defect classes in NEU-DET?
1. **Crazing (Cr):** High-density micro-crack fissures.
2. **Inclusion (In):** Non-metallic slag particles.
3. **Patches (Pa):** Surface scale pressed into plate.
4. **Pitted Surface (Ps):** Rough cratered surface regions.
5. **Rolled-in Scale (Rs):** Mill scale pressed into strip during rolling.
6. **Scratches (Sc):** Longitudinal mechanical abrasions.

### 40. What are the exact dataset partition counts?
Total images: 1,800 (exactly 300 per class, 200×200 grayscale). Class-stratified 80/10/10 split:
- **Training Set (80%):** 1,440 images (240 per class).
- **Validation Set (10%):** 180 images (30 per class).
- **Held-Out Test Set (10%):** 180 images (30 per class).

### 41. What is the difference between Micro F1 and Macro F1?
Micro F1 aggregates global true positives, false positives, and false negatives (equivalent to overall accuracy in multi-class setups). Macro F1 calculates F1 independently for each class and takes the unweighted average, giving equal importance to every class regardless of sample size.

### 42. What does 99.44% test accuracy mean on 180 images?
It means exactly 179 out of 180 test images were classified correctly. Only 1 inclusion sample was misclassified as pitted surface due to surface roughness overlap.

### 43. Why is accuracy alone insufficient for object detection?
Accuracy only measures binary correct/incorrect predictions. Object detection requires evaluating both classification correctness and spatial localization overlap (IoU) across variable confidence thresholds. Mean Average Precision (mAP@0.5) evaluates precision across all recall levels.

### 44. What are the channel normalization parameters used in this project?
Mean $\mu = 0.5052$, standard deviation $\sigma = 0.2081$, computed exclusively on the 1,440 training images.

### 45. What data augmentations were applied?
Random horizontal flips ($p=0.5$) and random vertical flips ($p=0.5$) applied dynamically during training to model rotational invariance.

---

## Category 6: Platform, Deployment & Limitations (Q46 – Q50)

### 46. What is the role of Gradio in your project?
Gradio provides an interactive web interface that connects our PyTorch inference models into a working prototype, enabling operators to upload unseen images, select model backbones, inspect multi-modal triage outputs, and export inspection reports.

### 47. What does `model.eval()` and `torch.inference_mode()` do during live demo?
`model.eval()` disables training-specific behaviors like BatchNorm running statistics updating. `torch.inference_mode()` turns off autograd tracking, reducing GPU memory allocations and accelerating inference dispatch.

### 48. How are prototype PASS / REVIEW / REJECT grades decided?
- **REJECT:** Crazing or Scale $> 80\%$ confidence, OR damaged area $> 20\%$. (Scrap).
- **REVIEW:** Surface blemish with damage area between $5\%$ and $20\%$. (Surface buffing).
- **PASS:** Defect confidence $< 50\%$ and damage area $< 5\%$. (Package and ship).

### 49. What happens if an image with an unknown defect (e.g., a hole or oil stain) is uploaded?
Under closed-set softmax classification, the model will erroneously force the unknown flaw into whichever of the 6 classes has the highest logit. Solving this requires an Out-of-Distribution (OOD) energy-based detection head in future work.

### 50. Is your platform certified for real-world industrial steel mill deployment?
No. The platform is an academic proof-of-concept prototype. Real-world certification requires testing on high-speed continuous streaming video feeds, validating on certified defect-free steel coils, expanding to multi-material surfaces, and integrating into plant PLCs.
