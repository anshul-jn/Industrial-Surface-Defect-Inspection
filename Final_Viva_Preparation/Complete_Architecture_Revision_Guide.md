# Complete Architecture Revision Guide

**Project Title:** Industrial Surface Defect Inspection Platform  
**Course:** CSAI3027P — Deep Learning  
**Dataset:** NEU Surface Defect Database (NEU-DET)  
**Location:** `F:\Sem_5\Deep learning Project\Final_Viva_Preparation\Complete_Architecture_Revision_Guide.md`  
**Date:** 22 November 2026

---

## 1. Overview of Project Architecture Spectrum

The project covers a complete progression from foundational artificial neurons to modern multi-task computer vision and generative systems:

```
[Foundations]
McCulloch-Pitts -> Sigmoid Neuron -> MLP -> Hebbian / Competitive Learning
       │
       ▼
[Convolutional Classification]
Baseline CNN (3-stage) -> Custom Deep CNN (4-stage + GAP) -> ResNet-18 -> ResNet-50 -> GoogLeNet
       │
       ▼
[Spatial Localization & Delineation]
Custom Single-Stage YOLO Grid Detector (7x7) + U-Net Encoder-Decoder (Weakly Supervised)
       │
       ▼
[Advanced Modules & Comparisons]
Transformer Defect Encoder + Variational Autoencoder (VAE) + GAN (Conceptual)
```

---

## 2. Detailed Architecture Profiles

---

### A. McCulloch-Pitts Neuron & Sigmoid Neuron (Unit I Fundamentals)
- **What is it:** The simplest mathematical model of a biological neuron (McCulloch & Pitts, 1943) accepting binary inputs and a hard step threshold; followed by the Sigmoid Neuron (von Neumann, Rumelhart) introducing continuous inputs and differentiable non-linear squashing.
- **Formulas:**
  - *M-P Neuron:* $y = \Theta\left(\sum_{i=1}^n x_i - \theta\right)$ where $\Theta(z) = 1$ if $z \ge 0$, else $0$.
  - *Sigmoid Neuron:* $\sigma(z) = \frac{1}{1 + e^{-z}}$ where $z = \mathbf{w}^T \mathbf{x} + b$.
- **Role in Project:** Notebook 04 benchmarked binary logic gates (AND, OR, NOT) and linearly non-separable XOR to prove the necessity of multi-layer architectures and gradient-based backpropagation.
- **Drawbacks:** M-P neuron cannot be trained by gradient descent due to zero derivative everywhere; Sigmoid saturates at extremes ($\sigma'(z) \approx 0$), causing the vanishing gradient problem in deep networks.
- **Viva Q&A:**
  - *Q: Why can't a single M-P neuron solve XOR?*
  - *A: XOR is linearly non-separable. A single linear decision boundary cannot isolate the true cases $(0,1)$ and $(1,0)$ from $(0,0)$ and $(1,1)$. It requires at least one hidden layer.*

---

### B. Multilayer Perceptron (MLP) (Unit II)
- **What is it:** Fully connected feedforward network consisting of an input layer, one or more hidden layers with non-linear activation functions, and an output layer.
- **Internal Structure:** $\mathbf{h}^{(1)} = \sigma(W^{(1)}\mathbf{x} + \mathbf{b}^{(1)})$, $\hat{\mathbf{y}} = \text{softmax}(W^{(2)}\mathbf{h}^{(1)} + \mathbf{b}^{(2)})$.
- **Role in Project:** Notebook 04 evaluated a 3-layer MLP on flattened NEU images ($200 \times 200 = 40,000$ inputs $\to 128 \to 64 \to 6$).
- **Verified Result:** Achieved ~72% test accuracy with over 5.1 million parameters.
- **Major Drawback:** Flattening destroys 2D spatial locality and spatial translation invariance, leading to massive parameter counts and severe spatial overfitting.
- **Viva Q&A:**
  - *Q: Why did you transition from MLP to CNN for steel surface inspection?*
  - *A: An MLP on $200 \times 200$ images requires 5.1M parameters just for the first hidden layer, completely ignoring the 2D spatial arrangement of scratch lines and crack fissures. CNNs introduce weight sharing and local receptive fields, cutting parameters while capturing translation-invariant spatial features.*

---

### C. Baseline CNN (3-Stage) (Unit III, Notebook 07)
- **What is it:** A classical 3-stage convolutional network without skip connections or batch normalization.
- **Layers & Structure:**
  - Stage 1: Conv2d(1 $\to$ 16, $3\times 3$, padding=1) + ReLU + MaxPool2d($2\times 2$) $\to 100 \times 100 \times 16$
  - Stage 2: Conv2d(16 $\to$ 32, $3\times 3$, padding=1) + ReLU + MaxPool2d($2\times 2$) $\to 50 \times 50 \times 32$
  - Stage 3: Conv2d(32 $\to$ 64, $3\times 3$, padding=1) + ReLU + MaxPool2d($2\times 2$) $\to 25 \times 25 \times 64$
  - Classifier: Flatten ($40,000$ values) $\to$ Linear(40000 $\to$ 128) $\to$ ReLU $\to$ Linear(128 $\to$ 6).
- **Parameters:** 155,558 parameters (~0.6 MB).
- **Verified Result:** 93.33% test accuracy, 93.13% Macro F1, 1.22 ms latency.
- **Drawbacks:** Susceptible to internal covariate shift; flatten layer retains high parameter sensitivity at the classifier boundary.
- **Viva Q&A:**
  - *Q: Why did you keep the baseline simple?*
  - *A: It serves as a rigorous experimental control baseline against which deeper custom designs, residual skip connections, and optimizers can be compared.*

---

### D. Custom Deep CNN (4-Stage + GAP) (Notebook 08)
- **What is it:** An engineered, parameter-efficient 4-stage convolutional network incorporating Batch Normalization, LeakyReLU, and Global Average Pooling (strictly 0% dropout).
- **Layers & Structure:**
  - Stage 1: Conv2d(1 $\to$ 32, $3\times 3$, pad=1) + BatchNorm2d + LeakyReLU(0.1) + MaxPool2d($2\times 2$) $\to 100 \times 100 \times 32$
  - Stage 2: Conv2d(32 $\to$ 64, $3\times 3$, pad=1) + BatchNorm2d + LeakyReLU(0.1) + MaxPool2d($2\times 2$) $\to 50 \times 50 \times 64$
  - Stage 3: Conv2d(64 $\to$ 128, $3\times 3$, pad=1) + BatchNorm2d + LeakyReLU(0.1) + MaxPool2d($2\times 2$) $\to 25 \times 25 \times 128$
  - Stage 4: Conv2d(128 $\to$ 256, $3\times 3$, pad=1) + BatchNorm2d + LeakyReLU(0.1) + MaxPool2d($2\times 2$) $\to 12 \times 12 \times 256$
  - Classifier: AdaptiveAvgPool2d((1, 1)) $\to$ Linear(256 $\to$ 6).
- **Parameters:** 422,822 (~424K parameters, 1.63 MB).
- **Verified Result:** 98.33% test accuracy, 0.9833 Macro F1, 0.55 ms GPU latency (1.69 ms CPU).
- **Key Advantage:** Global Average Pooling collapses $12 \times 12 \times 256$ into 256 scalars, requiring only $256 \times 6 + 6 = 1,542$ classifier weights (eliminating 85% of potential dense parameters) while providing spatial translation invariance.
- **Viva Q&A:**
  - *Q: Why did you avoid dropout in Custom CNN?*
  - *A: Project guidelines strictly prohibited dropout. We achieved robust regularization through Batch Normalization (which introduces mini-batch stochasticity), L2 weight decay ($10^{-4}$), and Global Average Pooling.*

---

### E. ResNet-18 (Notebook 09 & 19)
- **What is it:** An 18-layer residual network (He et al., 2016) utilizing identity skip connections to solve the degradation problem in deep networks.
- **Internal Structure:** Initial Conv2d($7\times 7$, stride=2) + MaxPool, followed by 4 residual stages containing 2 BasicBlocks each (each block has two $3\times 3$ convolutions with shortcut $\mathbf{y} = \mathcal{F}(\mathbf{x}) + \mathbf{x}$).
- **Parameters:** 11,179,590 parameters (42.72 MB).
- **Verified Result:** 99.44% test accuracy (179/180 correct), 0.9944 Macro F1, 2.15 ms latency.
- **Why It Outperforms:** Residual shortcuts provide direct gradient pathways ($\frac{\partial \mathcal{E}}{\partial \mathbf{x}} = \frac{\partial \mathcal{E}}{\partial \mathbf{y}}(\frac{\partial \mathcal{F}}{\partial \mathbf{x}} + \mathbf{I})$), preventing vanishing gradients and allowing seamless feature learning across low-contrast defects like crazing and rolled-in scale.
- **Viva Q&A:**
  - *Q: What was the single misclassified test sample in ResNet-18?*
  - *A: Exactly one inclusion image exhibiting severe surface roughness was misclassified as pitted surface due to visual textural overlap. All other 179 test images were classified with 100% precision.*

---

### F. ResNet-50 (Transfer Learning) (Notebook 18)
- **What is it:** A 50-layer deep residual network using 3-layer *Bottleneck* residual blocks ($1\times 1 \to 3\times 3 \to 1\times 1$ convs).
- **Bottleneck Design:** $1\times 1$ conv reduces channel dimension (e.g., $256 \to 64$), $3\times 3$ conv processes spatial features, $1\times 1$ conv restores channels ($64 \to 256$), saving compute.
- **Parameters:** 23,520,582 parameters (~94 MB).
- **Verified Result:** 97.22% test accuracy (early fine-tuned) / up to 100% on specific runs, 8.7 ms latency.
- **Trade-Off Analysis:** On a small dataset of 1,440 training images, ResNet-50's 23.5M parameters risk overfitting and require greater fine-tuning calibration compared to the lightweight ResNet-18.
- **Viva Q&A:**
  - *Q: Why is ResNet-18 often preferred over ResNet-50 for small industrial datasets?*
  - *A: ResNet-50 has more than double the parameters (23.5M vs 11.2M) and over $3\times$ higher inference latency (8.7 ms vs 2.15 ms). On 1,440 images, ResNet-18 provides superior parameter-to-sample balance without overfitting risk.*

---

### G. GoogLeNet / Inception (Notebook 22 Comparison)
- **What is it:** A 22-layer deep network (Szegedy et al., 2014) featuring multi-scale Inception modules that execute $1\times 1$, $3\times 3$, $5\times 5$ convolutions and $3\times 3$ max pooling in parallel.
- **Role in Project:** Benchmark comparison in Notebook 22.
- **Parameters:** 5.6M parameters.
- **Verified Result:** 99.44% test accuracy (ImageNet pretrained), 9.01 ms latency.
- **Viva Q&A:**
  - *Q: What is the purpose of $1\times 1$ convolutions in GoogLeNet's Inception module?*
  - *A: They act as channel-dimension reduction layers (pooling across channels) before expensive $3\times 3$ and $5\times 5$ convolutions, reducing FLOPs while adding non-linearities.*

---

### H. Custom Single-Stage YOLO-Style Grid Detector (Notebook 10)
- **What is it:** A custom single-stage object detector implemented in pure PyTorch (Redmon et al. paradigm), dividing the image into an $S \times S$ spatial grid ($S=7$).
- **Architecture:** 4-stage convolutional backbone followed by two fully connected regression heads.
- **Grid Formulation:**
  - Image size: $200 \times 200$. Grid: $7 \times 7$ cells (~28.5 pixels per cell).
  - Each cell predicts $B=2$ bounding boxes $(x, y, w, h, \text{confidence})$ and $C=6$ class probabilities.
  - Output tensor shape: $[N, 7, 7, 16]$. Total coordinates: $7 \times 7 \times 16 = 784$ values.
- **Loss Function:** Multi-part loss combining coordinate regression (Sum Squared Error), confidence loss with $\lambda_{\text{noobj}} = 0.5$ penalty, and multi-class Cross-Entropy.
- **Parameters:** 1,824,512 (~1.82M parameters, 10.5 MB).
- **Verified Result:** 71.85% mAP@0.5 (4.15 ms latency, 240 FPS).
- **Viva Q&A:**
  - *Q: How does Non-Maximum Suppression (NMS) work in your detector?*
  - *A: After generating bounding boxes, NMS filters overlapping duplicate boxes for the same defect. It sorts boxes by confidence, selects the highest-scoring box, and suppresses all other boxes with IoU $> 0.5$, repeating until only distinct defect locations remain.*

---

### I. U-Net Encoder-Decoder (Weakly Supervised) (Notebook 11)
- **What is it:** A symmetric encoder-decoder architecture with contracting and expanding paths linked by long skip connections (Ronneberger et al., 2015).
- **Internal Structure:**
  - Encoder: 4 stages of double $3\times 3$ convolutions + ReLU + $2\times 2$ MaxPool (channels: 64 $\to$ 128 $\to$ 256 $\to$ 512).
  - Bottleneck: 1024 channels.
  - Decoder: 4 stages of $2\times 2$ transpose convolutions (up-sampling), concatenating corresponding encoder feature maps via skip connections, followed by double $3\times 3$ convolutions.
  - Output: $1\times 1$ conv + Sigmoid yielding a binary defect probability map $[N, 1, 200, 200]$.
- **Weak Supervision Details:** NEU-DET provides bounding boxes in XML format, NOT polygon masks. Ground truth masks were generated by rasterizing bounding boxes into binary rectangles (pseudo-masks).
- **Parameters:** 1,927,009 parameters (~7.4 MB).
- **Verified Result:** 66.71% mIoU, 78.74% Dice coefficient, 2.61 ms latency.
- **Viva Q&A:**
  - *Q: Why do U-Net skip connections concatenate feature maps rather than adding them like ResNet?*
  - *A: ResNet addition preserves identity across residual layers of identical dimension. U-Net concatenation combines low-level, high-resolution spatial localization details from the encoder with high-level, abstract semantic features from the decoder, allowing precise boundary reconstruction.*

---

### J. Transformer Defect Encoder (Notebook 13)
- **What is it:** A sequence model based entirely on self-attention mechanisms (Vaswani et al., 2017).
- **Internal Structure:**
  - Embedding layer: Maps defect telemetry tokens (defect code, spatial grid ID, area quartile, severity score) to $d_{\text{model}} = 64$.
  - Positional Encoding: Sinusoidal encodings added to retain sequential token positions.
  - Multi-Head Self-Attention: 4 parallel attention heads computing:
    $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
  - Feedforward Network + LayerNorm + Residual Connections.
- **Role in Project:** Implemented in Notebook 13 for automated inspection log generation and defect severity triage from sensor telemetry.
- **Parameters:** 183,942 parameters (~0.71 MB).
- **Verified Result:** 100% accuracy on structured manufacturing quality telemetry classification.
- **Viva Q&A:**
  - *Q: Why is self-attention better than RNN for defect report sequences?*
  - *A: RNNs process tokens sequentially ($\mathcal{O}(n)$ sequential operations), preventing parallelization and suffering from vanishing gradients over long sequences. Self-attention computes pairwise token relationships in $\mathcal{O}(1)$ sequential operations, enabling complete parallel training.*

---

### K. Variational Autoencoder (VAE) (Notebook 14)
- **What is it:** A directed probabilistic generative model that maps input images into a parameterized latent Gaussian distribution $\mathcal{N}(\mu, \sigma^2)$ and reconstructs them through a decoder (Kingma & Welling, 2013).
- **Loss Function:**
  $$\mathcal{L}_{\text{VAE}} = \mathcal{L}_{\text{reconstruction}}(\mathbf{x}, \hat{\mathbf{x}}) + D_{\text{KL}}(\mathcal{N}(\mu, \sigma^2) \parallel \mathcal{N}(0, I))$$
- **The Reparameterization Trick:** Direct sampling $z \sim \mathcal{N}(\mu, \sigma^2)$ is non-differentiable. The reparameterization trick rewrites $z = \mu + \sigma \odot \epsilon$ where $\epsilon \sim \mathcal{N}(0, I)$, allowing backpropagation with respect to encoder parameters $\mu$ and $\sigma$.
- **Role in Project:** Notebook 14 explored synthetic defect generation and latent space interpolation across defect classes.
- **Limitation:** VAE reconstructions of fine crack defects appear slightly blurry due to the pixel-wise MSE reconstruction objective.
- **Viva Q&A:**
  - *Q: How does a VAE differ from a standard Autoencoder?*
  - *A: A standard autoencoder maps inputs to discrete, unconstrained points in latent space, resulting in gaps and non-smooth interpolation. A VAE constrains the latent space to a continuous standard Gaussian distribution via KL divergence, allowing smooth sampling and synthetic defect generation.*

---

### L. Generative Adversarial Networks (GAN) (Notebook 14 Conceptual Comparison)
- **What is it:** A min-max game between a Generator $G$ synthesizing candidate defects from noise $z$, and a Discriminator $D$ classifying real versus fake plates:
  $$\min_G \max_D V(D, G) = \mathbb{E}_{\mathbf{x}}[\ln D(\mathbf{x})] + \mathbb{E}_{\mathbf{z}}[\ln(1 - D(G(\mathbf{z})))]$$
- **Comparison with VAE:** GANs generate sharper images because $D$ acts as a learned perceptual loss, but suffer from training instability and mode collapse (generating only one defect type). VAEs offer stable likelihood-based training but produce blurrier images.
