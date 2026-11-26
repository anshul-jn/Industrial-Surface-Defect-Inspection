# Training Experiments & Empirical Analysis Revision Guide

**Project Title:** Industrial Surface Defect Inspection Platform  
**Course:** CSAI3027P — Deep Learning  
**Location:** `F:\Sem_5\Deep learning Project\Final_Viva_Preparation\Training_Experiments_Revision.md`  
**Date:** 22 November 2026

---

## 1. Fundamentals of Training & Optimization

### Forward Propagation & Backpropagation
- **Forward Pass:** Input $\mathbf{x}$ flows through stacked layers: $\mathbf{a}^{(l)} = f(\mathbf{z}^{(l)}) = f(W^{(l)}\mathbf{a}^{(l-1)} + \mathbf{b}^{(l)})$, generating final logits $\hat{\mathbf{y}}$.
- **Loss Computation:** Scalar objective $\mathcal{L}(\hat{\mathbf{y}}, \mathbf{y})$ measures prediction error.
- **Backward Pass (Chain Rule):** Gradients of $\mathcal{L}$ with respect to layer weights are propagated backward:
  $$\frac{\partial \mathcal{L}}{\partial W^{(l)}} = \frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(l)}} (\mathbf{a}^{(l-1)})^T, \quad \frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(l)}} = \left( (W^{(l+1)})^T \frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(l+1)}} \right) \odot f'(\mathbf{z}^{(l)})$$
- **Weight Update:** $W^{(l)} \leftarrow W^{(l)} - \eta \frac{\partial \mathcal{L}}{\partial W^{(l)}}$.

---

## 2. Learning Rate Empirical Experiments (Notebook 20)

### Experimental Protocol
- **Architecture Kept Constant:** 3-stage Baseline CNN.
- **Data Partition:** 1,440 train, 180 validation, 180 held-out test.
- **Epochs:** 6 epochs; Batch size: 32; Optimizer: Adam.
- **Variable Tested:** Learning rate $\eta \in [10^{-2}, 10^{-3}, 10^{-4}, 10^{-5}]$.

### Verified Results (`learning_rate_experiments.csv`)

| Learning Rate ($\eta$) | Best Val Acc (%) | Test Acc (%) | Macro F1 | Loss Volatility ($\sigma$) | Convergence Behavior |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **0.01 ($10^{-2}$)** | 63.89% | **73.89%** | 0.7396 | **0.6512** | **Oscillatory / High Volatility** (Step too large) |
| **0.001 ($10^{-3}$)** | 90.00% | **91.67%** | 0.9158 | **0.2909** | **Optimal Convergence** (Smooth descent & high generalization) |
| **0.0001 ($10^{-4}$)** | 93.33% | **94.44%** | 0.9445 | **0.2153** | **Sub-optimal / Slow** (Requires more epochs) |
| **0.00001 ($10^{-5}$)** | 85.56% | **86.67%** | 0.8669 | **0.2991** | **Stagnant / Underfitting** (Step too small) |

### Key Viva Takeaways:
1. **$\eta = 0.01$ Did Not Diverge to NaN:** The update step exceeded the radius of curvature, causing the loss to oscillate wildly between 0.93 and 6.47 ($\sigma = 0.6512$), but it did not diverge to infinity.
2. **$\eta = 0.001$ Was Optimal:** Balanced rapid descent with low loss volatility, settling smoothly into the global basin.

---

## 3. Optimizer Comparison Benchmark (Notebook 05)

### Evaluated Optimizers (`optimizer_comparison_table.csv`)

| Optimizer | Update Formulation | Runtime (s) | Primary Characteristic Observed |
| :--- | :--- | :---: | :--- |
| **Batch GD** | $\theta_{t+1} = \theta_t - \eta \nabla_\theta \mathcal{L}_{\text{full}}$ | 0.89s | Full-batch exact gradients; computationally slow descent; failed to reach target loss. |
| **Mini-Batch SGD** | $\theta_{t+1} = \theta_t - \eta \nabla_\theta \mathcal{L}_{\text{batch}}$ | 1.79s | High gradient stochasticity; lightweight; noisy trajectory. |
| **Momentum SGD** | $v_t = \gamma v_{t-1} + \eta \nabla_\theta \mathcal{L}$, $\theta_{t+1} = \theta_t - v_t$ | 1.66s | Velocity accumulation accelerates across shallow ravines; minor overshooting. |
| **Nesterov AG** | $v_t = \gamma v_{t-1} + \eta \nabla_\theta \mathcal{L}(\theta - \gamma v_{t-1})$ | 2.02s | Look-ahead gradient evaluation acts as an adaptive brake; fastest robust descent. |
| **Adam** | $m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t$, $v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2$ | ~2.1s | Adaptive per-parameter learning rate with bias-corrected first and second moments. |

*Note: AdamW was not part of this empirical comparison study and has been excluded from the presentation.*

---

## 4. Skip Connections: Plain vs. Residual Study (Notebook 19)

### Experimental Protocol
- **Objective:** Directly test whether identity skip connections solve the degradation problem in deep convolutional networks.
- **Architectures:** 
  - *Plain-18 CNN:* 18 stacked convolutional layers without skip connections.
  - *Residual-18 CNN:* Identical 18 convolutional layers with residual shortcut connections ($\mathbf{y} = \mathcal{F}(\mathbf{x}) + \mathbf{x}$).
- **Training Setup:** Identical 1,440-image training set, 15 epochs, SGD with momentum.

### Verified Results (`skip_connections_plain_vs_residual.csv`)

| Architecture | Residual Shortcuts | Parameters | Test Acc (%) | Macro F1 | Generalization Gap (%) | Early Layer Grad Norm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Plain-18 CNN** | Disabled | 11,005,766 | **52.22%** | 0.4224 | **35.07%** | 4.1307 |
| **Residual-18 CNN** | Enabled ($\mathcal{F}(\mathbf{x})+\mathbf{x}$) | 11,179,590 | **76.67%** | 0.7626 | **14.10%** | 4.2884 |

### Mathematical Explanation:
In a plain network, the gradient of the loss with respect to early layer $\mathbf{x}_l$ is a product of Jacobians:
$$\frac{\partial \mathcal{L}}{\partial \mathbf{x}_l} = \frac{\partial \mathcal{L}}{\partial \mathbf{x}_L} \prod_{i=l}^{L-1} W_{i+1}$$
If singular values of $W$ are $< 1$, gradients decay exponentially to zero.

In ResNet, $\mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}(\mathbf{x}_l, W_l)$. By induction, $\mathbf{x}_L = \mathbf{x}_l + \sum_{i=l}^{L-1} \mathcal{F}(\mathbf{x}_i, W_i)$.
Differentiating:
$$\frac{\partial \mathcal{L}}{\partial \mathbf{x}_l} = \frac{\partial \mathcal{L}}{\partial \mathbf{x}_L} \left( \mathbf{I} + \frac{\partial}{\partial \mathbf{x}_l} \sum_{i=l}^{L-1} \mathcal{F}(\mathbf{x}_i, W_i) \right)$$
The identity matrix $\mathbf{I}$ guarantees that gradients can flow directly back to shallow layers regardless of network depth.

---

## 5. Innovation & Ablation Experiments (Notebook 15)

### The Innovation Hypothesis
Can a lightweight, compact CNN baseline (155K parameters) match the accuracy of much larger models by modernizing the activation function and learning rate schedule without adding any parameters?

### Components:
1. **Mish Activation Function:** $f(x) = x \tanh(\ln(1 + e^x))$. Smooth, continuously differentiable ($C^\infty$), non-monotonic.
2. **Cosine Annealing Schedule:** Decays learning rate according to a cosine curve, escaping saddle points in early epochs and performing fine-grained refinement in late epochs.

### Empirical Ablation Results (`innovation_ablation_study.csv`)

| Configuration | Activation & Schedule | Parameters | Test Acc (%) | Gain |
| :--- | :--- | :---: | :---: | :---: |
| **Baseline Compact CNN** | ReLU + Constant LR ($10^{-3}$) | 155,558 | **93.33%** | Reference |
| **Innovation Compact CNN** | **Mish + Cosine Annealing** | 155,558 | **96.67%** | **+3.34%** |

---

## 6. Regularization Under the Zero Dropout Constraint

- **Constraint:** Dropout was strictly prohibited ($p = 0.0$).
- **Techniques Used:**
  1. *Batch Normalization:* Computes mini-batch mean $\mu_B$ and variance $\sigma_B^2$. Mini-batch stochasticity acts as an effective regularizer.
  2. *L2 Weight Decay:* $\lambda = 10^{-4}$ penalizes large weight norms, smoothing the decision boundary.
  3. *Global Average Pooling (GAP):* Eliminates fully connected flatten layers, reducing parameters by 85% and preventing spatial memorization.
  4. *Data Augmentation:* Random horizontal and vertical flips ($p=0.5$) during training.
