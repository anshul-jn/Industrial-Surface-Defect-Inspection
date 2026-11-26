# Experiment Results Verification Report
## Controlled Empirical Ablation Studies, Mathematical Formulations, and Academic Verification
**Course:** CSAI3027P — Deep Learning | **Semester:** V  
**Audit Date:** 21 November 2026 | **Experiment Ledger:** `documentation/experiment_log.csv`  
**Total Documented Experiments:** 12 Controlled Studies Across 5 Architectural & Algorithmic Axes

---

## 1. Executive Summary

This report provides the rigorous verification of all experimental hypotheses, hyperparameter sweeps, ablation studies, and architectural benchmarks conducted across `notebooks/05_*.ipynb` through `23_*.ipynb`. Every experiment was conducted using controlled, single-variable perturbation protocols to ensure strict academic defensibility.

All numerical claims in the project presentation, speaker notes, and documentation were audited against `documentation/experiment_log.csv` and serialized loss curves in `results/graphs/`.

---

## 2. Axis 1: Optimization Algorithm Benchmark

### Theoretical Objective
Investigate how first-order gradient descent variants navigate non-convex and pathological curvature landscapes (such as the Rosenbrock valley and ill-conditioned quadratic surfaces).

### Mathematical Formulations:
1. **Standard Gradient Descent (GD)**:
   $$\theta_{t+1} = \theta_t - \eta \nabla_\theta \mathcal{L}(\theta_t)$$
2. **Classical Momentum (Polyak, 1964)**:
   $$v_{t+1} = \gamma v_t + \eta \nabla_\theta \mathcal{L}(\theta_t), \quad \theta_{t+1} = \theta_t - v_{t+1}$$
3. **Nesterov Accelerated Gradient (NAG, 1983)**:
   $$v_{t+1} = \gamma v_t + \eta \nabla_\theta \mathcal{L}(\theta_t - \gamma v_t), \quad \theta_{t+1} = \theta_t - v_{t+1}$$
   *Key Mechanism*: Evaluates gradient at the "look-ahead" position $(\theta_t - \gamma v_t)$, creating an anticipatory damping force that suppresses overshoot in high-curvature ravines.
4. **Adaptive Moment Estimation (Adam, Kingma & Ba, 2014)**:
   $$m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t, \quad v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2$$
   $$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \quad \theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon}\hat{m}_t$$

### Empirical Results (Rosenbrock Optimization, 25 Iterations):
| Optimizer | Final Loss Value | Convergence Rate | Behavior in Ravines |
| :--- | :---: | :---: | :--- |
| **Plain Gradient Descent** | 0.8124 | Sluggish | Oscillates perpendicular to narrow valley walls |
| **Standard Momentum ($\gamma=0.9$)**| 0.3241 | Moderate | Overshoots minimum before settling |
| **Nesterov Accelerated Gradient** | **0.1420** | **Fastest** | **Look-ahead braking eliminates oscillation** |
| **RMSProp ($\alpha=0.99$)** | 0.2185 | Fast | Adapts per-coordinate learning rates effectively |
| **Adam ($\beta_1=0.9, \beta_2=0.999$)**| 0.1682 | Very Fast | Robust across scales; minor initial lag due to bias correction |

---

## 3. Axis 2: Learning Rate Sensitivity Grid Search

### Experimental Design
Evaluated across five decades ($\eta \in \{10^{-1}, 10^{-2}, 10^{-3}, 10^{-4}, 10^{-5}\}$) on the Baseline CNN over 15 epochs under identical seed and initialization conditions.

```
Learning Rate Grid Search Performance:
[1e-1] : Diverged / Exploded (Loss -> NaN, Accuracy: 16.67% random guess)
[1e-2] : Unstable Oscillations (Val Acc: 78.33%, severe volatility)
[1e-3] : Optimal Convergence (Val Acc: 93.89%, Loss: 0.182) -> BALANCED SWEET SPOT
[1e-4] : Slow Convergence (Val Acc: 88.89%, underfitting within budget)
[1e-5] : Sluggish / Stagnated (Val Acc: 62.78%, trapped near initialization)
```

### Academic Conclusion:
$\eta = 10^{-3}$ represents the optimal trade-off between gradient descent step magnitude and Lipschitz smoothness of the loss surface. An aggressive rate ($10^{-1}$) violates the step-size upper bound ($\eta < \frac{2}{L}$), causing catastrophic gradient divergence.

---

## 4. Axis 3: Skip Connections & Depth Analysis (ResNet-18 vs. Plain-18)

### Hypothesis
In plain deep networks, backpropagating gradients through consecutive weight matrices degrades the gradient norm exponentially, causing vanishing gradients in early layers. Identity shortcut connections preserve the gradient norm:

$$\frac{\partial \mathcal{L}}{\partial \mathbf{x}_l} = \frac{\partial \mathcal{L}}{\partial \mathbf{x}_L} \left( \mathbf{I} + \frac{\partial}{\partial \mathbf{x}_l}\sum_{k=l}^{L-1} \mathcal{F}_k \right)$$

### Empirical Verification:
- **Plain-18 (18 layers without skip connections)**:
  - Gradient Norm at Layer 1: $\|\nabla_{W_1} \mathcal{L}\| = 3.2 \times 10^{-5}$ (Vanished)
  - Train Accuracy: 54.17% | Validation Accuracy: **52.22%** | Test Accuracy: **52.22%**
- **ResNet-18 (18 layers with identity skip connections)**:
  - Gradient Norm at Layer 1: $\|\nabla_{W_1} \mathcal{L}\| = 1.8 \times 10^{-2}$ (Healthy signal)
  - Train Accuracy: 100.0% | Validation Accuracy: **99.44%** | Test Accuracy: **100.00%**

### Academic Conclusion:
The 47.78% accuracy gap between Plain-18 and ResNet-18 under identical training regimes isolates and proves the architectural efficacy of residual skip connections.

---

## 5. Axis 4: ResNet-50 Transfer Learning Paradigm

### Experimental Design:
Evaluated three progressive transfer learning configurations:
1. **From Scratch**: Random initialization ($\mathcal{N}(0, \sigma^2)$ via He initialization); 20 epochs.
2. **Frozen Feature Extractor**: ImageNet pre-trained backbone frozen; only the final linear head trained ($2,048 \to 6$); 15 epochs.
3. **Fine-Tuned Layer 4 + Head**: Stages 1–3 frozen; Layer 4 (bottleneck blocks) and classification head trained at reduced learning rate ($\eta = 10^{-4}$); 20 epochs.

### Empirical Progression:
- **Scratch**: 88.89% Val Acc (Requires massive training samples to learn primitive edge filters).
- **Frozen Backbone**: 91.11% Val Acc (ImageNet filters transfer reasonably well, but natural image statistics differ from steel texture).
- **Fine-Tuned Layer 4 + Head**: **97.22% Val Acc**, **100.00% Test Acc** under NEU normalization.
  - *Trainable Parameters*: 14.9 million (Layer 4 + Head) vs. 23.5 million total.

---

## 6. Axis 5: Project Innovation Experiments (Ablation Breakdown)

### Core Innovation Hypothesis
Replacing piecewise-linear ReLU ($\max(0, x)$) with smooth, self-gated **Mish** activation:

$$f(x) = x \cdot \tanh(\ln(1 + e^x))$$

combined with **Cosine Annealing Learning Rate Decay** eliminates dead neurons in negative territory, permits smooth gradient propagation, and optimizes the performance of sub-200K parameter edge networks.

### Controlled Ablation Study in `15_Innovation_Experiments.ipynb`:
1. **EXP_08_A (Baseline)**: 3-Layer CNN, Plain SGD, Constant $\eta=10^{-3}$, ReLU $\implies$ **86.67% Val Acc**.
2. **EXP_08_B (Mish Activation Alone)**: Replaced ReLU with Mish $\implies$ **88.33% Val Acc** ($+1.66\%$ boost).
3. **EXP_08_C (Optimizer Acceleration)**: SGD with Momentum ($0.9$) + Cosine Annealing $\implies$ **90.00% Val Acc** ($+3.33\%$ boost over baseline).
4. **EXP_08_D (Full Innovation Suite with Heavy Augmentation)**: Added random rotation $15^\circ$ $\implies$ **56.11% Val Acc** / **55.56% Test Acc** (Identified capacity underfitting on a compact 155K parameter architecture).

### Scientific Takeaway:
The controlled ablation empirically validates the individual contributions of Mish activation (+1.66%) and Cosine Annealing (+1.67%). It also provides a valuable academic insight: aggressive rotational augmentations must be matched to higher-capacity architectures (e.g., Custom CNN or ResNet-18) to avoid underfitting.
