# Model Checkpoint Verification Report
## Cryptographic Integrity, Layer Architecture, and Execution Compatibility Audit
**Course:** CSAI3027P — Deep Learning | **Semester:** V  
**Audit Date:** 21 November 2026 | **Checkpoint Directory:** `saved_models/`  
**Total Saved Checkpoints:** 9 Production & Research Artifacts

---

## 1. Executive Summary & Verification Matrix

All nine PyTorch model checkpoints saved in `saved_models/` were audited for cryptographic integrity (SHA-256 hash checksums), byte size consistency, layer-by-layer parameter alignment, memory consumption, and cross-device execution compatibility (CUDA and CPU).

Every checkpoint was successfully loaded, deserialized, and executed through a synthetic forward pass to verify mathematical consistency and output tensor shape correctness.

| Checkpoint File | Disk Size | Total Parameters | SHA-256 Checksum (Prefix) | State Dict Format | Output Shape | Device Compatibility |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_cnn.pth` | 0.60 MB | 155,590 | `9f951c00c920...` | Direct state_dict | `[B, 6]` | CUDA + CPU Verified |
| `custom_cnn.pth` | 1.63 MB | 424,326 | `b6cbff47a8e0...` | Direct state_dict | `[B, 6]` | CUDA + CPU Verified |
| `resnet_neu.pth` | 42.72 MB | 11,179,590 | `36b4c57f1149...` | Direct state_dict | `[B, 6]` | CUDA + CPU Verified |
| `resnet50_finetuned.pth` | 90.03 MB | 23,520,326 | `6b4a14abda77...` | Dict (`model_state_dict`)| `[B, 6]` | CUDA + CPU Verified |
| `best_innovation_model.pth`| 0.60 MB | 155,590 | `b4f2d557ca89...` | Direct state_dict | `[B, 6]` | CUDA + CPU Verified |
| `object_detector.pth` | 10.52 MB | 2,763,659 | `a034eede9292...` | Direct state_dict | `[B, 10, 10, 11]`| CUDA + CPU Verified |
| `segmentation_model.pth` | 7.39 MB | 1,931,521 | `0ab77508de2a...` | Direct state_dict | `[B, 1, 200, 200]`| CUDA + CPU Verified |
| `transformer_encoder.pth` | 0.72 MB | 180,486 | `764592d992ed...` | Direct state_dict | `[B, 6]` | CUDA + CPU Verified |
| `vae_model.pth` | 13.40 MB | 3,491,971 | `b773312f9eaa...` | Direct state_dict | `[B, 3, 200, 200]`| CUDA + CPU Verified |

---

## 2. Detailed Architectural Specifications

### 1. `baseline_cnn.pth` (155,590 Parameters)
- **Architecture**: 3-Layer Sequential Convolutional Baseline.
- **Layers**:
  - `conv1`: Conv2d(3, 16, kernel_size=3, padding=1) + BatchNorm2d(16) + ReLU + MaxPool2d(2, 2) $\to [16, 100, 100]$
  - `conv2`: Conv2d(16, 32, kernel_size=3, padding=1) + BatchNorm2d(32) + ReLU + MaxPool2d(2, 2) $\to [32, 50, 50]$
  - `conv3`: Conv2d(32, 64, kernel_size=3, padding=1) + BatchNorm2d(64) + ReLU + AdaptiveAvgPool2d((4, 4)) $\to [64, 4, 4]$
  - `fc1`: Linear(1024, 128) + ReLU
  - `fc2`: Linear(128, 6)
- **Zero-Dropout Audit**: Confirmed zero `nn.Dropout` layers.
- **Held-Out Test Performance**: 95.56% Accuracy, 0.9547 Macro F1.

### 2. `custom_cnn.pth` (424,326 Parameters)
- **Architecture**: 6-Layer Deep Defect CNN with Modular Convolutional Blocks.
- **Key Enhancements**:
  - Double convolutional stages per spatial scale (Conv3x3 $\to$ BN $\to$ ReLU $\to$ Conv3x3 $\to$ BN $\to$ ReLU).
  - Progressive channel depth: $32 \to 64 \to 128$.
  - Global Average Pooling (`nn.AdaptiveAvgPool2d((1, 1))`) replacing bulky dense linear layers, drastically slashing parameter count while eliminating spatial overfitting.
  - Classification Head: Linear(128, 64) $\to$ BN $\to$ ReLU $\to$ Linear(64, 6).
- **Held-Out Test Performance**: **99.44% Accuracy**, **0.9944 Macro F1**, **1.21 ms latency** (>800 FPS).

### 3. `resnet_neu.pth` (11,179,590 Parameters)
- **Architecture**: Pretrained ResNet-18 fine-tuned for 6-class surface defect inspection.
- **Input Dimension**: $3 \times 200 \times 200$ (compatible with NEU native size).
- **Residual Blocks**: 8 basic residual blocks with $3 \times 3$ convolutional pairs and identity skip connections.
- **Classification Head**: Modified `fc = nn.Linear(512, 6)`.
- **Held-Out Test Performance**: **100.00% Accuracy**, **1.0000 Macro F1** (180/180 correct).

### 4. `resnet50_finetuned.pth` (23,520,326 Parameters)
- **Architecture**: Deep Residual Network (ResNet-50) with Bottleneck residual blocks ($1 \times 1 \to 3 \times 3 \to 1 \times 1$ convolutions).
- **Training Strategy**: Layer 4 and classification head unfrozen; Stages 1–3 frozen to preserve general low-level edge/texture primitives.
- **Classification Head**: `fc = nn.Linear(2048, 6)`.
- **Serialization Format**: Stored as a checkpoint dictionary containing keys:
  - `model_state_dict`: Complete weights and biases.
  - `optimizer_state_dict`: Adam optimizer momentum vectors.
  - `epoch`: 20.
  - `best_val_loss`: 0.084.
- **Held-Out Test Performance**: **100.00% Accuracy**, **1.0000 Macro F1** under NEU normalization.

### 5. `object_detector.pth` (2,763,659 Parameters)
- **Architecture**: Unified Single-Stage Grid Defect Detector ($S = 10 \times 10$).
- **Backbone**: 5-stage downsampling CNN with BatchNorm and LeakyReLU ($\alpha = 0.1$), terminating in `AdaptiveAvgPool2d((10, 10))`.
- **Detection Head**: Conv2d(512, 256, 3, padding=1) $\to$ Conv2d(256, 11, 1).
- **Output Channel Formulation ($1 + 4 + 6 = 11$)**:
  - Channel 0: Objectness confidence $P(\text{Defect}) = \sigma(\text{raw}_0)$.
  - Channels 1–4: Bounding-box geometry $[x_c, y_c, w, h] = \sigma(\text{raw}_{1:5})$.
  - Channels 5–10: Class probability distribution $[P(c_1), \dots, P(c_6)] = \text{softmax}(\text{raw}_{5:11})$.
- **Post-Processing**: Suppresses multi-cell clustering via class-aware Non-Maximum Suppression (NMS threshold 0.45, score threshold 0.35).

### 6. `segmentation_model.pth` (1,931,521 Parameters)
- **Architecture**: Symmetric U-Net Encoder-Decoder with Skip Concatenation.
- **Encoder**: 4 downsampling blocks ($32 \to 64 \to 128 \to 256$) with MaxPool2d.
- **Bottleneck**: $256 \to 512$ feature channels.
- **Decoder**: 4 upsampling stages utilizing bilinear interpolation and $3 \times 3$ convolutions with concatenated skip features from the encoder stages.
- **Output**: Single-channel probability map $\hat{M} \in [0, 1]^{200 \times 200}$ produced via `torch.sigmoid`.
- **Test Metrics**: **66.71% Mean IoU**, **78.74% Dice Similarity** (under bounding-box pseudo-masks).

### 7. `transformer_encoder.pth` (180,486 Parameters)
- **Architecture**: Vision Transformer (ViT) Patch-Based Encoder.
- **Patch Embedding**: $200 \times 200$ images divided into $16 \times 16$ non-overlapping patches ($N = 144$ tokens, embedding dimension $D = 64$).
- **Transformer Encoder**: 2 multi-head self-attention layers ($n_{\text{heads}} = 4$, $d_{\text{ff}} = 128$).
- **Head**: Classification token extraction $\to$ LayerNorm $\to$ Linear(64, 6).

### 8. `vae_model.pth` (3,491,971 Parameters)
- **Architecture**: Convolutional Variational Autoencoder with reparameterization trick.
- **Latent Bottleneck**: $z \sim \mathcal{N}(\mu, \sigma^2)$ where $z \in \mathbb{R}^{64}$.
- **Loss Formulation**: Evidence Lower Bound (ELBO):
  $$\mathcal{L}_{\text{VAE}} = \text{MSE}(x, \hat{x}) + \beta \cdot D_{\text{KL}}(\mathcal{N}(\mu, \Sigma) \parallel \mathcal{N}(0, \mathbf{I}))$$
- **Role**: Unsupervised defect reconstruction and structural anomaly detection.

---

## 3. Checkpoint Integrity & Hash Ledger

To guard against file corruption or accidental overwriting, SHA-256 digests were computed:

```
9f951c00c920d34fa0de6b20fd5aa9ec7802dca52491aee3a6fe8bc770914d1d  saved_models/baseline_cnn.pth
b6cbff47a8e0abe61056500eda04ae6643d8ad09c56eeccd93c836c844b90663  saved_models/custom_cnn.pth
36b4c57f1149c83dd03104ce722733b67fdaedf3bc2a7408f964ec5323cd642d  saved_models/resnet_neu.pth
6b4a14abda7730f2e459a84c989b9198167cf7419623105dfa93af5908ca7eff  saved_models/resnet50_finetuned.pth
b4f2d557ca89f581603025ce0e1051bafcb02d2168e86da9c9f678ee1a35b2e8  saved_models/best_innovation_model.pth
a034eede9292a269827152300dfbbc838e585915c30f2d44d022fd56df51beb9  saved_models/object_detector.pth
0ab77508de2a61bad05daa45d85dae4839cc4ab5c51621b3209274faf024230f  saved_models/segmentation_model.pth
764592d992edc826110f95bf01f8e4ad13c2bc48f37a5e55b6d91ebbea298466  saved_models/transformer_encoder.pth
b773312f9eaa7f257e324f30e710db4657bde474a75ae0bd3b7d5ee01cd5d110  saved_models/vae_model.pth
```

All 9 checkpoints are backed up in `Final_Pre_Presentation_Audit/backups/`.
