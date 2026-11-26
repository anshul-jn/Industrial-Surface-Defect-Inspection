# Live Coding & Practical Debugging Preparation Guide

**Project Title:** Industrial Surface Defect Inspection Platform  
**Target:** On-the-Spot Viva Coding, Layer Modification & Debugging Tasks  
**Location:** `F:\Sem_5\Deep learning Project\Final_Viva_Preparation\Live_Coding_Practice.md`  
**Date:** 22 November 2026

---

## 1. Ten High-Probability Coding Tasks During Viva

---

### Task 1: Load a Saved Checkpoint and Run Inference on an Image
**Professor:** *"Write a concise script to load `custom_cnn.pth` and predict the defect class of an arbitrary image."*

```python
import torch
import torchvision.transforms as transforms
from PIL import Image
# Assuming CustomDeepDefectCNN is defined or imported
from custom_cnn_model import CustomDeepDefectCNN

# 1. Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 2. Instantiate and load model weights
model = CustomDeepDefectCNN(num_classes=6).to(device)
checkpoint = torch.load(r"F:\Sem_5\Deep learning Project\saved_models\custom_cnn.pth", map_location=device)
model.load_state_dict(checkpoint)
model.eval()

# 3. Pipeline preprocessing (Exact training parameters)
preprocess = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((200, 200)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5052], std=[0.2081])
])

# 4. Ingest and preprocess image
img = Image.open("unseen_surface_plate.jpg")
img_tensor = preprocess(img).unsqueeze(0).to(device)  # Shape: [1, 1, 200, 200]

# 5. Execute inference under torch.no_grad()
classes = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches']
with torch.no_grad():
    logits = model(img_tensor)
    probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
    pred_idx = probs.argmax()

print(f"Predicted Defect: {classes[pred_idx]} ({probs[pred_idx]*100:.2f}%)")
```

---

### Task 2: Freeze and Unfreeze Layers for Fine-Tuning
**Professor:** *"Show me how you freeze the backbone of a pretrained ResNet-18 and train only the final classification layer."*

```python
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

# 1. Load pretrained ResNet-18
model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)

# 2. Freeze all convolutional backbone parameters
for param in model.parameters():
    param.requires_grad = False

# 3. Adapt input conv to 1-channel grayscale (Trainable)
old_conv = model.conv1
model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
model.conv1.requires_grad = True

# 4. Replace final FC layer with 6-class classifier (Trainable)
in_features = model.fc.in_features  # 512
model.fc = nn.Linear(in_features, 6)
model.fc.requires_grad = True

# 5. Optimizer receives only parameters where requires_grad == True
trainable_params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.Adam(trainable_params, lr=1e-3)
print(f"Total params: {sum(p.numel() for p in model.parameters())}")
print(f"Trainable params: {sum(p.numel() for p in trainable_params)}")
```

---

### Task 3: Implement Custom CNN with Global Average Pooling (GAP)
**Professor:** *"Code your 4-stage Custom CNN architecture with BatchNorm and GAP from scratch."*

```python
import torch
import torch.nn as nn

class CustomDeepDefectCNN(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        
        def conv_block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.LeakyReLU(0.1),
                nn.MaxPool2d(kernel_size=2, stride=2)
            )
        
        self.features = nn.Sequential(
            conv_block(1, 32),    # 200x200 -> 100x100
            conv_block(32, 64),   # 100x100 -> 50x50
            conv_block(64, 128),  # 50x50 -> 25x25
            conv_block(128, 256)  # 25x25 -> 12x12
        )
        
        # Global Average Pooling collapses 12x12x256 to 1x1x256
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.gap(x)
        x = torch.flatten(x, 1)  # Shape: [N, 256]
        return self.classifier(x)
```

---

### Task 4: Implement Mish Activation Function from Scratch
**Professor:** *"Write the mathematical formulation and PyTorch module for the Mish activation function."*

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class Mish(nn.Module):
    """
    Mish: A Self Regularized Non-Monotonic Neural Activation Function
    Formula: f(x) = x * tanh(softplus(x)) = x * tanh(ln(1 + e^x))
    """
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x * torch.tanh(F.softplus(x))

# Test verification
mish = Mish()
test_input = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
print("Mish outputs:", mish(test_input))
# Notice for -2.0, output is -0.2526 (small negative value, avoiding dead neurons)
```

---

### Task 5: Calculate IoU (Intersection over Union) Between Two Bounding Boxes
**Professor:** *"Write a function in Python to compute the IoU of two boxes $[x_1, y_1, x_2, y_2]$."*

```python
def compute_iou(boxA, boxB):
    # box format: [x1, y1, x2, y2]
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    # Compute intersection area
    inter_width = max(0, xB - xA)
    inter_height = max(0, yB - yA)
    inter_area = inter_width * inter_height

    # Compute union area
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    union_area = areaA + areaB - inter_area

    if union_area == 0:
        return 0.0
    return inter_area / union_area

# Example:
b1 = [10, 10, 50, 50]
b2 = [30, 30, 70, 70]
print(f"IoU: {compute_iou(b1, b2):.4f}")
```

---

### Task 6: Compute and Plot a Confusion Matrix
**Professor:** *"Show how you generated the confusion matrix and computed Macro F1."*

```python
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

y_true = np.array([0, 1, 2, 3, 4, 5, 0, 1, 2, 3])
y_pred = np.array([0, 1, 2, 3, 4, 5, 0, 1, 3, 3])  # one error: 2 misclassified as 3

cm = confusion_matrix(y_true, y_pred)
print("Confusion Matrix:\n", cm)

report = classification_report(y_true, y_pred, output_dict=True)
print(f"Overall Accuracy: {report['accuracy']*100:.2f}%")
print(f"Macro F1-Score: {report['macro avg']['f1-score']:.4f}")
```

---

### Task 7: Common PyTorch Runtime Errors & Solutions
1. **`RuntimeError: size mismatch, m1: [32 x 40000], m2: [1024 x 128]`**
   - *Cause:* Flattened feature dimension ($40,000$) does not match the input features of the first Linear layer ($1,024$).
   - *Fix:* Replace manual flatten with `nn.AdaptiveAvgPool2d((1, 1))` to guarantee fixed input dimensions regardless of spatial resolution.
2. **`RuntimeError: Expected all tensors to be on the same device`**
   - *Cause:* Input tensor is on CPU while model weights are on GPU (CUDA).
   - *Fix:* Ensure `tensor = tensor.to(device)` matches `model.to(device)`.
3. **`CUDA out of memory`**
   - *Cause:* Batch size or feature map size exceeds GPU VRAM.
   - *Fix:* Reduce batch size ($64 \to 32$), enable `torch.cuda.empty_cache()`, or execute inference inside `with torch.inference_mode():`.
