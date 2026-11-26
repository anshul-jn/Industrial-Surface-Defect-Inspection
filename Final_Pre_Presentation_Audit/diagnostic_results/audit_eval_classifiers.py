import os
import json
import torch
import numpy as np
import pandas as pd
from PIL import Image
from torchvision import models, transforms
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
import torch.nn as nn

# Manifest
df = pd.read_csv('documentation/data_split_manifest.csv')
test_df = df[df['split'] == 'test']
print(f"Test samples: {len(test_df)}")

CLASS_NAMES = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches']

# Transforms
neu_transform_200 = transforms.Compose([
    transforms.Resize((200, 200)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.505, 0.505, 0.505], std=[0.208, 0.208, 0.208])
])
imagenet_transform_224 = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Model definitions
class BaselineCNN(nn.Module):
    def __init__(self, num_classes=6):
        super(BaselineCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2, 2)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.fc1 = nn.Linear(64 * 4 * 4, 128)
        self.relu_fc = nn.ReLU()
        self.fc2 = nn.Linear(128, num_classes)
    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.pool3(self.relu3(self.conv3(x)))
        x = self.adaptive_pool(x)
        x = torch.flatten(x, 1)
        x = self.relu_fc(self.fc1(x))
        return self.fc2(x)

class CustomDeepDefectCNN(nn.Module):
    def __init__(self, num_classes=6):
        super(CustomDeepDefectCNN, self).__init__()
        self.block1 = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(True), nn.MaxPool2d(2, 2))
        self.block2 = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(True), nn.MaxPool2d(2, 2))
        self.block3 = nn.Sequential(nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(True), nn.MaxPool2d(2, 2))
        self.block4 = nn.Sequential(nn.Conv2d(128, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(True), nn.MaxPool2d(2, 2))
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(True), nn.Linear(128, num_classes))
    def forward(self, x):
        x = self.block4(self.block3(self.block2(self.block1(x))))
        x = torch.flatten(self.gap(x), 1)
        return self.classifier(x)

def build_innovation_cnn():
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(True), nn.MaxPool2d(2, 2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(True), nn.MaxPool2d(2, 2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(True), nn.MaxPool2d(2, 2),
        nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
        nn.Linear(64 * 4 * 4, 128), nn.ReLU(True), nn.Linear(128, 6)
    )

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

models_dict = {}

# 1. Baseline
m1 = BaselineCNN(6).to(device)
m1.load_state_dict(torch.load('saved_models/baseline_cnn.pth', map_location=device))
models_dict['Baseline CNN'] = (m1, neu_transform_200)

# 2. Custom CNN
m2 = CustomDeepDefectCNN(6).to(device)
m2.load_state_dict(torch.load('saved_models/custom_cnn.pth', map_location=device))
models_dict['Custom CNN'] = (m2, neu_transform_200)

# 3. ResNet-18
m3 = models.resnet18(weights=None)
m3.fc = nn.Linear(512, 6)
m3.to(device)
m3.load_state_dict(torch.load('saved_models/resnet_neu.pth', map_location=device))
models_dict['ResNet-18'] = (m3, neu_transform_200)

# 4. ResNet-50
m4 = models.resnet50(weights=None)
m4.fc = nn.Linear(2048, 6)
m4.to(device)
ckpt50 = torch.load('saved_models/resnet50_finetuned.pth', map_location=device)
sd50 = ckpt50['model_state_dict'] if 'model_state_dict' in ckpt50 else ckpt50
m4.load_state_dict(sd50)
models_dict['ResNet-50 (Fine-Tuned)'] = (m4, imagenet_transform_224)

# 5. Innovation CNN
m5 = build_innovation_cnn().to(device)
m5.load_state_dict(torch.load('saved_models/best_innovation_model.pth', map_location=device))
models_dict['Innovation CNN'] = (m5, neu_transform_200)

targets = test_df['label'].values

print("\n" + "="*85)
header = f"{'Model':<25} | {'Accuracy':<10} | {'Macro Prec':<10} | {'Macro Rec':<10} | {'Macro F1':<10} | {'Correct/180':<12}"
print(header)
print("="*85)

results_summary = []

for name, (m, tf) in models_dict.items():
    m.eval()
    preds = []
    with torch.no_grad():
        for _, row in test_df.iterrows():
            img = Image.open(row['image_path']).convert('RGB')
            inp = tf(img).unsqueeze(0).to(device)
            out = m(inp)
            preds.append(int(torch.argmax(out, dim=1).item()))
    preds = np.array(preds)
    acc = accuracy_score(targets, preds)
    p, r, f1, _ = precision_recall_fscore_support(targets, preds, average='macro', zero_division=0)
    correct = int(np.sum(preds == targets))
    
    line = f"{name:<25} | {acc*100:>8.2f}% | {p*100:>8.2f}% | {r*100:>8.2f}% | {f1*100:>8.2f}% | {correct:>3d} / 180"
    print(line)
    
    cm = confusion_matrix(targets, preds)
    
    results_summary.append({
        "model": name,
        "test_accuracy": float(acc),
        "macro_precision": float(p),
        "macro_recall": float(r),
        "macro_f1": float(f1),
        "correct": correct,
        "total": len(targets),
        "confusion_matrix": cm.tolist()
    })

print("="*85)

# Save JSON results
with open('Final_Pre_Presentation_Audit/diagnostic_results/verified_classifier_test_metrics.json', 'w') as f:
    json.dump(results_summary, f, indent=4)

print("Saved verified test metrics to Final_Pre_Presentation_Audit/diagnostic_results/verified_classifier_test_metrics.json")
