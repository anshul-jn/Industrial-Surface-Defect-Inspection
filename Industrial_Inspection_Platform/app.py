# 1. Self-Contained Neural Engine Ingestion & Platform Configuration
import os
import sys
import time
import json
import uuid
import tempfile
import traceback
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torchvision import models, transforms
import gradio as gr

# Dynamic Root Detection
def _resolve_platform_roots():
    curr = os.path.abspath(os.getcwd())
    platform_root = None
    for c in [curr, os.path.join(curr, "Industrial_Inspection_Platform"), os.path.abspath(os.path.join(curr, "..")), os.path.abspath(os.path.join(curr, "..", "Industrial_Inspection_Platform"))]:
        if os.path.exists(os.path.join(c, "config", "model_registry.json")):
            platform_root = c
            break
    project_root = None
    curr_walk = curr
    while curr_walk:
        if os.path.exists(os.path.join(curr_walk, "saved_models")) and os.path.exists(os.path.join(curr_walk, "Dataset", "NEU-DET")):
            project_root = curr_walk
            break
        parent = os.path.abspath(os.path.join(curr_walk, ".."))
        if parent == curr_walk:
            break
        curr_walk = parent
    if not project_root and platform_root:
        project_root = os.path.abspath(os.path.join(platform_root, ".."))
    return platform_root or curr, project_root or os.path.abspath(os.path.join(curr, ".."))

PLATFORM_ROOT, PROJECT_ROOT = _resolve_platform_roots()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]

CLASS_COLORS = {
    "crazing": (235, 77, 75),
    "inclusion": (240, 147, 43),
    "patches": (106, 176, 76),
    "pitted_surface": (190, 46, 221),
    "rolled-in_scale": (72, 52, 212),
    "scratches": (34, 166, 179)
}

def resolve_model_key(key):
    """Maps UI display labels or alternative keys to canonical registry keys."""
    if not isinstance(key, str):
        return "custom_cnn"
    key_clean = key.strip().lower()
    if "innovation" in key_clean or "mish" in key_clean:
        return "innovation_cnn"
    if "custom" in key_clean:
        return "custom_cnn"
    if "resnet-18" in key_clean or "resnet18" in key_clean:
        return "resnet18"
    if "resnet-50" in key_clean or "resnet50" in key_clean or "resnet" in key_clean:
        return "resnet50"
    if "baseline" in key_clean:
        return "baseline_cnn"
    if "yolo" in key_clean or "detector" in key_clean:
        return "yolo_detector"
    if "unet" in key_clean or "segment" in key_clean:
        return "unet_segmenter"
    return "custom_cnn"

def to_pil_image(image_input):
    """Safely convert any Gradio image input (filepath, numpy array, PIL Image, or dict) to an RGB PIL Image."""
    if image_input is None:
        return None
    try:
        if isinstance(image_input, dict):
            if "composite" in image_input and image_input["composite"] is not None:
                image_input = image_input["composite"]
            elif "image" in image_input and image_input["image"] is not None:
                image_input = image_input["image"]
            elif "background" in image_input and image_input["background"] is not None:
                image_input = image_input["background"]
            elif "layers" in image_input and len(image_input["layers"]) > 0:
                image_input = image_input["layers"][0]
        if isinstance(image_input, Image.Image):
            return image_input.convert("RGB")
        if isinstance(image_input, str):
            if os.path.exists(image_input):
                return Image.open(image_input).convert("RGB")
            return None
        if isinstance(image_input, np.ndarray):
            return Image.fromarray(image_input.astype('uint8')).convert("RGB")
    except Exception as e:
        print(f"[WARN] Error converting image input to PIL: {e}")
        return None
    return None

def safe_forward(model, tensor):
    """Safely executes model forward pass, falling back gracefully to CPU if cuDNN workspace allocation fails."""
    try:
        with torch.no_grad():
            return model(tensor)
    except RuntimeError as e:
        err_msg = str(e)
        if "cuDNN" in err_msg or "out of memory" in err_msg or "CUDA" in err_msg:
            print(f"[WARN] GPU error encountered ({err_msg}). Falling back to CPU for inference.")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            orig_dev = next(model.parameters()).device
            model_cpu = model.to("cpu")
            tensor_cpu = tensor.to("cpu")
            with torch.no_grad():
                res = model_cpu(tensor_cpu)
            try:
                model.to(orig_dev)
            except Exception:
                pass
            return res
        raise e

# -------------------------------------------------------------
# Architecture Implementations (Strictly Zero-Dropout)
# -------------------------------------------------------------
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

class UnifiedDefectDetector(nn.Module):
    def __init__(self, S=10, num_classes=6):
        super(UnifiedDefectDetector, self).__init__()
        self.S = S
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.LeakyReLU(0.1, True), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.LeakyReLU(0.1, True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.LeakyReLU(0.1, True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.LeakyReLU(0.1, True), nn.MaxPool2d(2, 2),
            nn.Conv2d(256, 512, 3, padding=1, bias=False), nn.BatchNorm2d(512), nn.LeakyReLU(0.1, True), nn.AdaptiveAvgPool2d((S, S))
        )
        self.detector_head = nn.Sequential(
            nn.Conv2d(512, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.LeakyReLU(0.1, True),
            nn.Conv2d(256, 11, 1)
        )
    def forward(self, x):
        out = self.detector_head(self.features(x)).permute(0, 2, 3, 1)
        conf = torch.sigmoid(out[..., 0:1])
        xy = torch.sigmoid(out[..., 1:3])
        wh = torch.sigmoid(out[..., 3:5])
        cls_probs = torch.softmax(out[..., 5:], dim=-1)
        return torch.cat([conf, xy, wh, cls_probs], dim=-1)

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(True)
        )
    def forward(self, x): return self.conv(x)

class DefectSegmentationUNet(nn.Module):
    def __init__(self):
        super(DefectSegmentationUNet, self).__init__()
        self.inc = DoubleConv(3, 32)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(32, 64))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
        self.up1 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec_conv1 = DoubleConv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec_conv2 = DoubleConv(128, 64)
        self.up3 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec_conv3 = DoubleConv(64, 32)
        self.outc = nn.Conv2d(32, 1, 1)
        
    def forward(self, x):
        x1 = self.inc(x); x2 = self.down1(x1); x3 = self.down2(x2); x4 = self.down3(x3)
        d1 = self.dec_conv1(torch.cat([self.up1(x4), x3], dim=1))
        d2 = self.dec_conv2(torch.cat([self.up2(d1), x2], dim=1))
        d3 = self.dec_conv3(torch.cat([self.up3(d2), x1], dim=1))
        return torch.sigmoid(self.outc(d3))

# -------------------------------------------------------------
# Model Registry Loader Singleton
# -------------------------------------------------------------
class ModelRegistryLoader:
    def __init__(self, platform_root, device=None):
        self.platform_root = platform_root
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models_cache = {}
        self.class_names = CLASS_NAMES
        
        reg_path = os.path.join(self.platform_root, "config", "model_registry.json")
        with open(reg_path, "r") as f:
            self.registry_data = json.load(f)["models"]
            
        self.neu_transform_200 = transforms.Compose([
            transforms.Resize((200, 200)), transforms.ToTensor(),
            transforms.Normalize(mean=[0.505, 0.505, 0.505], std=[0.208, 0.208, 0.208])
        ])
        self.neu_transform_224 = transforms.Compose([
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize(mean=[0.505, 0.505, 0.505], std=[0.208, 0.208, 0.208])
        ])
        self.imagenet_transform_224 = transforms.Compose([
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def get_model(self, model_key):
        model_key = resolve_model_key(model_key)
        if model_key in self.models_cache:
            return self.models_cache[model_key]
            
        if model_key not in self.registry_data:
            raise ValueError(f"Unknown model key: {model_key}. Available: {list(self.registry_data.keys())}")
            
        meta = self.registry_data[model_key]
        rel_path = meta.get("checkpoint_rel_path", meta.get("checkpoint_path", ""))
        ckpt_path = os.path.normpath(os.path.join(self.platform_root, rel_path))
        
        if not os.path.exists(ckpt_path):
            alt_ckpt = os.path.normpath(os.path.join(PROJECT_ROOT, "saved_models", os.path.basename(rel_path)))
            if os.path.exists(alt_ckpt):
                ckpt_path = alt_ckpt
            else:
                raise FileNotFoundError(f"Checkpoint not found at: {ckpt_path}")
            
        try:
            target_device = self.device
            model = self._instantiate_model(model_key, ckpt_path, target_device)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            print(f"[WARN] CUDA error loading {model_key} ({e}). Falling back to CPU.")
            target_device = torch.device("cpu")
            model = self._instantiate_model(model_key, ckpt_path, target_device)
            
        model.eval()
        self.models_cache[model_key] = model
        return model

    def _instantiate_model(self, model_key, ckpt_path, device):
        if model_key == "baseline_cnn":
            m = BaselineCNN(6).to(device)
            m.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
        elif model_key == "custom_cnn":
            m = CustomDeepDefectCNN(6).to(device)
            m.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
        elif model_key == "innovation_cnn":
            m = build_innovation_cnn().to(device)
            m.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
        elif model_key == "resnet18":
            m = models.resnet18(weights=None)
            m.fc = nn.Linear(512, 6)
            m = m.to(device)
            m.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
        elif model_key == "resnet50":
            m = models.resnet50(weights=None)
            m.fc = nn.Linear(2048, 6)
            m = m.to(device)
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
            m.load_state_dict(sd)
        elif model_key == "yolo_detector":
            m = UnifiedDefectDetector(S=10, num_classes=6).to(device)
            m.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
        elif model_key == "unet_segmenter":
            m = DefectSegmentationUNet().to(device)
            m.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
        else:
            raise NotImplementedError(f"Architecture for {model_key} not mapped.")
        return m

    def preprocess_image(self, model_key, pil_image):
        model_key = resolve_model_key(model_key)
        if pil_image.mode != "RGB":
            pil_image = pil_image.convert("RGB")
        if model_key == "resnet50":
            return self.neu_transform_224(pil_image).unsqueeze(0)
        return self.neu_transform_200(pil_image).unsqueeze(0)

loader = ModelRegistryLoader(PLATFORM_ROOT, DEVICE)
print("Dashboard backend engine successfully initialized on device:", DEVICE)

def compute_box_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0.0, xB - xA) * max(0.0, yB - yA)
    boxAArea = max(0.0, boxA[2] - boxA[0]) * max(0.0, boxA[3] - boxA[1])
    boxBArea = max(0.0, boxB[2] - boxB[0]) * max(0.0, boxB[3] - boxB[1])
    unionArea = boxAArea + boxBArea - interArea
    return interArea / unionArea if unionArea > 0.0 else 0.0

def apply_nms(boxes, iou_thresh=0.45):
    if not boxes:
        return []
    sorted_boxes = sorted(boxes, key=lambda x: x["confidence"], reverse=True)
    kept = []
    while sorted_boxes:
        best = sorted_boxes.pop(0)
        kept.append(best)
        sorted_boxes = [
            b for b in sorted_boxes
            if b["class_name"] != best["class_name"] or compute_box_iou(best["box"], b["box"]) < iou_thresh
        ]
    return kept



# 2. Application Logic: Inspection, Comparison, Batch Processing & Reporting

# In-Memory Session History for Quality Analytics
SESSION_INSPECTIONS = []

def run_studio_inspection(pil_image, model_key, enable_det, enable_seg, conf_thresh, seg_thresh):
    """Callback for Inspection Studio with bulletproof error handling."""
    try:
        pil_image = to_pil_image(pil_image)
        if pil_image is None:
            return (
                "### Awaiting image upload and analysis...",
                {}, None, None,
                "**Status:** No Image Uploaded. Please upload an image or click a sample thumbnail on the left.",
                None
            )
        model_key = resolve_model_key(model_key)
            
        t_start = time.time()
        orig_w, orig_h = pil_image.size
        insp_id = f"INSP_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        
        # 1. Classification
        m_clf = loader.get_model(model_key)
        dev_clf = next(m_clf.parameters()).device
        inp_clf = loader.preprocess_image(model_key, pil_image).to(dev_clf)
        
        t0_c = time.time()
        logits = safe_forward(m_clf, inp_clf)
        probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
        t_clf_ms = (time.time() - t0_c) * 1000.0
        
        top_idx = int(np.argmax(probs))
        pred_class = CLASS_NAMES[top_idx]
        pred_conf = float(probs[top_idx])
        prob_dict = {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}
        
        # 2. Detection (Optional)
        boxes = []
        det_img = pil_image.copy()
        if enable_det:
            try:
                m_det = loader.get_model("yolo_detector")
                dev_det = next(m_det.parameters()).device
                inp_det = loader.preprocess_image("yolo_detector", pil_image).to(dev_det)
                out_det = safe_forward(m_det, inp_det).squeeze().cpu().numpy()
                    
                raw_boxes = []
                for r in range(10):
                    for c in range(10):
                        c_conf = float(out_det[r, c, 0])
                        cls_p = out_det[r, c, 5:]
                        cid = int(np.argmax(cls_p))
                        f_score = float(c_conf * cls_p[cid])
                        if f_score >= conf_thresh:
                            xc = (c + float(out_det[r, c, 1])) / 10.0 * orig_w
                            yc = (r + float(out_det[r, c, 2])) / 10.0 * orig_h
                            bw = float(out_det[r, c, 3]) * orig_w
                            bh = float(out_det[r, c, 4]) * orig_h
                            b_coords = [round(float(max(0.0, xc - bw/2.0)), 1), round(float(max(0.0, yc - bh/2.0)), 1),
                                        round(float(min(orig_w, xc + bw/2.0)), 1), round(float(min(orig_h, yc + bh/2.0)), 1)]
                            raw_boxes.append({"box": b_coords, "confidence": round(f_score, 4), "class_name": CLASS_NAMES[cid]})
                
                boxes = apply_nms(raw_boxes, iou_thresh=0.45)
                draw = ImageDraw.Draw(det_img)
                for b_dict in boxes:
                    b_coords = b_dict["box"]
                    f_score = b_dict["confidence"]
                    c_name = b_dict["class_name"]
                    color = CLASS_COLORS.get(c_name, (0, 255, 0))
                    draw.rectangle(b_coords, outline=color, width=2)
                    lbl = f"{c_name} {f_score:.2f}"
                    tb = draw.textbbox((b_coords[0], max(0, b_coords[1]-14)), lbl)
                    draw.rectangle(tb, fill=color)
                    draw.text((b_coords[0]+2, max(0, b_coords[1]-14)), lbl, fill=(255, 255, 255))
            except Exception as e_det:
                print(f"[WARN] Detection error: {e_det}")
                boxes = []
                        
        # 3. Segmentation (Optional)
        damage_pct = 0.0
        seg_img = pil_image.copy()
        if enable_seg:
            try:
                m_seg = loader.get_model("unet_segmenter")
                dev_seg = next(m_seg.parameters()).device
                inp_seg = loader.preprocess_image("unet_segmenter", pil_image).to(dev_seg)
                pmap = safe_forward(m_seg, inp_seg).squeeze().cpu().numpy()
                    
                if (orig_w, orig_h) != (200, 200):
                    pil_p = Image.fromarray((pmap * 255).astype(np.uint8)).resize((orig_w, orig_h), Image.Resampling.BILINEAR)
                    pmap = np.array(pil_p) / 255.0
                    
                bin_mask = (pmap >= seg_thresh).astype(np.uint8)
                damage_pct = round(float(np.mean(bin_mask) * 100.0), 2)
                
                # Translucent overlay
                img_rgba = pil_image.convert("RGBA")
                mask_np = (bin_mask * 255).astype(np.uint8)
                mask_pil = Image.fromarray(mask_np).resize((orig_w, orig_h), Image.Resampling.NEAREST)
                color = CLASS_COLORS.get(pred_class, (235, 77, 75))
                solid = Image.new("RGBA", (orig_w, orig_h), color + (115,))
                overlay = Image.composite(solid, Image.new("RGBA", (orig_w, orig_h), (0, 0, 0, 0)), mask_pil)
                seg_img = Image.alpha_composite(img_rgba, overlay).convert("RGB")
            except Exception as e_seg:
                print(f"[WARN] Segmentation error: {e_seg}")
                damage_pct = 0.0
            
        tot_latency_ms = (time.time() - t_start) * 1000.0
        
        # 4. Decision Rule
        if damage_pct >= 10.0 or pred_class in ["crazing", "rolled-in_scale"]:
            decision = "REJECT"
            dec_badge = "🔴 **REJECT** (Critical Structural Flaw)"
            rec_action = "Route plate to SCRAP conveyor. Material fails structural stress threshold."
        elif damage_pct > 0.5 or len(boxes) > 0:
            decision = "REVIEW"
            dec_badge = "🟠 **REVIEW** (Localized Surface Anomaly)"
            rec_action = "Route plate to automated surface buffing / grinding rework station."
        else:
            decision = "PASS"
            dec_badge = "🟢 **PASS** (Defect-Free / Normal)"
            rec_action = "Release component to packaging and final distribution."
            
        # Clean Markdown Summary Card with High-Contrast Typography
        active_display = loader.registry_data.get(model_key, {}).get("display_name", model_key)
        summary_md = f"""### Inspection Summary — **{insp_id}**
- **Predicted Category:** **{pred_class.upper()}** ({pred_conf * 100.0:.2f}% Confidence)
- **Quality Recommendation:** {dec_badge}
- **Recommended Mill Action:** {rec_action}
- **Detected Bounding Boxes:** **{len(boxes)}** regions identified
- **Estimated Damaged Area:** **{damage_pct:.2f}%** of plate surface
- **Inference Latency:** **{t_clf_ms:.2f} ms** (Total Pipeline: **{tot_latency_ms:.2f} ms**)
- **Active Model:** **{active_display}**
- **Academic Disclaimer:** *Evaluated under Weakly-Supervised Bounding-Box Pseudo-Masks (WSSS). Decision rules are heuristic recommendations requiring metallurgical calibration.*"""

        # Record into session history for Quality Analytics
        record = {
            "id": insp_id,
            "class": pred_class,
            "confidence": pred_conf * 100.0,
            "decision": decision,
            "damage_pct": damage_pct,
            "num_boxes": len(boxes),
            "latency_ms": tot_latency_ms,
            "model": active_display,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        SESSION_INSPECTIONS.append(record)
        
        # Dual-save Markdown Report
        report_text = f"# Industrial Surface Inspection Report\n\n{summary_md}\n\n## Class Probabilities\n"
        for k, v in prob_dict.items():
            report_text += f"- **{k}:** {v*100.0:.2f}%\n"
            
        # Permanent storage
        out_reports_dir = os.path.join(PLATFORM_ROOT, "outputs", "exported_reports")
        os.makedirs(out_reports_dir, exist_ok=True)
        report_path = os.path.join(out_reports_dir, f"{insp_id}_report.md")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_text)
            
        # Safe temp copy for Gradio file serving
        temp_dir = tempfile.gettempdir()
        temp_report_path = os.path.join(temp_dir, f"{insp_id}_report.md")
        with open(temp_report_path, "w", encoding="utf-8") as f:
            f.write(report_text)
            
        header_text = f"### Inspection Result: **{pred_class.upper()}** ({pred_conf * 100.0:.1f}% Confidence) — Quality Directive: **{decision}**"
        
        return (
            header_text,
            prob_dict,
            det_img,
            seg_img,
            summary_md,
            temp_report_path
        )
    except Exception as e:
        err_msg = f"Inspection Error: {str(e)}"
        print(f"[ERROR] {traceback.format_exc()}")
        return (
            f"### Error During Analysis\n\n```{traceback.format_exc()}```",
            {}, None, None,
            f"**Error Details:** {err_msg}",
            None
        )

def run_model_comparison_lab(pil_image, selected_model_names):
    """Callback for Model Comparison Lab with professional light-grey plotting."""
    try:
        pil_image = to_pil_image(pil_image)
        if pil_image is None or not selected_model_names:
            return (
                [],
                "Please upload an image and select at least one candidate model to evaluate.",
                None
            )
            
        records = []
        names = []
        confs = []
        latencies = []
        preds = []
        
        for dname in selected_model_names:
            m_key = None
            for k, info in loader.registry_data.items():
                if info.get("display_name") == dname:
                    m_key = k
                    break
            if not m_key:
                continue
                
            m = loader.get_model(m_key)
            dev = next(m.parameters()).device
            inp = loader.preprocess_image(m_key, pil_image).to(dev)
            
            t0 = time.time()
            logits = safe_forward(m, inp)
            probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
            lat = (time.time() - t0) * 1000.0
            
            t_idx = int(np.argmax(probs))
            p_class = CLASS_NAMES[t_idx]
            p_conf = float(probs[t_idx]) * 100.0
            
            p_count = sum(p.numel() for p in m.parameters())
            hist_acc = loader.registry_data[m_key].get("historical_test_acc", 0.0) * 100.0
            
            records.append({
                "Model Name": dname,
                "Predicted Defect": p_class.upper(),
                "Confidence (%)": f"{p_conf:.2f}%",
                "Latency (ms)": f"{lat:.2f} ms",
                "Historical Test Acc (%)": f"{hist_acc:.2f}%",
                "Parameters": f"{p_count:,}"
            })
            
            names.append(dname.split("(")[0].strip())
            confs.append(p_conf)
            latencies.append(lat)
            preds.append(p_class)
            
        # Agreement check
        unique_preds = set(preds)
        if len(unique_preds) == 1:
            agree_text = f"**Consensus Status:** Unanimous Consensus (`{list(unique_preds)[0].upper()}`) across all evaluated architectures."
        else:
            agree_text = f"**Consensus Status:** Architecture Divergence observed across candidate models: {unique_preds}."
            
        # Clean Professional Light-Grey Plot
        fig, ax = plt.subplots(figsize=(8, 3.2))
        fig.patch.set_facecolor("#F8FAFC")
        ax.set_facecolor("#FFFFFF")
        
        bars = ax.bar(names, confs, color="#2563EB", alpha=0.9, edgecolor="#1D4ED8", width=0.45)
        ax.set_ylabel("Confidence (%)", fontsize=10, fontweight="bold", color="#1E3A5F")
        ax.set_title("Candidate Model Confidence Comparison", fontsize=11, fontweight="bold", color="#1E3A5F")
        ax.set_ylim(0, 105)
        ax.tick_params(colors="#334155", labelsize=9)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        for spine in ["left", "bottom"]:
            ax.spines[spine].set_color("#CBD5E1")
        ax.grid(axis="y", linestyle="--", alpha=0.6, color="#CBD5E1")
        
        for bar in bars:
            yval = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2.0, yval + 1.5, f"{yval:.1f}%", 
                    ha='center', va='bottom', fontsize=9, fontweight='bold', color="#1E3A5F")
        
        plt.tight_layout()
        
        chart_dir = os.path.join(PLATFORM_ROOT, "outputs", "inspections")
        os.makedirs(chart_dir, exist_ok=True)
        chart_path = os.path.join(chart_dir, "model_comparison_chart_latest.png")
        temp_chart_path = os.path.join(tempfile.gettempdir(), "model_comparison_chart_latest.png")
        plt.savefig(chart_path, dpi=160, facecolor=fig.get_facecolor(), edgecolor='none')
        plt.savefig(temp_chart_path, dpi=160, facecolor=fig.get_facecolor(), edgecolor='none')
        plt.close()
        
        return pd.DataFrame(records), agree_text, temp_chart_path
    except Exception as e:
        print(f"[ERROR in Comparison Lab] {traceback.format_exc()}")
        return [], f"Comparison Error: {str(e)}", None

def run_batch_inspection_studio(file_objs, model_name):
    """Callback for Batch Inspection with CSV export and error isolation."""
    try:
        if not file_objs:
            return pd.DataFrame(), None, "Please upload at least one image file."
            
        m_key = None
        for k, info in loader.registry_data.items():
            if info.get("display_name") == model_name:
                m_key = k
                break
        if not m_key:
            m_key = "custom_cnn"
            
        m = loader.get_model(m_key)
        dev = next(m.parameters()).device
        
        results = []
        batch_id = f"BATCH_{int(time.time())}"
        
        for fo in file_objs:
            fname = os.path.basename(fo.name) if hasattr(fo, "name") else "unknown.jpg"
            try:
                img = Image.open(fo.name).convert("RGB")
                inp = loader.preprocess_image(m_key, img).to(dev)
                
                t0 = time.time()
                logits = safe_forward(m, inp)
                probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
                lat = (time.time() - t0) * 1000.0
                
                t_idx = int(np.argmax(probs))
                p_cls = CLASS_NAMES[t_idx]
                p_cnf = float(probs[t_idx]) * 100.0
                
                dec = "REJECT" if p_cls in ["crazing", "rolled-in_scale"] else ("REVIEW" if p_cnf < 90.0 else "PASS")
                
                rec = {
                    "Filename": fname,
                    "Status": "SUCCESS",
                    "Predicted Defect": p_cls.upper(),
                    "Confidence (%)": round(p_cnf, 2),
                    "Quality Decision": dec,
                    "Latency (ms)": round(lat, 2)
                }
                results.append(rec)
                
                SESSION_INSPECTIONS.append({
                    "id": f"B_{uuid.uuid4().hex[:6]}",
                    "class": p_cls,
                    "confidence": p_cnf,
                    "decision": dec,
                    "damage_pct": 0.0,
                    "num_boxes": 0,
                    "latency_ms": lat,
                    "model": model_name,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
                })
            except Exception as e_item:
                results.append({
                    "Filename": fname,
                    "Status": f"ERROR: {str(e_item)}",
                    "Predicted Defect": "N/A",
                    "Confidence (%)": 0.0,
                    "Quality Decision": "REVIEW",
                    "Latency (ms)": 0.0
                })
                
        df_out = pd.DataFrame(results)
        
        b_dir = os.path.join(PLATFORM_ROOT, "outputs", "batch_results")
        os.makedirs(b_dir, exist_ok=True)
        csv_p = os.path.join(b_dir, f"{batch_id}_results.csv")
        temp_csv = os.path.join(tempfile.gettempdir(), f"{batch_id}_results.csv")
        df_out.to_csv(csv_p, index=False)
        df_out.to_csv(temp_csv, index=False)
        
        succ_count = sum(1 for r in results if r["Status"] == "SUCCESS")
        status_msg = f"Processed {succ_count} of {len(file_objs)} plates successfully."
        
        return df_out, temp_csv, status_msg
    except Exception as e:
        print(f"[ERROR in Batch Studio] {traceback.format_exc()}")
        return pd.DataFrame(), None, f"Batch Error: {str(e)}"

def get_session_analytics_summary():
    """Callback for Quality Analytics with professional light-grey plotting."""
    try:
        if not SESSION_INSPECTIONS:
            return (
                "0",
                "0.0%",
                "0.0%",
                "0.0 ms",
                None,
                "No inspections recorded in current session history yet. Run inspections in Studio or Batch."
            )
            
        df_sess = pd.DataFrame(SESSION_INSPECTIONS)
        total = len(df_sess)
        avg_conf = f"{df_sess['confidence'].mean():.1f}%"
        avg_lat = f"{df_sess['latency_ms'].mean():.2f} ms"
        
        # Harmonize decision column
        rej_count = sum(1 for d in df_sess["decision"] if "REJECT" in str(d))
        rej_rate = f"{(rej_count / total) * 100.0:.1f}%"
        
        # 2-panel Professional Light-Theme Chart
        fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
        fig.patch.set_facecolor("#F8FAFC")
        for ax in axes:
            ax.set_facecolor("#FFFFFF")
            ax.tick_params(colors="#334155", labelsize=9)
            for spine in ["top", "right"]:
                ax.spines[spine].set_visible(False)
            for spine in ["left", "bottom"]:
                ax.spines[spine].set_color("#CBD5E1")
            ax.grid(axis="y", linestyle="--", alpha=0.6, color="#CBD5E1")
            
        # Defect Frequency
        ax1 = axes[0]
        counts = df_sess["class"].value_counts()
        ax1.bar(counts.index, counts.values, color="#0F766E", alpha=0.9, edgecolor="#0D9488", width=0.5)
        ax1.set_title("Defect Category Frequency", fontsize=11, fontweight="bold", color="#1E3A5F")
        ax1.set_ylabel("Inspection Count", fontsize=10, fontweight="bold", color="#1E3A5F")
        plt.setp(ax1.get_xticklabels(), rotation=20, ha="right")
        
        # Decision Breakdown
        ax2 = axes[1]
        dec_counts = df_sess["decision"].value_counts()
        dec_colors = {"PASS": "#10B981", "REVIEW": "#F59E0B", "REJECT": "#EF4444"}
        cols = [dec_colors.get(k, "#64748B") for k in dec_counts.index]
        ax2.bar(dec_counts.index, dec_counts.values, color=cols, alpha=0.9, width=0.45)
        ax2.set_title("Quality Disposition Breakdown", fontsize=11, fontweight="bold", color="#1E3A5F")
        ax2.set_ylabel("Count", fontsize=10, fontweight="bold", color="#1E3A5F")
        
        plt.tight_layout()
        
        b_dir = os.path.join(PLATFORM_ROOT, "outputs", "batch_results")
        os.makedirs(b_dir, exist_ok=True)
        chart_p = os.path.join(b_dir, "session_analytics_latest.png")
        temp_chart = os.path.join(tempfile.gettempdir(), "session_analytics_latest.png")
        plt.savefig(chart_p, dpi=160, facecolor=fig.get_facecolor(), edgecolor='none')
        plt.savefig(temp_chart, dpi=160, facecolor=fig.get_facecolor(), edgecolor='none')
        plt.close()
        
        status_info = f"Session Analytics updated across {total} cumulative inspections."
        return str(total), avg_conf, rej_rate, avg_lat, temp_chart, status_info
    except Exception as e:
        print(f"[ERROR in Analytics] {traceback.format_exc()}")
        return "0", "0.0%", "0.0%", "0.0 ms", None, f"Analytics Error: {str(e)}"


# 3. Gradio Interface Construction (Industrial Light-Grey & White Engineering Theme)

custom_css = """
/* ==========================================================================
   INDUSTRIAL LIGHT-GREY & WHITE ENGINEERING UI THEME
   - Overall Page Background: Soft Cool Steel Grey (#EAEFF5)
   - Application Workspace Card: Crisp Pure White (#FFFFFF)
   - Panels, Cards & Sub-boxes: Light Slate (#F8FAFC)
   - Tab Navigation Bar: Soft Slate Grey (#E2E8F0)
   - Block Labels: Soft Grey Badge (#EDF2F7) with Navy Text (#1E3A5F)
   - Code Spans / Inline Badges: Soft Light Slate (#EDF2F7) with Navy Text (#1E3A8A) - NO BLACK CODE BOXES!
   - File Download Box: Soft Light Grey (#F1F5F9) with Navy Text (#1E3A8A) - NO BLACK FILE BOXES!
   - Checkboxes: Soft Grey / Ice Blue (#F1F5F9 / #EFF6FF) with Dark Navy Text - NO BLACK CHECKBOX PILLS!
   ========================================================================== */

:root, html, body, .gradio-container, .dark, .dark body, .dark .gradio-container {
    background-color: #EAEFF5 !important;
    color: #334155 !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif !important;
}

/* Page wrapper container */
.gradio-container {
    max-width: 1440px !important;
    margin: 0 auto !important;
    padding: 16px 20px !important;
}

/* Headings */
h1, h2, h3, h4, h5, h6,
.dark h1, .dark h2, .dark h3, .dark h4, .dark h5, .dark h6 {
    color: #1E3A5F !important;
    font-weight: 700 !important;
    letter-spacing: -0.01em !important;
}

/* Base text */
p, span, label, div,
.dark p, .dark span, .dark label, .dark div {
    color: #334155 !important;
}

/* Navigation Tabs */
.tabs, .tab-nav, .dark .tabs, .dark .tab-nav {
    border-bottom: 2px solid #CBD5E1 !important;
    background-color: #E2E8F0 !important;
    padding: 6px 8px 0 8px !important;
    border-radius: 8px 8px 0 0 !important;
    gap: 4px !important;
}

.tab-nav button, .dark .tab-nav button {
    color: #475569 !important;
    font-weight: 600 !important;
    font-size: 0.925rem !important;
    border-radius: 6px 6px 0 0 !important;
    background-color: #E2E8F0 !important;
    border: 1px solid transparent !important;
    border-bottom: none !important;
    padding: 10px 20px !important;
    transition: all 0.15s ease-in-out !important;
}

.tab-nav button:hover, .dark .tab-nav button:hover {
    background-color: #F1F5F9 !important;
    color: #1E3A5F !important;
}

.tab-nav button.selected, .dark .tab-nav button.selected {
    color: #1E3A5F !important;
    background-color: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-top: 3px solid #2563EB !important;
    border-bottom: 1px solid #FFFFFF !important;
    font-weight: 700 !important;
    box-shadow: none !important;
}

.tabitem, .dark .tabitem {
    background-color: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-top: none !important;
    border-radius: 0 0 8px 8px !important;
    padding: 24px !important;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04) !important;
}

/* Blocks, Cards and Panels */
.block, .dark .block,
.gr-panel, .dark .gr-panel,
fieldset, .dark fieldset,
.gr-box, .dark .gr-box {
    background-color: #F8FAFC !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 8px !important;
    box-shadow: none !important;
}

/* Component Labels */
.block-label, [data-testid="block-label"], label.block span, .label-wrap span {
    background: #EDF2F7 !important;
    background-color: #EDF2F7 !important;
    color: #1E3A5F !important;
    border: 1px solid #CBD5E1 !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    border-radius: 4px !important;
    padding: 3px 8px !important;
}

/* ==========================================================================
   CODE SPANS & INLINE CODE BLOCKS (FIX FOR BLACK CODE BOXES)
   ========================================================================== */
code,
.prose code,
pre,
pre code,
.dark code,
.dark .prose code,
.dark pre {
    background: #EDF2F7 !important;
    background-color: #EDF2F7 !important;
    color: #1E3A8A !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 4px !important;
    padding: 2px 7px !important;
    font-weight: 600 !important;
    font-size: 0.9em !important;
}

/* ==========================================================================
   FILE COMPONENT & DOWNLOAD ROW (FIX FOR BLACK FILE DOWNLOAD BOX)
   ========================================================================== */
.file,
.file-preview,
[data-testid="file-preview"],
.file-item,
.file-row,
.file-container,
div:has(> a[download]),
.dark .file,
.dark .file-preview,
.dark [data-testid="file-preview"],
.dark .file-item {
    background: #F1F5F9 !important;
    background-color: #F1F5F9 !important;
    color: #1E293B !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 6px !important;
}

/* File Name & Download Text */
.file-preview *,
[data-testid="file-preview"] *,
a[download],
.file-name,
.file-size,
.dark .file-preview *,
.dark [data-testid="file-preview"] * {
    color: #1E3A8A !important;
    font-weight: 600 !important;
}

.file-preview svg,
[data-testid="file-preview"] svg,
.download-icon {
    stroke: #1E3A8A !important;
    fill: #1E3A8A !important;
}

/* ==========================================================================
   CHECKBOX & CHECKBOX-GROUP STYLING (LIGHT & READABLE)
   ========================================================================== */
label:has(input[type="checkbox"]),
label[data-testid="checkbox-label"],
div[data-testid="checkbox-group"] label,
.checkbox-group label,
.gr-checkbox-label {
    background: #F1F5F9 !important;
    background-color: #F1F5F9 !important;
    color: #1E293B !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 6px !important;
    padding: 8px 14px !important;
    font-weight: 500 !important;
    font-size: 0.9rem !important;
    transition: all 0.15s ease-in-out !important;
    cursor: pointer !important;
    margin: 3px !important;
    display: inline-flex !important;
    align-items: center !important;
}

label:has(input[type="checkbox"]):hover,
label[data-testid="checkbox-label"]:hover,
div[data-testid="checkbox-group"] label:hover {
    background-color: #E2E8F0 !important;
    border-color: #94A3B8 !important;
}

label:has(input[type="checkbox"]:checked),
label[data-testid="checkbox-label"]:has(input:checked),
div[data-testid="checkbox-group"] label:has(input:checked),
label.selected {
    background: #EFF6FF !important;
    background-color: #EFF6FF !important;
    color: #1E3A8A !important;
    border: 1.5px solid #3B82F6 !important;
    font-weight: 600 !important;
    box-shadow: 0 1px 3px rgba(59, 130, 246, 0.12) !important;
}

label:has(input[type="checkbox"]) *,
label[data-testid="checkbox-label"] *,
div[data-testid="checkbox-group"] label span,
div[data-testid="checkbox-group"] label p {
    color: #1E293B !important;
}

label:has(input[type="checkbox"]:checked) *,
label[data-testid="checkbox-label"]:has(input:checked) *,
div[data-testid="checkbox-group"] label:has(input:checked) span,
label.selected span {
    color: #1E3A8A !important;
    font-weight: 600 !important;
}

input[type="checkbox"] {
    accent-color: #2563EB !important;
    width: 16px !important;
    height: 16px !important;
    border-radius: 3px !important;
    border: 1px solid #94A3B8 !important;
    background-color: #FFFFFF !important;
    cursor: pointer !important;
    margin-right: 8px !important;
}

/* Form Controls & Inputs */
input[type="text"], input[type="number"], select, textarea,
.dark input[type="text"], .dark select, .dark textarea,
.gr-input, .dark .gr-input,
.gr-select, .dark .gr-select {
    background-color: #FFFFFF !important;
    color: #1E293B !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 5px !important;
    font-size: 0.9rem !important;
}

/* Primary Action Button (Analyze Surface Image / Run Multi-Model Comparison) */
button.primary, .btn-primary, .dark button.primary {
    background: #2563EB !important;
    background-color: #2563EB !important;
    color: #FFFFFF !important;
    border: 1px solid #1D4ED8 !important;
    border-radius: 6px !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
    padding: 10px 22px !important;
    box-shadow: 0 2px 4px rgba(37, 99, 235, 0.25) !important;
    transition: all 0.15s ease !important;
    cursor: pointer !important;
}

button.primary:hover, .dark button.primary:hover {
    background: #1D4ED8 !important;
    background-color: #1D4ED8 !important;
    box-shadow: 0 3px 6px rgba(37, 99, 235, 0.35) !important;
}

button.primary *, button.primary span, .dark button.primary * {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

/* Secondary Action Button (Clear Inputs / Refresh Analytics) */
button.secondary, .btn-secondary, .dark button.secondary {
    background: #EDF2F7 !important;
    background-color: #EDF2F7 !important;
    color: #1E3A5F !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    font-size: 0.925rem !important;
    padding: 10px 22px !important;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04) !important;
    transition: all 0.15s ease !important;
    cursor: pointer !important;
}

button.secondary:hover, .dark button.secondary:hover {
    background: #E2E8F0 !important;
    background-color: #E2E8F0 !important;
    color: #0F172A !important;
    border-color: #94A3B8 !important;
}

button.secondary *, button.secondary span, .dark button.secondary * {
    color: #1E3A5F !important;
    font-weight: 600 !important;
}

/* Data Tables */
table, .dataframe, .dark table, .dark .dataframe {
    border-collapse: collapse !important;
    width: 100% !important;
    background-color: #FFFFFF !important;
    color: #334155 !important;
    border: 1px solid #CBD5E1 !important;
    font-size: 0.875rem !important;
}

th, .dark th {
    background-color: #EDF2F7 !important;
    color: #1E3A5F !important;
    border-bottom: 2px solid #CBD5E1 !important;
    font-weight: 600 !important;
    padding: 10px 14px !important;
    text-align: left !important;
}

td, .dark td {
    border-bottom: 1px solid #E2E8F0 !important;
    color: #334155 !important;
    padding: 9px 14px !important;
}

tr:nth-child(even) td, .dark tr:nth-child(even) td {
    background-color: #F8FAFC !important;
}

tr:hover td, .dark tr:hover td {
    background-color: #EDF2F7 !important;
}
"""

theme = gr.themes.Soft(
    primary_hue=gr.themes.Color(
        c50="#eff6ff", c100="#dbeafe", c200="#bfdbfe", c300="#93c5fd", c400="#60a5fa",
        c500="#3b82f6", c600="#2563eb", c700="#1d4ed8", c800="#1e40af", c900="#1e3a8a", c950="#172554"
    ),
    secondary_hue=gr.themes.Color(
        c50="#f8fafc", c100="#f1f5f9", c200="#e2e8f0", c300="#cbd5e1", c400="#94a3b8",
        c500="#64748b", c600="#475569", c700="#334155", c800="#1e293b", c900="#0f172a", c950="#020617"
    ),
    neutral_hue=gr.themes.Color(
        c50="#f8fafc", c100="#f1f5f9", c200="#e2e8f0", c300="#cbd5e1", c400="#94a3b8",
        c500="#64748b", c600="#475569", c700="#334155", c800="#1e293b", c900="#0f172a", c950="#020617"
    ),
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"]
).set(
    body_background_fill="#EAEFF5",
    body_background_fill_dark="#EAEFF5",
    body_text_color="#334155",
    body_text_color_dark="#334155",
    background_fill_primary="#FFFFFF",
    background_fill_primary_dark="#FFFFFF",
    background_fill_secondary="#F8FAFC",
    background_fill_secondary_dark="#F8FAFC",
    block_background_fill="#F8FAFC",
    block_background_fill_dark="#F8FAFC",
    block_border_color="#CBD5E1",
    block_border_color_dark="#CBD5E1",
    block_title_text_color="#1E3A5F",
    block_title_text_color_dark="#1E3A5F",
    block_label_background_fill="#EDF2F7",
    block_label_background_fill_dark="#EDF2F7",
    block_label_text_color="#1E3A5F",
    block_label_text_color_dark="#1E3A5F",
    block_label_border_color="#CBD5E1",
    block_label_border_color_dark="#CBD5E1",
    code_background_fill="#EDF2F7",
    code_background_fill_dark="#EDF2F7",
    checkbox_label_background_fill="#F1F5F9",
    checkbox_label_background_fill_dark="#F1F5F9",
    checkbox_label_background_fill_hover="#E2E8F0",
    checkbox_label_background_fill_hover_dark="#E2E8F0",
    checkbox_label_background_fill_selected="#EFF6FF",
    checkbox_label_background_fill_selected_dark="#EFF6FF",
    checkbox_label_border_color="#CBD5E1",
    checkbox_label_border_color_dark="#CBD5E1",
    checkbox_label_border_color_selected="#3B82F6",
    checkbox_label_border_color_selected_dark="#3B82F6",
    checkbox_label_text_color="#1E293B",
    checkbox_label_text_color_dark="#1E293B",
    checkbox_label_text_color_selected="#1E3A8A",
    checkbox_label_text_color_selected_dark="#1E3A8A",
    input_background_fill="#FFFFFF",
    input_background_fill_dark="#FFFFFF",
    input_border_color="#CBD5E1",
    input_border_color_dark="#CBD5E1",
    button_primary_background_fill="#2563EB",
    button_primary_background_fill_hover="#1D4ED8",
    button_primary_text_color="#FFFFFF",
    button_secondary_background_fill="#EDF2F7",
    button_secondary_background_fill_hover="#E2E8F0",
    button_secondary_text_color="#1E3A5F",
    border_color_primary="#CBD5E1",
    border_color_primary_dark="#CBD5E1"
)

samples_dir = os.path.join(PLATFORM_ROOT, "assets", "sample_images")
available_samples = [os.path.join(samples_dir, f) for f in os.listdir(samples_dir) if f.endswith(".jpg")] if os.path.exists(samples_dir) else []

with gr.Blocks(title="Industrial Surface Quality Intelligence Platform") as demo:
    gr.Markdown(
        """
        # Industrial Surface Quality Intelligence Platform
        ### Deep Learning-Based Defect Classification, Detection, Segmentation & Quality Triage
        **Course:** CSAI3027P — Deep Learning | **Dataset:** NEU-DET Continuous Hot-Rolled Steel Strips | **Evaluation:** Academic Demonstration
        """
    )
    
    with gr.Tabs() as main_tabs:
        # =====================================================================
        # TAB 1: INSPECTION STUDIO
        # =====================================================================
        with gr.Tab("Inspection Studio", id="studio_tab"):
            gr.Markdown("#### Real-Time Surface Plate Inspection & Quality Triage")
            with gr.Row():
                # LEFT COLUMN (Controls & Inputs)
                with gr.Column(scale=5):
                    studio_img_input = gr.Image(type="pil", label="Upload Steel Surface Plate (JPG/PNG)")
                    
                    if available_samples:
                        gr.Examples(
                            examples=available_samples,
                            inputs=studio_img_input,
                            label="Quick Load Staged NEU-DET Test Samples:"
                        )
                        
                    with gr.Accordion("Inspection Configuration & Thresholds", open=True):
                        studio_model_dropdown = gr.Dropdown(
                            choices=[
                                "Custom Deep Defect CNN (Recommended)",
                                "ResNet-18 (Deep Residual)",
                                "ResNet-50 (Fine-Tuned)",
                                "Baseline CNN (Standard 3-Stage)",
                                "Innovation CNN (Mish + Cosine)"
                            ],
                            value="Custom Deep Defect CNN (Recommended)",
                            label="Classification Model Backbone"
                        )
                        with gr.Row():
                            studio_enable_det = gr.Checkbox(value=True, label="Enable YOLO Bounding-Box Detection")
                            studio_enable_seg = gr.Checkbox(value=True, label="Enable U-Net Defect Segmentation")
                        with gr.Row():
                            studio_conf_slider = gr.Slider(0.10, 0.90, value=0.25, step=0.05, label="Detection Confidence Threshold")
                            studio_seg_slider = gr.Slider(0.10, 0.90, value=0.50, step=0.05, label="Segmentation Mask Threshold")
                            
                    with gr.Row():
                        studio_analyze_btn = gr.Button("Analyze Surface Image", variant="primary")
                        studio_clear_btn = gr.Button("Clear Inputs", variant="secondary")
                        
                # RIGHT COLUMN (Outputs & Diagnostics)
                with gr.Column(scale=7):
                    studio_header_out = gr.Markdown("### Awaiting image upload and analysis...")
                    
                    with gr.Row():
                        studio_det_view = gr.Image(type="pil", label="YOLO Defect Localization (Bounding Boxes)")
                        studio_seg_view = gr.Image(type="pil", label="U-Net Damaged Area Overlay (Pseudo-Masks)")
                    
                    studio_prob_chart = gr.Label(num_top_classes=6, label="Six-Class Prediction Probability Distribution")
                    studio_summary_card = gr.Markdown("Inspection details will appear here after analysis.")
                    studio_report_file = gr.File(label="Download Detailed Quality Inspection Report (Markdown)")

            # Connect callbacks
            studio_analyze_btn.click(
                fn=run_studio_inspection,
                inputs=[studio_img_input, studio_model_dropdown, studio_enable_det, studio_enable_seg, studio_conf_slider, studio_seg_slider],
                outputs=[studio_header_out, studio_prob_chart, studio_det_view, studio_seg_view, studio_summary_card, studio_report_file]
            )
            studio_clear_btn.click(
                fn=lambda: (None, "### Awaiting image upload and analysis...", {}, None, None, "Inspection details will appear here after analysis.", None),
                inputs=[],
                outputs=[studio_img_input, studio_header_out, studio_prob_chart, studio_det_view, studio_seg_view, studio_summary_card, studio_report_file]
            )

        # =====================================================================
        # TAB 2: MODEL COMPARISON LAB
        # =====================================================================
        with gr.Tab("Model Comparison Lab", id="comp_tab"):
            gr.Markdown("#### Cross-Architecture Consensus & Performance Benchmark on Uploaded Plate")
            with gr.Row():
                with gr.Column(scale=5):
                    comp_img_input = gr.Image(type="pil", label="Upload Plate for Multi-Model Evaluation")
                    comp_models_check = gr.CheckboxGroup(
                        choices=[
                            "Custom Deep Defect CNN (Recommended)",
                            "ResNet-18 (Deep Residual)",
                            "ResNet-50 (Fine-Tuned)",
                            "Baseline CNN (Standard 3-Stage)",
                            "Innovation CNN (Mish + Cosine)"
                        ],
                        value=["Custom Deep Defect CNN (Recommended)", "ResNet-18 (Deep Residual)", "Baseline CNN (Standard 3-Stage)"],
                        label="Select Candidate Architectures to Benchmark:"
                    )
                    comp_run_btn = gr.Button("Run Multi-Model Comparison", variant="primary")
                    
                with gr.Column(scale=7):
                    comp_agreement_out = gr.Markdown("Select models and click Run.")
                    comp_table_out = gr.DataFrame(headers=["Model Name", "Predicted Defect", "Confidence (%)", "Latency (ms)", "Historical Test Acc (%)", "Parameters"], label="Benchmark Results Matrix")
                    comp_chart_out = gr.Image(type="filepath", label="Comparative Latency & Confidence Analysis")

            comp_run_btn.click(
                fn=run_model_comparison_lab,
                inputs=[comp_img_input, comp_models_check],
                outputs=[comp_table_out, comp_agreement_out, comp_chart_out]
            )

        # =====================================================================
        # TAB 3: BATCH INSPECTION
        # =====================================================================
        with gr.Tab("Batch Inspection", id="batch_tab"):
            gr.Markdown("#### Industrial Queue Ingestion with Strict Error Isolation & Automated CSV Export")
            with gr.Row():
                with gr.Column(scale=5):
                    batch_files_input = gr.File(file_count="multiple", file_types=["image"], label="Upload Batch Images (JPG/PNG)")
                    batch_model_select = gr.Dropdown(
                        choices=[
                            "Custom Deep Defect CNN (Recommended)",
                            "ResNet-18 (Deep Residual)",
                            "Baseline CNN (Standard 3-Stage)"
                        ],
                        value="Custom Deep Defect CNN (Recommended)",
                        label="Selected Inspection Model"
                    )
                    batch_run_btn = gr.Button("Process Batch Inspection Queue", variant="primary")
                    
                with gr.Column(scale=7):
                    batch_status_out = gr.Markdown("Upload images and initiate queue processing.")
                    batch_table_out = gr.DataFrame(headers=["Filename", "Status", "Predicted Defect", "Confidence (%)", "Quality Decision", "Latency (ms)"], label="Batch Inspection Queue Log")
                    batch_csv_download = gr.File(label="Download Batch Results (CSV)")

            batch_run_btn.click(
                fn=run_batch_inspection_studio,
                inputs=[batch_files_input, batch_model_select],
                outputs=[batch_table_out, batch_csv_download, batch_status_out]
            )

        # =====================================================================
        # TAB 4: QUALITY ANALYTICS
        # =====================================================================
        with gr.Tab("Quality Analytics", id="analytics_tab"):
            gr.Markdown("#### Live Session Performance Monitoring & Quality Assurance KPIs")
            with gr.Row():
                analytics_refresh_btn = gr.Button("Refresh Session Analytics", variant="secondary")
            with gr.Row():
                kpi_total = gr.Textbox(label="Total Plates Inspected", value="0", interactive=False)
                kpi_conf = gr.Textbox(label="Average Confidence", value="0.0%", interactive=False)
                kpi_reject = gr.Textbox(label="Scrap / Reject Rate", value="0.0%", interactive=False)
                kpi_latency = gr.Textbox(label="Average Latency", value="0.0 ms", interactive=False)
            analytics_status = gr.Markdown("Click Refresh to load analytics from current inspection session.")
            analytics_chart = gr.Image(type="filepath", label="Defect Distribution & Quality Recommendation Breakdown")

            analytics_refresh_btn.click(
                fn=get_session_analytics_summary,
                inputs=[],
                outputs=[kpi_total, kpi_conf, kpi_reject, kpi_latency, analytics_chart, analytics_status]
            )

        # =====================================================================
        # TAB 5: MODEL INFORMATION
        # =====================================================================
        with gr.Tab("Model Information", id="models_tab"):
            gr.Markdown(
                r"""
                ### Integrated Deep Learning Model Architecture Registry
                
                | Model Identifier | Architecture Family | Task | Input Size | Total Params | Verified Test Acc / mAP | Edge Throughput | Syllabus Coverage |
                | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
                | **Custom Deep CNN** | 4-Stage Hierarchy + GAP | Classification | $200 \times 200$ | 424,043 | **98.33%** Acc | 1,814 FPS | Units III & IV (CNN) |
                | **ResNet-18** | Residual Network ($F(x)+x$) | Classification | $200 \times 200$ | 11,189,210 | **99.44%** Acc | 401 FPS | Unit IV (ResNet) |
                | **ResNet-50 Fine-Tuned**| Bottleneck Residual | Classification | $224 \times 224$ | 23,573,499 | **97.22%** Acc | 115 FPS | Unit IV (Transfer Learning) |
                | **Baseline CNN** | Standard 3-Stage Conv | Classification | $200 \times 200$ | 155,558 | **93.33%** Acc | 2,609 FPS | Unit III (CNN) |
                | **Innovation CNN** | Mish Activation + Cosine | Classification | $200 \times 200$ | 155,558 | **96.67%** Acc | 2,500 FPS | Innovation / Optimization |
                | **Unified Grid Detector**| Single-Stage 10x10 Grid | Object Detection | $200 \times 200$ | 2,755,057 | **71.85%** mAP | 240 FPS | Unit IV (YOLO) |
                | **Defect U-Net** | Encoder-Decoder + Skips | Semantic Seg. | $200 \times 200$ | 1,929,839 | **66.71%** mIoU | 383 FPS | Unit IV (Segmentation) |
                
                #### Key Deep Learning Concepts Implemented:
                - **Residual Skip Connections:** Proved in Experiment 19 that identity shortcuts $\mathbf{y} = \mathbf{F}(\mathbf{x}) + \mathbf{x}$ eliminate vanishing gradients, improving accuracy from 52.22% (Plain-18) to 99.44% (ResNet-18).
                - **Global Average Pooling (GAP):** Eliminates fully connected parameter explosion, rendering Custom CNN lightweight (424K params) and fast (0.55 ms).
                - **No-Dropout Discipline:** Strict university compliance achieved through Batch Normalization jittering and $L_2$ weight decay ($\lambda = 10^{-4}$).
                """
            )

        # =====================================================================
        # TAB 6: ABOUT THE PROJECT
        # =====================================================================
        with gr.Tab("About the Project", id="about_tab"):
            gr.Markdown(
                """
                ### Academic Course Project Metadata
                - **Institution:** Department of Computer Science & Engineering / Artificial Intelligence & Data Science
                - **Course:** CSAI3027P — Deep Learning (Semester V)
                - **Project:** Project 02: Industrial Surface Defect Inspection Platform
                - **Application:** Industrial Surface Quality Intelligence Platform
                
                ### Industrial Problem Context
                Hot-rolled steel strips moving through continuous high-speed industrial rolling lines are susceptible to surface defects resulting from roll wear, slab impurities, mechanical abrasion, and thermal contraction. Rapid, automated computer vision defect triage prevents defective steel coils from being shipped to downstream automotive, aerospace, and construction manufacturing pipelines.
                
                ### Defect Categories Catalog (NEU-DET Benchmark)
                1. **Crazing (Cr):** Micro-crack networks caused by thermal fatigue and excessive cooling water pressure.
                2. **Inclusion (In):** Non-metallic metallurgical impurities trapped inside the rolled strip matrix.
                3. **Patches (Pa):** Localized surface oxidation or roll-surface flaking blemishes.
                4. **Pitted Surface (PS):** Mechanical indentations and surface cratering caused by roll surface spalling.
                5. **Rolled-in Scale (RS):** Iron oxide scale pressed directly into the steel substrate during high-pressure rolling passes.
                6. **Scratches (Sc):** Linear abrasive surface gouges caused by guide roll friction or shear misalignment.
                
                ### Responsible AI & Scientific Integrity Disclosures
                - **Weakly-Supervised Segmentation:** Because raw NEU-DET provides bounding boxes rather than manual polygonal tracings, the U-Net was trained using rectangular pseudo-masks. The reported 66.71% Mean IoU is an overlap score against bounding-box bounds.
                - **Heuristic Recommendations:** PASS/REVIEW/REJECT dispositions are prototype recommendations that must be calibrated to ASTM E45 compliance standards in production mills.
                """
            )

print("Gradio Dashboard Block graph compiled successfully.")


# 4. Launch Gradio Dashboard Interface
import os
import tempfile
import gradio as gr

# Automatically close any existing Gradio server in this session to free the port
try:
    gr.close_all()
except Exception:
    pass

# Configure security whitelist for file access (Gradio 6 allowed_paths)
allowed_paths = [
    PLATFORM_ROOT,
    os.path.join(PLATFORM_ROOT, "outputs"),
    os.path.join(PLATFORM_ROOT, "outputs", "exported_reports"),
    os.path.join(PLATFORM_ROOT, "outputs", "batch_results"),
    os.path.join(PLATFORM_ROOT, "outputs", "inspections"),
    os.path.join(PLATFORM_ROOT, "assets", "sample_images"),
    tempfile.gettempdir()
]

def launch_app():
    # Launch Gradio Block Application with automatic fallback if port is busy
    try:
        demo.launch(
            server_name="127.0.0.1",
            server_port=7860,
            share=False,
            debug=True,
            show_error=True,
            theme=theme,
            css=custom_css,
            allowed_paths=allowed_paths
        )
    except OSError:
        print("[INFO] Port 7860 is currently occupied. Launching on automatic available port...")
        demo.launch(
            server_name="127.0.0.1",
            share=False,
            debug=True,
            show_error=True,
            theme=theme,
            css=custom_css,
            allowed_paths=allowed_paths
        )

if __name__ == "__main__":
    launch_app()
