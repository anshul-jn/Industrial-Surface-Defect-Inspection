import os
import json

def apply_fixes_to_03():
    path = "Industrial_Inspection_Platform/notebooks/03_Inspection_Engine.ipynb"
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    # Cell 1: ModelRegistryLoader
    c1 = "".join(nb["cells"][1]["source"])
    old_c1_sub = '        self.imagenet_transform_224 = transforms.Compose([\n            transforms.Resize((224, 224)), transforms.ToTensor(),\n            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])\n        ])'
    new_c1_sub = '        self.neu_transform_224 = transforms.Compose([\n            transforms.Resize((224, 224)), transforms.ToTensor(),\n            transforms.Normalize(mean=[0.505, 0.505, 0.505], std=[0.208, 0.208, 0.208])\n        ])\n        self.imagenet_transform_224 = transforms.Compose([\n            transforms.Resize((224, 224)), transforms.ToTensor(),\n            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])\n        ])'
    
    old_pre = 'return self.imagenet_transform_224(pil_image).unsqueeze(0) if model_key == "resnet50" else self.neu_transform_200(pil_image).unsqueeze(0)'
    new_pre = 'return self.neu_transform_224(pil_image).unsqueeze(0) if model_key == "resnet50" else self.neu_transform_200(pil_image).unsqueeze(0)'
    
    if old_c1_sub in c1 and old_pre in c1:
        c1 = c1.replace(old_c1_sub, new_c1_sub).replace(old_pre, new_pre)
        nb["cells"][1]["source"] = [line + "\n" for line in c1.split("\n")[:-1]] + [c1.split("\n")[-1]]
        print("[03] Updated Cell 1: ResNet-50 NEU normalization applied.")
    else:
        print("[03] Cell 1 targets not found!")

    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)

def apply_fixes_to_06():
    path = "Industrial_Inspection_Platform/notebooks/06_Gradio_Inspection_Dashboard.ipynb"
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    # Cell 1: ModelRegistryLoader
    c1 = "".join(nb["cells"][1]["source"])
    old_c1_sub = '        self.imagenet_transform_224 = transforms.Compose([\n            transforms.Resize((224, 224)), transforms.ToTensor(),\n            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])\n        ])'
    new_c1_sub = '        self.neu_transform_224 = transforms.Compose([\n            transforms.Resize((224, 224)), transforms.ToTensor(),\n            transforms.Normalize(mean=[0.505, 0.505, 0.505], std=[0.208, 0.208, 0.208])\n        ])\n        self.imagenet_transform_224 = transforms.Compose([\n            transforms.Resize((224, 224)), transforms.ToTensor(),\n            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])\n        ])'
    
    old_pre = 'return self.imagenet_transform_224(pil_image).unsqueeze(0) if model_key == "resnet50" else self.neu_transform_200(pil_image).unsqueeze(0)'
    new_pre = 'return self.neu_transform_224(pil_image).unsqueeze(0) if model_key == "resnet50" else self.neu_transform_200(pil_image).unsqueeze(0)'
    
    if old_c1_sub in c1 and old_pre in c1:
        c1 = c1.replace(old_c1_sub, new_c1_sub).replace(old_pre, new_pre)
        nb["cells"][1]["source"] = [line + "\n" for line in c1.split("\n")[:-1]] + [c1.split("\n")[-1]]
        print("[06] Updated Cell 1: ResNet-50 NEU normalization applied.")
    else:
        print("[06] Cell 1 targets not found!")

    # Cell 2: Gradio detection loop with NMS
    c2 = "".join(nb["cells"][2]["source"])
    old_c2_det = '''        draw = ImageDraw.Draw(det_img)
        for r in range(10):
            for c in range(10):
                c_conf = out_det[r, c, 0]
                if c_conf >= conf_thresh:
                    xc = (c + out_det[r, c, 1]) / 10.0 * orig_w
                    yc = (r + out_det[r, c, 2]) / 10.0 * orig_h
                    bw = out_det[r, c, 3] * orig_w
                    bh = out_det[r, c, 4] * orig_h
                    cls_p = out_det[r, c, 5:]
                    cid = int(np.argmax(cls_p))
                    f_score = float(c_conf * cls_p[cid])
                    b_coords = [max(0, xc - bw/2), max(0, yc - bh/2), min(orig_w, xc + bw/2), min(orig_h, yc + bh/2)]
                    boxes.append({"box": b_coords, "conf": f_score, "class": CLASS_NAMES[cid]})
                    color = CLASS_COLORS.get(CLASS_NAMES[cid], (0, 255, 0))
                    draw.rectangle(b_coords, outline=color, width=2)
                    lbl = f"{CLASS_NAMES[cid]} {f_score:.2f}"
                    tb = draw.textbbox((b_coords[0], max(0, b_coords[1]-14)), lbl)
                    draw.rectangle(tb, fill=color)
                    draw.text((b_coords[0]+2, max(0, b_coords[1]-14)), lbl, fill=(255, 255, 255))'''

    new_c2_det = '''        raw_boxes = []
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
            draw.text((b_coords[0]+2, max(0, b_coords[1]-14)), lbl, fill=(255, 255, 255))'''

    if old_c2_det in c2:
        c2 = c2.replace(old_c2_det, new_c2_det)
        nb["cells"][2]["source"] = [line + "\n" for line in c2.split("\n")[:-1]] + [c2.split("\n")[-1]]
        print("[06] Updated Cell 2: Gradio detection loop equipped with NMS.")
    else:
        print("[06] Cell 2 Gradio detection loop target not found!")

    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)

if __name__ == "__main__":
    apply_fixes_to_03()
    apply_fixes_to_06()
    print("Done!")
