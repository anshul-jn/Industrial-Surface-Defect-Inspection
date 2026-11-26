# 2. Application Logic: Inspection, Comparison, Batch Processing & Reporting

# In-Memory Session History for Quality Analytics
SESSION_INSPECTIONS = []

def run_studio_inspection(pil_image, model_key, enable_det, enable_seg, conf_thresh, seg_thresh):
    """Callback for Inspection Studio with bulletproof error handling."""
    try:
        pil_image = to_pil_image(pil_image)
        if pil_image is None:
            return (
                "⚠️ Please upload or select a surface image first.",
                {}, None, None,
                "**Status:** No Image Uploaded. Please upload an image or click a sample thumbnail below.",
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
            
        # Markdown Summary Card
        active_display = loader.registry_data.get(model_key, {}).get("display_name", model_key)
        summary_md = f"""### Inspection Summary — `{insp_id}`
- **Predicted Category:** `{pred_class.upper()}` ({pred_conf * 100.0:.2f}% Confidence)
- **Quality Recommendation:** {dec_badge}
- **Recommended Mill Action:** {rec_action}
- **Detected Bounding Boxes:** `{len(boxes)}` regions identified
- **Estimated Damaged Area:** `{damage_pct:.2f}%` of plate surface
- **Inference Latency:** `{t_clf_ms:.2f} ms` (Total Pipeline: `{tot_latency_ms:.2f} ms`)
- **Active Model:** `{active_display}`
- **Academic Disclaimer:** *Evaluated under Weakly-Supervised Bounding-Box Pseudo-Masks (WSSS). Decision rules are heuristic recommendations requiring metallurgical calibration.*"""

        # Record into session history for Quality Analytics
        record = {
            "id": insp_id,
            "class": pred_class,
            "confidence": round(pred_conf * 100.0, 2),
            "decision": decision,
            "grade": dec_badge,
            "damage_pct": damage_pct,
            "boxes": len(boxes),
            "latency_ms": round(tot_latency_ms, 2),
            "timestamp": time.strftime("%H:%M:%S")
        }
        SESSION_INSPECTIONS.append(record)
        
        # Dual-save Markdown Report: both to outputs directory and to system temp (100% Gradio cache safe)
        report_text = f"# Industrial Surface Inspection Report\n\n{summary_md}\n\n## Class Probabilities\n"
        for k, v in prob_dict.items():
            report_text += f"- **{k}:** {v*100.0:.2f}%\n"
            
        # Permanent storage
        rep_dir = os.path.join(PLATFORM_ROOT, "outputs", "exported_reports")
        os.makedirs(rep_dir, exist_ok=True)
        rep_path = os.path.join(rep_dir, f"{insp_id}_report.md")
        with open(rep_path, "w", encoding="utf-8") as f:
            f.write(report_text)
            
        # Safe temp copy for Gradio file serving
        temp_rep_path = os.path.join(tempfile.gettempdir(), f"{insp_id}_report.md")
        with open(temp_rep_path, "w", encoding="utf-8") as f:
            f.write(report_text)
                
        header_status = f"✅ Prediction: **{pred_class.upper()}** ({pred_conf*100.0:.1f}%) | Latency: **{tot_latency_ms:.1f} ms**"
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        return (
            header_status,
            prob_dict,
            det_img if enable_det else None,
            seg_img if enable_seg else None,
            summary_md,
            temp_rep_path
        )
    except Exception as e:
        traceback.print_exc()
        err_msg = f"❌ **Inspection Error:** `{str(e)}`"
        return (
            err_msg,
            {},
            None,
            None,
            f"### Error During Analysis\n\n```\n{traceback.format_exc()}\n```",
            None
        )

def run_model_comparison_lab(pil_image, selected_models):
    """Callback for Model Comparison Lab with error resilience."""
    try:
        pil_image = to_pil_image(pil_image)
        if pil_image is None:
            return pd.DataFrame(), "⚠️ Please upload an image first.", None
        if not selected_models:
            return pd.DataFrame(), "⚠️ Please select at least two models to compare.", None
            
        records = []
        classes_predicted = []
        
        for raw_key in selected_models:
            key = resolve_model_key(raw_key)
            meta = loader.registry_data.get(key, {"display_name": key, "total_parameters": 0})
            m = loader.get_model(key)
            dev = next(m.parameters()).device
            inp = loader.preprocess_image(key, pil_image).to(dev)
            
            t0 = time.time()
            logits = safe_forward(m, inp)
            probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
            lat = (time.time() - t0) * 1000.0
            
            top_idx = int(np.argmax(probs))
            pred_cls = CLASS_NAMES[top_idx]
            conf = float(probs[top_idx])
            classes_predicted.append(pred_cls)
            
            records.append({
                "Model Name": meta["display_name"],
                "Predicted Defect": pred_cls,
                "Confidence (%)": round(conf * 100.0, 2),
                "Latency (ms)": round(lat, 2),
                "Historical Test Acc (%)": meta.get("historical_test_accuracy", 0.0),
                "Historical F1": meta.get("historical_macro_f1", 0.0),
                "Parameters": f"{meta['total_parameters']:,}"
            })
            
        df = pd.DataFrame(records)
        
        # Agreement
        unique_preds = list(set(classes_predicted))
        if len(unique_preds) == 1:
            agreement_text = f"✅ **UNANIMOUS CONSENSUS:** All {len(df)} models agree on **'{unique_preds[0].upper()}'**."
        else:
            counts = {c: classes_predicted.count(c) for c in unique_preds}
            agreement_text = f"⚠️ **MODEL DISAGREEMENT:** Predictions split across {counts}. Manual metallurgical inspection recommended."
            
        # Chart
        fig, ax = plt.subplots(figsize=(8, 3.5))
        names = [r["Model Name"].split("(")[0].strip() for r in records]
        confs = [r["Confidence (%)"] for r in records]
        bars = ax.bar(names, confs, color="#00ADB5", alpha=0.85)
        ax.set_ylim(0, 110)
        ax.set_ylabel("Confidence (%)", fontweight="bold")
        ax.set_title("Prediction Confidence Comparison Across Architectures", fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for b in bars:
            ax.text(b.get_x() + b.get_width()/2.0, b.get_height() + 2, f"{b.get_height():.1f}%", ha="center", fontsize=9, fontweight="bold")
        plt.tight_layout()
        
        # Save both to local outputs and to temp directory
        chart_dir = os.path.join(PLATFORM_ROOT, "outputs", "inspections")
        os.makedirs(chart_dir, exist_ok=True)
        chart_path = os.path.join(chart_dir, "comp_lab_chart_tmp.png")
        plt.savefig(chart_path, dpi=160)
        
        temp_chart_path = os.path.join(tempfile.gettempdir(), f"comp_lab_{int(time.time())}.png")
        plt.savefig(temp_chart_path, dpi=160)
        plt.close()
        
        return df, agreement_text, temp_chart_path
    except Exception as e:
        traceback.print_exc()
        return pd.DataFrame(), f"❌ Comparison failed: {str(e)}", None

def run_batch_inspection_studio(file_list, model_choice):
    """Callback for Batch Inspection with tempfile delivery."""
    try:
        if not file_list:
            return pd.DataFrame(), None, "⚠️ Please upload at least one image file."
            
        model_choice = resolve_model_key(model_choice)
        records = []
        batch_id = f"BATCH_{int(time.time())}"
        m = loader.get_model(model_choice)
        dev = next(m.parameters()).device
        
        for idx, file_obj in enumerate(file_list, start=1):
            fpath = file_obj.name if hasattr(file_obj, "name") else str(file_obj)
            fname = os.path.basename(fpath)
            try:
                pil_img = Image.open(fpath).convert("RGB")
                inp = loader.preprocess_image(model_choice, pil_img).to(dev)
                t0 = time.time()
                logits = safe_forward(m, inp)
                probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
                lat = (time.time() - t0) * 1000.0
                
                top_i = int(np.argmax(probs))
                pred_cls = CLASS_NAMES[top_i]
                conf = float(probs[top_i])
                decision = "REJECT" if pred_cls in ["crazing", "rolled-in_scale"] else ("REVIEW" if conf < 0.80 else "PASS")
                
                records.append({
                    "Filename": fname,
                    "Status": "SUCCESS",
                    "Predicted Defect": pred_cls,
                    "Confidence (%)": round(conf * 100.0, 2),
                    "Quality Decision": decision,
                    "Latency (ms)": round(lat, 2)
                })
                # Record in session history
                SESSION_INSPECTIONS.append({
                    "id": f"{batch_id}_{idx}",
                    "class": pred_cls,
                    "confidence": round(conf * 100.0, 2),
                    "decision": decision,
                    "grade": decision,
                    "damage_pct": 5.0,
                    "boxes": 1,
                    "latency_ms": round(lat, 2),
                    "timestamp": time.strftime("%H:%M:%S")
                })
            except Exception as e:
                records.append({
                    "Filename": fname,
                    "Status": f"FAILED: {e}",
                    "Predicted Defect": "N/A",
                    "Confidence (%)": 0.0,
                    "Quality Decision": "ERROR",
                    "Latency (ms)": 0.0
                })
                
        df = pd.DataFrame(records)
        
        # Save both to outputs and tempdir
        out_dir = os.path.join(PLATFORM_ROOT, "outputs", "batch_results")
        os.makedirs(out_dir, exist_ok=True)
        csv_path = os.path.join(out_dir, f"{batch_id}_results.csv")
        df.to_csv(csv_path, index=False)
        
        temp_csv = os.path.join(tempfile.gettempdir(), f"{batch_id}_results.csv")
        df.to_csv(temp_csv, index=False)
        
        status_text = f"✅ Batch processing complete: **{len(records)}** images processed ({len(df[df['Status'] == 'SUCCESS'])} successful)."
        return df, temp_csv, status_text
    except Exception as e:
        traceback.print_exc()
        return pd.DataFrame(), None, f"❌ Batch inspection failed: {str(e)}"

def get_session_analytics_summary():
    """Generates Quality Analytics charts and KPIs from in-memory session history."""
    try:
        if not SESSION_INSPECTIONS:
            return (
                "0", "0.0%", "0.0%", "0.0 ms",
                None,
                "ℹ️ No surface inspections recorded in this session yet. Upload images in Inspection Studio or Batch Inspection to populate analytics."
            )
            
        df = pd.DataFrame(SESSION_INSPECTIONS)
        total = len(df)
        avg_conf = float(df["confidence"].mean())
        avg_lat = float(df["latency_ms"].mean())
        
        # Harmonize decision column
        if "decision" not in df.columns:
            df["decision"] = df.get("grade", "REVIEW").apply(lambda x: "REJECT" if "REJECT" in str(x) else ("PASS" if "PASS" in str(x) else "REVIEW"))
            
        reject_pct = (len(df[df["decision"] == "REJECT"]) / total) * 100.0
        
        # 2-panel Chart
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        
        # Defect Frequency
        ax1 = axes[0]
        counts = df["class"].value_counts()
        ax1.bar(counts.index, counts.values, color="#00ADB5", alpha=0.85)
        ax1.set_title("Defect Category Distribution (Current Session)", fontweight="bold")
        ax1.set_ylabel("Inspection Count", fontweight="bold")
        ax1.grid(axis="y", linestyle="--", alpha=0.4)
        for i, v in enumerate(counts.values):
            ax1.text(i, v + 0.1, str(v), ha="center", fontweight="bold")
            
        # Decision Breakdown
        ax2 = axes[1]
        dec_counts = df["decision"].value_counts()
        dec_colors = {"PASS": "#2ECC71", "REVIEW": "#F0932B", "REJECT": "#EB4D4B"}
        cols = [dec_colors.get(k, "#95A5A6") for k in dec_counts.index]
        ax2.pie(dec_counts.values, labels=dec_counts.index, colors=cols, autopct="%1.1f%%", startangle=140,
                textprops={"fontsize": 10, "fontweight": "bold"})
        ax2.set_title("Quality Disposition Breakdown", fontweight="bold")
        
        plt.tight_layout()
        chart_dir = os.path.join(PLATFORM_ROOT, "outputs", "batch_results")
        os.makedirs(chart_dir, exist_ok=True)
        chart_p = os.path.join(chart_dir, "session_analytics_latest.png")
        plt.savefig(chart_p, dpi=160)
        
        temp_chart = os.path.join(tempfile.gettempdir(), f"session_analytics_{int(time.time())}.png")
        plt.savefig(temp_chart, dpi=160)
        plt.close()
        
        return (
            f"{total}",
            f"{avg_conf:.1f}%",
            f"{reject_pct:.1f}%",
            f"{avg_lat:.1f} ms",
            temp_chart,
            f"Active Session Data: **{total}** plates evaluated."
        )
    except Exception as e:
        traceback.print_exc()
        return "0", "0.0%", "0.0%", "0.0 ms", None, f"❌ Analytics failed: {str(e)}"

print("All Gradio callbacks compiled successfully.")

