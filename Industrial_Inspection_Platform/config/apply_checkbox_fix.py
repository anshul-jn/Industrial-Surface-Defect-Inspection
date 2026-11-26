import os
import json

NB_PATH = r"F:\Sem_5\Deep learning Project\Industrial_Inspection_Platform\notebooks\06_Gradio_Inspection_Dashboard.ipynb"
APP_PATH = r"F:\Sem_5\Deep learning Project\Industrial_Inspection_Platform\app.py"

with open(NB_PATH, "r", encoding="utf-8") as f:
    nb = json.load(f)

c1_src = "".join(nb["cells"][1]["source"])
c2_src = "".join(nb["cells"][2]["source"])

c3_src = """# 3. Gradio Interface Construction (Industrial Light-Grey & White Engineering Theme)

custom_css = \"\"\"
/* ==========================================================================
   INDUSTRIAL LIGHT-GREY & WHITE ENGINEERING UI THEME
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

/* Accordions */
.accordion, .dark .accordion {
    background-color: #F8FAFC !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 6px !important;
}

/* ==========================================================================
   CHECKBOX & CHECKBOX-GROUP STYLING (FIX FOR DARK & BLUE BOXES)
   ========================================================================== */

/* Unchecked Checkbox Box/Pill */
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

/* Checked (Selected) Checkbox Box/Pill */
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

/* Force Text Inside Checkbox to be Clean, Dark & High Contrast */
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

/* The actual small square checkmark box */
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
\"\"\"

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
        \"\"\"
        # Industrial Surface Quality Intelligence Platform
        ### Deep Learning-Based Defect Classification, Detection, Segmentation & Quality Triage
        **Course:** CSAI3027P — Deep Learning | **Dataset:** NEU-DET Continuous Hot-Rolled Steel Strips | **Evaluation:** Academic Demonstration
        \"\"\"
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
                r\"\"\"
                ### Integrated Deep Learning Model Architecture Registry
                
                | Model Identifier | Architecture Family | Task | Input Size | Total Params | Verified Test Acc / mAP | Edge Throughput | Syllabus Coverage |
                | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
                | **Custom Deep CNN** | 4-Stage Hierarchy + GAP | Classification | $200 \\times 200$ | 424,043 | **98.33%** Acc | 1,814 FPS | Units III & IV (CNN) |
                | **ResNet-18** | Residual Network ($F(x)+x$) | Classification | $200 \\times 200$ | 11,189,210 | **99.44%** Acc | 401 FPS | Unit IV (ResNet) |
                | **ResNet-50 Fine-Tuned**| Bottleneck Residual | Classification | $224 \\times 224$ | 23,573,499 | **97.22%** Acc | 115 FPS | Unit IV (Transfer Learning) |
                | **Baseline CNN** | Standard 3-Stage Conv | Classification | $200 \\times 200$ | 155,558 | **93.33%** Acc | 2,609 FPS | Unit III (CNN) |
                | **Innovation CNN** | Mish Activation + Cosine | Classification | $200 \\times 200$ | 155,558 | **96.67%** Acc | 2,500 FPS | Innovation / Optimization |
                | **Unified Grid Detector**| Single-Stage 10x10 Grid | Object Detection | $200 \\times 200$ | 2,755,057 | **71.85%** mAP | 240 FPS | Unit IV (YOLO) |
                | **Defect U-Net** | Encoder-Decoder + Skips | Semantic Seg. | $200 \\times 200$ | 1,929,839 | **66.71%** mIoU | 383 FPS | Unit IV (Segmentation) |
                
                #### Key Deep Learning Concepts Implemented:
                - **Residual Skip Connections:** Proved in Experiment 19 that identity shortcuts $\\mathbf{y} = \\mathbf{F}(\\mathbf{x}) + \\mathbf{x}$ eliminate vanishing gradients, improving accuracy from 52.22% (Plain-18) to 99.44% (ResNet-18).
                - **Global Average Pooling (GAP):** Eliminates fully connected parameter explosion, rendering Custom CNN lightweight (424K params) and fast (0.55 ms).
                - **No-Dropout Discipline:** Strict university compliance achieved through Batch Normalization jittering and $L_2$ weight decay ($\\lambda = 10^{-4}$).
                \"\"\"
            )

        # =====================================================================
        # TAB 6: ABOUT THE PROJECT
        # =====================================================================
        with gr.Tab("About the Project", id="about_tab"):
            gr.Markdown(
                \"\"\"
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
                \"\"\"
            )

print("Gradio Dashboard Block graph compiled successfully.")
"""

c4_src = """# 4. Launch Gradio Dashboard Interface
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
"""

# Update notebook cells
nb["cells"][2]["source"] = [l + "\n" for l in c2_src.split("\n")[:-1]] + [c2_src.split("\n")[-1]]
nb["cells"][3]["source"] = [l + "\n" for l in c3_src.split("\n")[:-1]] + [c3_src.split("\n")[-1]]
nb["cells"][4]["source"] = [l + "\n" for l in c4_src.split("\n")[:-1]] + [c4_src.split("\n")[-1]]

with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("Updated 06_Gradio_Inspection_Dashboard.ipynb cleanly.")

with open(APP_PATH, "w", encoding="utf-8") as f:
    f.write(c1_src + "\n\n" + c2_src + "\n\n" + c3_src + "\n\n" + c4_src)

print("Updated app.py cleanly.")
