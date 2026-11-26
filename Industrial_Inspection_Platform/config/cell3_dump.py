# 3. Gradio Interface Construction (Dark Industrial Theme)
custom_css = """
body, .gradio-container {
    background-color: #1A1A24 !important;
    color: #EEEEEE !important;
    font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
}
.tabitem {
    background-color: #222831 !important;
    border-radius: 8px;
    padding: 16px;
}
.metric-box {
    background: linear-gradient(135deg, #222831 0%, #393E46 100%);
    border-left: 4px solid #00ADB5;
    padding: 12px;
    border-radius: 6px;
    margin-bottom: 8px;
}
"""

theme = gr.themes.Monochrome(
    primary_hue="cyan",
    secondary_hue="slate",
    neutral_hue="slate"
)

samples_dir = os.path.join(PLATFORM_ROOT, "assets", "sample_images")
available_samples = [os.path.join(samples_dir, f) for f in os.listdir(samples_dir) if f.endswith(".jpg")] if os.path.exists(samples_dir) else []

with gr.Blocks(title="Industrial Surface Quality Intelligence Platform", css=custom_css, theme=theme) as demo:
    gr.Markdown(
        """
        # 🏭 INDUSTRIAL SURFACE QUALITY INTELLIGENCE PLATFORM
        ### Deep Learning-Based Defect Classification, Detection, Segmentation and Quality Assessment
        **Academic Project:** Course CSAI3027P (Deep Learning) | **Dataset:** NEU-DET Continuous Hot-Rolled Steel Strips
        """
    )
    
    with gr.Tabs() as main_tabs:
        # =====================================================================
        # TAB 1: INSPECTION STUDIO
        # =====================================================================
        with gr.Tab("🔍 Inspection Studio", id="studio_tab"):
            gr.Markdown("#### Real-Time Single Surface Plate Inspection & Multi-Modal Defect Triage")
            with gr.Row():
                with gr.Column(scale=4):
                    studio_img_input = gr.Image(type="pil", label="Upload Steel Surface Plate (JPG/PNG)")
                    
                    if available_samples:
                        gr.Examples(
                            examples=available_samples,
                            inputs=studio_img_input,
                            label="Quick Load Staged NEU-DET Test Samples:"
                        )
                        
                    with gr.Accordion("⚙️ Inspection Hyperparameters & Model Configuration", open=True):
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
                        studio_analyze_btn = gr.Button("⚡ Analyze Surface Image", variant="primary")
                        studio_clear_btn = gr.Button("🔄 Clear Inputs", variant="secondary")
                        
                with gr.Column(scale=6):
                    studio_header_out = gr.Markdown("### 🕒 Awaiting image upload and analysis...")
                    with gr.Row():
                        studio_prob_chart = gr.Label(num_top_classes=6, label="Six-Class Prediction Probability Distribution")
                    with gr.Row():
                        studio_det_view = gr.Image(type="pil", label="YOLO Defect Localization (Bounding Boxes)")
                        studio_seg_view = gr.Image(type="pil", label="U-Net Damaged Area Overlay (Pseudo-Masks)")
                    studio_summary_card = gr.Markdown("Inspection details will appear here after analysis.")
                    studio_report_file = gr.File(label="📥 Download Detailed Quality Inspection Report (Markdown)")

            # Connect callbacks
            studio_analyze_btn.click(
                fn=run_studio_inspection,
                inputs=[studio_img_input, studio_model_dropdown, studio_enable_det, studio_enable_seg, studio_conf_slider, studio_seg_slider],
                outputs=[studio_header_out, studio_prob_chart, studio_det_view, studio_seg_view, studio_summary_card, studio_report_file]
            )
            studio_clear_btn.click(
                fn=lambda: (None, "### 🕒 Awaiting image upload and analysis...", {}, None, None, "Inspection details will appear here.", None),
                inputs=[],
                outputs=[studio_img_input, studio_header_out, studio_prob_chart, studio_det_view, studio_seg_view, studio_summary_card, studio_report_file]
            )

        # =====================================================================
        # TAB 2: MODEL COMPARISON LAB
        # =====================================================================
        with gr.Tab("🧪 Model Comparison Lab", id="comp_tab"):
            gr.Markdown("#### Cross-Architecture Consensus & Performance Benchmark on Uploaded Plate")
            with gr.Row():
                with gr.Column(scale=4):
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
                    comp_run_btn = gr.Button("🔬 Run Multi-Model Comparison", variant="primary")
                    
                with gr.Column(scale=6):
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
        with gr.Tab("📦 Batch Inspection", id="batch_tab"):
            gr.Markdown("#### Industrial Queue Ingestion with Strict Error Isolation & Automated CSV Export")
            with gr.Row():
                with gr.Column(scale=4):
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
                    batch_run_btn = gr.Button("🚀 Process Batch Inspection Queue", variant="primary")
                    
                with gr.Column(scale=6):
                    batch_status_out = gr.Markdown("Upload images and initiate queue processing.")
                    batch_table_out = gr.DataFrame(headers=["Filename", "Status", "Predicted Defect", "Confidence (%)", "Quality Decision", "Latency (ms)"], label="Batch Inspection Queue Log")
                    batch_csv_download = gr.File(label="📥 Download Batch Results (CSV)")

            batch_run_btn.click(
                fn=run_batch_inspection_studio,
                inputs=[batch_files_input, batch_model_select],
                outputs=[batch_table_out, batch_csv_download, batch_status_out]
            )

        # =====================================================================
        # TAB 4: QUALITY ANALYTICS
        # =====================================================================
        with gr.Tab("📊 Quality Analytics", id="analytics_tab"):
            gr.Markdown("#### Live Session Performance Monitoring & Quality Assurance KPIs")
            with gr.Row():
                analytics_refresh_btn = gr.Button("🔄 Refresh Session Analytics", variant="secondary")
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
        with gr.Tab("ℹ️ Model Information", id="models_tab"):
            gr.Markdown(
                """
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
                """
            )

        # =====================================================================
        # TAB 6: ABOUT THE PROJECT
        # =====================================================================
        with gr.Tab("📖 About the Project", id="about_tab"):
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