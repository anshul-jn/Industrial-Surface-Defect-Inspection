import os
import pptx
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

def build_concise_deck():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # Required Clean Light Color Palette
    C_WHITE = RGBColor(255, 255, 255)         # Main background #FFFFFF
    C_BG_CARD = RGBColor(248, 250, 252)       # Alternate card background #F8FAFC
    C_NAVY = RGBColor(30, 58, 95)             # Primary headings #1E3A5F
    C_CHARCOAL = RGBColor(51, 65, 85)         # Body text #334155
    C_MUTED = RGBColor(100, 116, 139)         # Subtitles / captions #64748B
    C_TEAL = RGBColor(15, 118, 110)           # Muted teal accent #0F766E
    C_SOFT_BLUE = RGBColor(219, 234, 254)     # Secondary accent fill #DBEAFE
    C_BLUE_BORDER = RGBColor(147, 197, 253)   # Soft blue border #93C5FD
    C_BORDER = RGBColor(226, 232, 240)        # Dividers / card borders #E2E8F0
    C_GREEN = RGBColor(16, 185, 129)          # Positive highlight #10B981

    PROJECT_ROOT = r"F:\Sem_5\Deep learning Project"
    OUT_DIR = os.path.join(PROJECT_ROOT, "Final_Presentation_Concise")
    os.makedirs(OUT_DIR, exist_ok=True)

    def set_slide_bg(slide):
        bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
        bg.fill.solid()
        bg.fill.fore_color.rgb = C_WHITE
        bg.line.fill.background()
        return bg

    def add_header(slide, category_tag, title_text, subtitle_text):
        tag_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.4), Inches(11.7), Inches(0.3))
        tf_tag = tag_box.text_frame
        tf_tag.word_wrap = True
        tf_tag.margin_left = tf_tag.margin_top = tf_tag.margin_right = tf_tag.margin_bottom = 0
        p_tag = tf_tag.paragraphs[0]
        p_tag.text = category_tag.upper()
        p_tag.font.name = "Calibri"
        p_tag.font.size = Pt(11)
        p_tag.font.bold = True
        p_tag.font.color.rgb = C_TEAL

        title_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.68), Inches(11.7), Inches(0.55))
        tf_t = title_box.text_frame
        tf_t.word_wrap = True
        tf_t.margin_left = tf_t.margin_top = tf_t.margin_right = tf_t.margin_bottom = 0
        p_t = tf_t.paragraphs[0]
        p_t.text = title_text
        p_t.font.name = "Calibri"
        p_t.font.size = Pt(28)
        p_t.font.bold = True
        p_t.font.color.rgb = C_NAVY

        sub_box = slide.shapes.add_textbox(Inches(0.8), Inches(1.25), Inches(11.7), Inches(0.35))
        tf_s = sub_box.text_frame
        tf_s.word_wrap = True
        tf_s.margin_left = tf_s.margin_top = tf_s.margin_right = tf_s.margin_bottom = 0
        p_s = tf_s.paragraphs[0]
        p_s.text = subtitle_text
        p_s.font.name = "Calibri"
        p_s.font.size = Pt(14)
        p_s.font.color.rgb = C_MUTED

        line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.65), Inches(11.733), Inches(0.015))
        line.fill.solid()
        line.fill.fore_color.rgb = C_BORDER
        line.line.fill.background()

    def add_footer(slide, slide_num):
        footer_box = slide.shapes.add_textbox(Inches(0.8), Inches(7.05), Inches(11.733), Inches(0.3))
        tf = footer_box.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        p.text = f"CSAI3027P Deep Learning  |  Industrial Surface Quality Intelligence Platform  |  Slide {slide_num} of 7"
        p.font.name = "Calibri"
        p.font.size = Pt(10)
        p.font.color.rgb = C_MUTED

    def create_card(slide, left, top, width, height, title=None, fill_color=C_BG_CARD, border_color=C_BORDER):
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        card.fill.solid()
        card.fill.fore_color.rgb = fill_color
        card.line.color.rgb = border_color
        card.line.width = Pt(1)

        if title:
            tb = slide.shapes.add_textbox(left + Inches(0.18), top + Inches(0.12), width - Inches(0.36), Inches(0.32))
            tf = tb.text_frame
            tf.word_wrap = True
            tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
            p = tf.paragraphs[0]
            p.text = title
            p.font.name = "Calibri"
            p.font.size = Pt(14)
            p.font.bold = True
            p.font.color.rgb = C_NAVY
        return card

    # =========================================================================
    # SLIDE 1: PROJECT INTRODUCTION (40s)
    # =========================================================================
    s1 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s1)
    add_header(s1, "CSAI3027P Deep Learning  |  Manufacturing Quality",
               "Industrial Surface Defect Inspection Platform",
               "Deep Learning for Automated Steel Surface Inspection")
    add_footer(s1, 1)

    # Left Column: Problem, Objective, Solution
    # Card 1: Problem
    create_card(s1, Inches(0.8), Inches(1.85), Inches(7.0), Inches(1.22), "The Problem: Manual Inspection")
    tb1 = s1.shapes.add_textbox(Inches(1.0), Inches(2.22), Inches(6.6), Inches(0.78))
    tf1 = tb1.text_frame; tf1.word_wrap = True
    p1 = tf1.paragraphs[0]
    p1.text = "• Manual surface inspection in steel rolling is slow, subjective, and prone to fatigue.\n• Micro-defects like crazing and rolled-in scale cause severe downstream failures."
    p1.font.name = "Calibri"; p1.font.size = Pt(13); p1.font.color.rgb = C_CHARCOAL

    # Card 2: Objective
    create_card(s1, Inches(0.8), Inches(3.2), Inches(7.0), Inches(1.35), "The Objective: Automated Quality Triage")
    tb2 = s1.shapes.add_textbox(Inches(1.0), Inches(3.57), Inches(6.6), Inches(0.9))
    tf2 = tb2.text_frame; tf2.word_wrap = True
    p2 = tf2.paragraphs[0]
    p2.text = "• Automatically identify, localize, and segment surface defects using Deep Learning.\n• Deliver reliable real-time quality grades (Pass, Review, Reject) for mill workflows."
    p2.font.name = "Calibri"; p2.font.size = Pt(13); p2.font.color.rgb = C_CHARCOAL

    # Card 3: Solution Flow
    create_card(s1, Inches(0.8), Inches(4.68), Inches(7.0), Inches(2.12), "The Solution: End-to-End Deep Learning Platform")
    tb3 = s1.shapes.add_textbox(Inches(1.0), Inches(5.05), Inches(6.6), Inches(0.55))
    tf3 = tb3.text_frame; tf3.word_wrap = True
    p3 = tf3.paragraphs[0]
    p3.text = "A multi-task PyTorch framework combining classification, detection, and segmentation."
    p3.font.name = "Calibri"; p3.font.size = Pt(13.5); p3.font.color.rgb = C_CHARCOAL

    step_y = Inches(5.72)
    steps = [
        ("1. Steel Plate Image", Inches(1.0), Inches(1.8)),
        ("2. Deep Learning Engine", Inches(3.2), Inches(2.2)),
        ("3. Inspection Decision", Inches(5.8), Inches(1.8))
    ]
    for stitle, sx, sw in steps:
        spill = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, sx, step_y, sw, Inches(0.72))
        spill.fill.solid(); spill.fill.fore_color.rgb = C_SOFT_BLUE
        spill.line.color.rgb = C_BLUE_BORDER
        stf = spill.text_frame; stf.word_wrap = True; stf.margin_top = Inches(0.12)
        sp = stf.paragraphs[0]; sp.text = stitle; sp.alignment = PP_ALIGN.CENTER
        sp.font.name = "Calibri"; sp.font.size = Pt(12); sp.font.bold = True; sp.font.color.rgb = C_NAVY

    arrow1 = s1.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(2.85), step_y + Inches(0.24), Inches(0.3), Inches(0.2))
    arrow1.fill.solid(); arrow1.fill.fore_color.rgb = C_TEAL; arrow1.line.fill.background()
    arrow2 = s1.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(5.45), step_y + Inches(0.24), Inches(0.3), Inches(0.2))
    arrow2.fill.solid(); arrow2.fill.fore_color.rgb = C_TEAL; arrow2.line.fill.background()

    # Right Column: Actual Defect Image Card
    create_card(s1, Inches(8.1), Inches(1.85), Inches(4.433), Inches(4.95), "Inspection Subject (NEU-DET Sample)")
    sample_img_path = os.path.join(PROJECT_ROOT, "Industrial_Inspection_Platform", "assets", "sample_images", "sample_patches.jpg")
    if os.path.exists(sample_img_path):
        s1.shapes.add_picture(sample_img_path, Inches(8.35), Inches(2.35), width=Inches(3.933), height=Inches(3.4))

    tb_cap = s1.shapes.add_textbox(Inches(8.35), Inches(5.85), Inches(3.933), Inches(0.85))
    tf_cap = tb_cap.text_frame; tf_cap.word_wrap = True
    p_cap = tf_cap.paragraphs[0]
    p_cap.text = "Hot-Rolled Steel Strip Plate (Patches)\nResolution: 200 × 200 pixels | Material: Industrial Steel"
    p_cap.font.name = "Calibri"; p_cap.font.size = Pt(12); p_cap.font.color.rgb = C_MUTED

    s1.notes_slide.notes_text_frame.text = (
        "SLIDE 1 SPEAKER SCRIPT (Duration: ~40 seconds)\n\n"
        "Good morning, respected professor and evaluation panel. Today, I am presenting my Deep Learning "
        "project: the Industrial Surface Defect Inspection Platform for automated manufacturing quality.\n\n"
        "In continuous hot-rolled steel manufacturing, manual visual inspection is slow, subjective, and highly "
        "fatiguing for operators on the floor. Microscopic defects like crazing, scratches, and rolled-in scale "
        "can severely compromise structural integrity if shipped to automotive or construction clients.\n\n"
        "Our objective was to build an automated, deep learning-based quality intelligence system. Given a steel surface "
        "image, the system performs multi-task triage: classifying the defect type, locating damaged areas, and "
        "outputting a definitive engineering quality disposition: Pass, Review, or Reject."
    )

    # =========================================================================
    # SLIDE 2: DATASET AND PREPROCESSING (55s)
    # =========================================================================
    s2 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s2)
    add_header(s2, "Data Foundation & Pipeline",
               "Dataset and Preprocessing",
               "Northeastern University (NEU) Surface Defect Database & Curation")
    add_footer(s2, 2)

    # Top Row: 3 KPI Metric Cards
    kpis = [
        ("1,800", "Total Surface Images", "300 images per category (200 × 200)"),
        ("6 Classes", "Defect Categories", "Crazing, Inclusion, Patches, Pitted, Scale, Scratches"),
        ("80 / 10 / 10", "Split Partition", "1,440 Train  •  180 Validation  •  180 Test")
    ]
    k_width = Inches(3.75)
    for idx, (val, title_m, sub_m) in enumerate(kpis):
        kx = Inches(0.8 + idx * 3.99)
        k_card = s2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, kx, Inches(1.85), k_width, Inches(1.15))
        k_card.fill.solid(); k_card.fill.fore_color.rgb = C_BG_CARD
        k_card.line.color.rgb = C_BORDER; k_card.line.width = Pt(1)
        tf_k = k_card.text_frame; tf_k.word_wrap = True
        tf_k.margin_left = Inches(0.18); tf_k.margin_top = Inches(0.12)
        p_val = tf_k.paragraphs[0]; p_val.text = val
        p_val.font.name = "Calibri"; p_val.font.size = Pt(22); p_val.font.bold = True; p_val.font.color.rgb = C_TEAL
        p_t = tf_k.add_paragraph(); p_t.text = title_m
        p_t.font.name = "Calibri"; p_t.font.size = Pt(13); p_t.font.bold = True; p_t.font.color.rgb = C_NAVY
        p_s = tf_k.add_paragraph(); p_s.text = sub_m
        p_s.font.name = "Calibri"; p_s.font.size = Pt(11); p_s.font.color.rgb = C_MUTED

    # Bottom Left: 6 Dataset Images with Labels in a clean 3x2 grid
    create_card(s2, Inches(0.8), Inches(3.2), Inches(7.5), Inches(3.6), "Six Verified Surface Defect Classes")
    defect_classes = [
        ("Crazing", "sample_crazing.jpg"),
        ("Inclusion", "sample_inclusion.jpg"),
        ("Patches", "sample_patches.jpg"),
        ("Pitted Surface", "sample_pitted_surface.jpg"),
        ("Rolled-in Scale", "sample_rolled-in_scale.jpg"),
        ("Scratches", "sample_scratches.jpg")
    ]
    grid_start_x = Inches(1.05)
    grid_start_y = Inches(3.68)
    cell_w = Inches(2.1)
    cell_h = Inches(1.1)
    
    for i, (cname, fname) in enumerate(defect_classes):
        row = i // 3
        col = i % 3
        img_x = grid_start_x + col * Inches(2.35)
        img_y = grid_start_y + row * Inches(1.5)
        
        fpath = os.path.join(PROJECT_ROOT, "Industrial_Inspection_Platform", "assets", "sample_images", fname)
        if os.path.exists(fpath):
            s2.shapes.add_picture(fpath, img_x, img_y, width=cell_w, height=cell_h)
            
        tb_l = s2.shapes.add_textbox(img_x, img_y + cell_h, cell_w, Inches(0.3))
        tf_l = tb_l.text_frame; tf_l.word_wrap = True
        tf_l.margin_left = tf_l.margin_top = tf_l.margin_right = tf_l.margin_bottom = 0
        p_l = tf_l.paragraphs[0]; p_l.text = f"{i+1}. {cname}"; p_l.alignment = PP_ALIGN.CENTER
        p_l.font.name = "Calibri"; p_l.font.size = Pt(11); p_l.font.bold = True; p_l.font.color.rgb = C_NAVY

    # Bottom Right: Preprocessing & Split Visual (Clean, no formula clutter)
    create_card(s2, Inches(8.55), Inches(3.2), Inches(3.983), Inches(3.6), "Preprocessing Pipeline")
    tb_prep = s2.shapes.add_textbox(Inches(8.75), Inches(3.6), Inches(3.583), Inches(1.2))
    tf_prep = tb_prep.text_frame; tf_prep.word_wrap = True
    tf_prep.margin_left = tf_prep.margin_top = tf_prep.margin_right = tf_prep.margin_bottom = 0
    p_prep1 = tf_prep.paragraphs[0]
    p_prep1.text = "• Normalization: Zero-mean, unit-variance per-channel scaling."
    p_prep1.font.name = "Calibri"; p_prep1.font.size = Pt(12); p_prep1.font.color.rgb = C_CHARCOAL
    p_prep2 = tf_prep.add_paragraph()
    p_prep2.text = "• Augmentation: Random horizontal & vertical flips for generalization."
    p_prep2.font.name = "Calibri"; p_prep2.font.size = Pt(12); p_prep2.font.color.rgb = C_CHARCOAL
    p_prep3 = tf_prep.add_paragraph()
    p_prep3.text = "• Data Splitting: Class-stratified leakage-safe 80/10/10 partition."
    p_prep3.font.name = "Calibri"; p_prep3.font.size = Pt(12); p_prep3.font.color.rgb = C_CHARCOAL

    split_chart_path = os.path.join(OUT_DIR, "slide2_dataset_split.png")
    if os.path.exists(split_chart_path):
        s2.shapes.add_picture(split_chart_path, Inches(9.2), Inches(4.95), width=Inches(2.7), height=Inches(1.75))

    s2.notes_slide.notes_text_frame.text = (
        "SLIDE 2 SPEAKER SCRIPT (Duration: ~55 seconds)\n\n"
        "Turning to our experimental data foundation: we utilize the benchmark NEU Surface Defect Database "
        "(NEU-DET) published by Northeastern University. The dataset comprises 1,800 grayscale steel strip images "
        "equally distributed across six defect classes: Crazing, Inclusion, Patches, Pitted Surface, Rolled-in Scale, "
        "and Scratches—with exactly 300 images per class at 200 by 200 resolution.\n\n"
        "To ensure rigorous evaluation without data leakage, we partitioned the data into an 80% training set (1,440 images), "
        "a 10% validation set (180 images), and a strictly held-out 10% test set (180 images) using class-stratified sampling.\n\n"
        "Our preprocessing pipeline performs three essential steps: per-channel normalization to zero mean and unit variance, "
        "lightweight augmentation during training with horizontal and vertical flips, and tensor resizing. Notice that "
        "certain defects like crazing and rolled-in scale exhibit subtle low-contrast boundaries, which motivates our choice "
        "of deep convolutional feature extractors."
    )

    # =========================================================================
    # SLIDE 3: SYSTEM ARCHITECTURE (75s)
    # =========================================================================
    s3 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s3)
    add_header(s3, "System Design & Methodology",
               "Proposed System Architecture",
               "Unified Multi-Task Pipeline: Classification, Detection, and Segmentation")
    add_footer(s3, 3)

    create_card(s3, Inches(0.8), Inches(1.85), Inches(11.733), Inches(4.95), "Multi-Task Inspection Workflow")

    # Flowchart Blocks:
    # 1. Input Image Box
    b_input = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.1), Inches(3.2), Inches(2.2), Inches(1.8))
    b_input.fill.solid(); b_input.fill.fore_color.rgb = C_SOFT_BLUE
    b_input.line.color.rgb = C_BLUE_BORDER; b_input.line.width = Pt(1.5)
    tf_in = b_input.text_frame; tf_in.word_wrap = True; tf_in.margin_top = Inches(0.2)
    p_in1 = tf_in.paragraphs[0]; p_in1.text = "Input Plate"; p_in1.alignment = PP_ALIGN.CENTER
    p_in1.font.name = "Calibri"; p_in1.font.size = Pt(16); p_in1.font.bold = True; p_in1.font.color.rgb = C_NAVY
    p_in2 = tf_in.add_paragraph(); p_in2.text = "200 × 200 Raw Image\n+ Normalization"
    p_in2.alignment = PP_ALIGN.CENTER; p_in2.font.name = "Calibri"; p_in2.font.size = Pt(12); p_in2.font.color.rgb = C_CHARCOAL

    a_in = s3.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(3.4), Inches(3.9), Inches(0.55), Inches(0.3))
    a_in.fill.solid(); a_in.fill.fore_color.rgb = C_TEAL; a_in.line.fill.background()

    # 3 Parallel Branches Container:
    # Branch 1: Classification (Top)
    b_c1 = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(4.1), Inches(2.35), Inches(4.4), Inches(1.2))
    b_c1.fill.solid(); b_c1.fill.fore_color.rgb = C_WHITE
    b_c1.line.color.rgb = C_TEAL; b_c1.line.width = Pt(1.5)
    tf_c1 = b_c1.text_frame; tf_c1.word_wrap = True; tf_c1.margin_left = Inches(0.2); tf_c1.margin_top = Inches(0.12)
    p_c1_t = tf_c1.paragraphs[0]; p_c1_t.text = "1. Defect Classification (CNN / ResNet)"
    p_c1_t.font.name = "Calibri"; p_c1_t.font.size = Pt(14); p_c1_t.font.bold = True; p_c1_t.font.color.rgb = C_NAVY
    p_c1_d = tf_c1.add_paragraph()
    p_c1_d.text = "Output: Categorizes defect into 1 of 6 classes (e.g., Patches, 99.4%)"
    p_c1_d.font.name = "Calibri"; p_c1_d.font.size = Pt(12); p_c1_d.font.color.rgb = C_CHARCOAL

    # Branch 2: Detection (Middle)
    b_c2 = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(4.1), Inches(3.7), Inches(4.4), Inches(1.2))
    b_c2.fill.solid(); b_c2.fill.fore_color.rgb = C_WHITE
    b_c2.line.color.rgb = C_TEAL; b_c2.line.width = Pt(1.5)
    tf_c2 = b_c2.text_frame; tf_c2.word_wrap = True; tf_c2.margin_left = Inches(0.2); tf_c2.margin_top = Inches(0.12)
    p_c2_t = tf_c2.paragraphs[0]; p_c2_t.text = "2. Object Detection (YOLO-Style Detector)"
    p_c2_t.font.name = "Calibri"; p_c2_t.font.size = Pt(14); p_c2_t.font.bold = True; p_c2_t.font.color.rgb = C_NAVY
    p_c2_d = tf_c2.add_paragraph()
    p_c2_d.text = "Output: Spatial bounding boxes [x, y, w, h] surrounding defect instances"
    p_c2_d.font.name = "Calibri"; p_c2_d.font.size = Pt(12); p_c2_d.font.color.rgb = C_CHARCOAL

    # Branch 3: Segmentation (Bottom)
    b_c3 = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(4.1), Inches(5.05), Inches(4.4), Inches(1.2))
    b_c3.fill.solid(); b_c3.fill.fore_color.rgb = C_WHITE
    b_c3.line.color.rgb = C_TEAL; b_c3.line.width = Pt(1.5)
    tf_c3 = b_c3.text_frame; tf_c3.word_wrap = True; tf_c3.margin_left = Inches(0.2); tf_c3.margin_top = Inches(0.12)
    p_c3_t = tf_c3.paragraphs[0]; p_c3_t.text = "3. Defect Segmentation (U-Net Encoder-Decoder)"
    p_c3_t.font.name = "Calibri"; p_c3_t.font.size = Pt(14); p_c3_t.font.bold = True; p_c3_t.font.color.rgb = C_NAVY
    p_c3_d = tf_c3.add_paragraph()
    p_c3_d.text = "Output: Pixel-level damaged area coverage percentage (Weakly Supervised)"
    p_c3_d.font.name = "Calibri"; p_c3_d.font.size = Pt(12); p_c3_d.font.color.rgb = C_CHARCOAL

    a_out = s3.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(8.65), Inches(3.9), Inches(0.55), Inches(0.3))
    a_out.fill.solid(); a_out.fill.fore_color.rgb = C_TEAL; a_out.line.fill.background()

    # Output Box (Quality Intelligence Engine)
    b_out = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(9.35), Inches(2.7), Inches(2.9), Inches(2.9))
    b_out.fill.solid(); b_out.fill.fore_color.rgb = C_SOFT_BLUE
    b_out.line.color.rgb = C_BLUE_BORDER; b_out.line.width = Pt(1.5)
    tf_out = b_out.text_frame; tf_out.word_wrap = True; tf_out.margin_top = Inches(0.3)
    p_o1 = tf_out.paragraphs[0]; p_o1.text = "Inspection Dossier"; p_o1.alignment = PP_ALIGN.CENTER
    p_o1.font.name = "Calibri"; p_o1.font.size = Pt(16); p_o1.font.bold = True; p_o1.font.color.rgb = C_NAVY
    p_o2 = tf_out.add_paragraph(); p_o2.text = "• Quality Grade:\n  PASS / REVIEW / REJECT\n\n• Recommended Mill Action\n  (Scrap, Buff, Package)\n\n• Downloadable Report"
    p_o2.alignment = PP_ALIGN.LEFT; p_o2.font.name = "Calibri"; p_o2.font.size = Pt(12); p_o2.font.color.rgb = C_CHARCOAL

    s3.notes_slide.notes_text_frame.text = (
        "SLIDE 3 SPEAKER SCRIPT (Duration: ~75 seconds)\n\n"
        "Here we show our proposed end-to-end system architecture. Rather than relying solely on image classification, "
        "real-world manufacturing quality requires multi-modal inspection. Therefore, our pipeline branches into three "
        "complementary deep learning tasks:\n\n"
        "First, Defect Classification: Using our benchmarked CNN and ResNet backbones, this branch determines the "
        "metallurgical category of the flaw with high confidence—for instance, identifying whether a defect is a critical "
        "structural flaw like crazing or a surface-level patch.\n\n"
        "Second, Object Detection: A custom single-stage YOLO-style detector regresses bounding boxes across a 10 by 10 spatial "
        "grid to indicate exactly where and how many defect instances are distributed across the strip.\n\n"
        "Third, Semantic Segmentation: A U-Net encoder-decoder network generates a pixel-level damage heatmap, calculating the "
        "precise percentage of damaged surface area. Note that because NEU-DET only provides bounding boxes, our U-Net is trained "
        "under weak supervision using bounding-box pseudo-masks.\n\n"
        "Finally, all outputs converge into our Automated Quality Decision Engine, which maps defect severity to industrial "
        "actions: Pass for clear plates, Review for localized anomalies requiring buffing, or Reject for critical structural flaws."
    )

    # =========================================================================
    # SLIDE 4: TRAINING EXPERIMENTS AND IMPROVEMENTS (85s)
    # =========================================================================
    s4 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s4)
    add_header(s4, "Empirical Research & Ablation Studies",
               "Training Experiments and Improvements",
               "Controlled Empirical Sweeps Across Architectures, Optimizers, and Hyperparameters")
    add_footer(s4, 4)

    # Left Column: 4 Clean Experiment Group Cards
    exp_groups = [
        ("1. Model Architectures", "Evaluated Baseline 3-stage CNN, Custom 4-stage CNN with Global Average Pooling (strictly no dropout), and ResNet backbones."),
        ("2. Training Parameters", "Systematic sweeps across learning rates (1e-2 to 1e-4), optimizers (SGD, Momentum, Adam, AdamW), and loss functions."),
        ("3. Model Improvements", "Evaluated ImageNet transfer learning, residual skip connections, and data augmentation for out-of-distribution robustness."),
        ("4. Experimental Analysis", "Rigorous multi-model benchmarking, learning rate stability tests, and component ablation studies across all epochs.")
    ]
    card_y = Inches(1.85)
    for title_e, desc_e in exp_groups:
        c_e = s4.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), card_y, Inches(5.8), Inches(1.12))
        c_e.fill.solid(); c_e.fill.fore_color.rgb = C_BG_CARD
        c_e.line.color.rgb = C_BORDER; c_e.line.width = Pt(1)
        tf_e = c_e.text_frame; tf_e.word_wrap = True
        tf_e.margin_left = Inches(0.18); tf_e.margin_top = Inches(0.08)
        pe_t = tf_e.paragraphs[0]; pe_t.text = title_e
        pe_t.font.name = "Calibri"; pe_t.font.size = Pt(13); pe_t.font.bold = True; pe_t.font.color.rgb = C_NAVY
        pe_d = tf_e.add_paragraph(); pe_d.text = desc_e
        pe_d.font.name = "Calibri"; pe_d.font.size = Pt(11); pe_d.font.color.rgb = C_CHARCOAL
        card_y += Inches(1.25)

    # Right Column: Real Experimental Graph Card
    create_card(s4, Inches(6.8), Inches(1.85), Inches(5.733), Inches(4.95), "Empirical Evidence: Learning Rate & Optimizer Convergence")
    lr_plot_path = os.path.join(PROJECT_ROOT, "results", "graphs", "learning_rate_experiments_comparison.png")
    if os.path.exists(lr_plot_path):
        s4.shapes.add_picture(lr_plot_path, Inches(7.0), Inches(2.35), width=Inches(5.333), height=Inches(2.7))

    tb_obs = s4.shapes.add_textbox(Inches(7.0), Inches(5.2), Inches(5.333), Inches(1.4))
    tf_obs = tb_obs.text_frame; tf_obs.word_wrap = True
    tf_obs.margin_left = tf_obs.margin_top = tf_obs.margin_right = tf_obs.margin_bottom = 0
    p_obs_t = tf_obs.paragraphs[0]; p_obs_t.text = "Key Experimental Takeaways:"
    p_obs_t.font.name = "Calibri"; p_obs_t.font.size = Pt(13); p_obs_t.font.bold = True; p_obs_t.font.color.rgb = C_NAVY
    p_obs1 = tf_obs.add_paragraph()
    p_obs1.text = "• Learning Rate: η = 1e-3 delivered rapid, stable convergence; η = 1e-2 diverged, while η = 1e-4 converged slowly."
    p_obs1.font.name = "Calibri"; p_obs1.font.size = Pt(11); p_obs1.font.color.rgb = C_CHARCOAL
    p_obs2 = tf_obs.add_paragraph()
    p_obs2.text = "• Skip Connections: Identity connections in ResNet eliminated vanishing gradients, achieving near-perfect convergence."
    p_obs2.font.name = "Calibri"; p_obs2.font.size = Pt(11); p_obs2.font.color.rgb = C_CHARCOAL

    s4.notes_slide.notes_text_frame.text = (
        "SLIDE 4 SPEAKER SCRIPT (Duration: ~85 seconds)\n\n"
        "To establish our models, we conducted extensive, controlled empirical experiments organized into four groups:\n\n"
        "First, architectural progression: We moved from a simple 3-stage baseline CNN to a custom 4-stage CNN equipped "
        "with Batch Normalization and Global Average Pooling. Following project constraints, zero dropout was applied; "
        "instead, Batch Normalization and weight decay provided necessary regularization.\n\n"
        "Second, hyperparameter sweeps: We evaluated learning rates from 10^-2 down to 10^-4 across SGD with Momentum, Adam, "
        "and AdamW. As shown in the actual training plot on the right, a learning rate of 10^-3 with Adam achieved the fastest, "
        "most stable convergence. A high rate of 10^-2 produced volatile loss oscillations, while 10^-4 stalled prematurely.\n\n"
        "Third, architectural innovations: We investigated residual skip connections and transfer learning. In our plain vs. "
        "residual experiments, skip connections allowed gradient flow directly through identity shortcuts, preventing the "
        "vanishing gradient problem observed in deeper plain networks.\n\n"
        "Fourth, ablation analysis: Each design choice—from optimizer selection to data augmentation—was verified through controlled "
        "comparisons before final adoption."
    )

    # =========================================================================
    # SLIDE 5: MODEL PERFORMANCE AND RESULTS (75s)
    # =========================================================================
    s5 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s5)
    add_header(s5, "Quantitative Benchmark Evaluation",
               "Model Comparison and Results",
               "Classification Accuracy Evaluated on Held-Out Test Set (180 Images)")
    add_footer(s5, 5)

    # Left Column: Large Bar Chart
    create_card(s5, Inches(0.8), Inches(1.85), Inches(7.5), Inches(4.95), "Classification Accuracy Benchmark")
    acc_chart_path = os.path.join(OUT_DIR, "slide5_accuracy_chart.png")
    if os.path.exists(acc_chart_path):
        s5.shapes.add_picture(acc_chart_path, Inches(1.0), Inches(2.3), width=Inches(7.1), height=Inches(4.3))

    # Right Column: 3 Insight Cards
    # Card 1: Key Takeaway (Highlighted)
    c_res1 = s5.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(8.5), Inches(1.85), Inches(4.033), Inches(1.4))
    c_res1.fill.solid(); c_res1.fill.fore_color.rgb = C_SOFT_BLUE
    c_res1.line.color.rgb = C_BLUE_BORDER; c_res1.line.width = Pt(1.5)
    tf_r1 = c_res1.text_frame; tf_r1.word_wrap = True; tf_r1.margin_left = Inches(0.18); tf_r1.margin_top = Inches(0.12)
    pr1_t = tf_r1.paragraphs[0]; pr1_t.text = "Key Takeaway: ResNet-18 is Best"
    pr1_t.font.name = "Calibri"; pr1_t.font.size = Pt(14); pr1_t.font.bold = True; pr1_t.font.color.rgb = C_NAVY
    pr1_d = tf_r1.add_paragraph()
    pr1_d.text = "• ResNet-18 achieved the highest accuracy (99.44%) and Macro F1 (0.994).\n• Residual connections effectively preserved feature gradients."
    pr1_d.font.name = "Calibri"; pr1_d.font.size = Pt(12); pr1_d.font.color.rgb = C_CHARCOAL

    # Card 2: Custom CNN Efficiency
    c_res2 = s5.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(8.5), Inches(3.4), Inches(4.033), Inches(1.4))
    c_res2.fill.solid(); c_res2.fill.fore_color.rgb = C_BG_CARD
    c_res2.line.color.rgb = C_BORDER; c_res2.line.width = Pt(1)
    tf_r2 = c_res2.text_frame; tf_r2.word_wrap = True; tf_r2.margin_left = Inches(0.18); tf_r2.margin_top = Inches(0.12)
    pr2_t = tf_r2.paragraphs[0]; pr2_t.text = "Custom CNN Architectural Efficiency"
    pr2_t.font.name = "Calibri"; pr2_t.font.size = Pt(14); pr2_t.font.bold = True; pr2_t.font.color.rgb = C_NAVY
    pr2_d = tf_r2.add_paragraph()
    pr2_d.text = "• Custom CNN achieved 98.33% accuracy with only 424K parameters.\n• 26× smaller footprint than ResNet-18, ideal for edge mill devices."
    pr2_d.font.name = "Calibri"; pr2_d.font.size = Pt(12); pr2_d.font.color.rgb = C_CHARCOAL

    # Card 3: Multi-Task & Limitation Disclosure
    c_res3 = s5.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(8.5), Inches(4.95), Inches(4.033), Inches(1.85))
    c_res3.fill.solid(); c_res3.fill.fore_color.rgb = C_BG_CARD
    c_res3.line.color.rgb = C_BORDER; c_res3.line.width = Pt(1)
    tf_r3 = c_res3.text_frame; tf_r3.word_wrap = True; tf_r3.margin_left = Inches(0.18); tf_r3.margin_top = Inches(0.12)
    pr3_t = tf_r3.paragraphs[0]; pr3_t.text = "Multi-Task Metrics & Boundary Disclosure"
    pr3_t.font.name = "Calibri"; pr3_t.font.size = Pt(14); pr3_t.font.bold = True; pr3_t.font.color.rgb = C_NAVY
    pr3_d = tf_r3.add_paragraph()
    pr3_d.text = "• YOLO Detector: 71.85% mAP@0.5 (Grid localization).\n• U-Net Segmenter: 66.71% mIoU (Weakly supervised by pseudo-masks).\n• Note: Evaluated on strictly held-out test partition (180 images)."
    pr3_d.font.name = "Calibri"; pr3_d.font.size = Pt(12); pr3_d.font.color.rgb = C_CHARCOAL

    s5.notes_slide.notes_text_frame.text = (
        "SLIDE 5 SPEAKER SCRIPT (Duration: ~75 seconds)\n\n"
        "This slide presents the core empirical results of our project, evaluated on the strictly held-out 180-image test set.\n\n"
        "As shown in the horizontal bar chart, ResNet-18 emerged as our best-performing classification model, achieving 99.44% "
        "test accuracy and a Macro F1-score of 0.994. Its residual blocks enabled seamless feature learning without saturation.\n\n"
        "However, in manufacturing edge computing, raw accuracy must be balanced against latency and memory footprint. Here, "
        "our Custom 4-stage CNN represents a major engineering success: it achieved 98.33% accuracy while requiring only 424,000 "
        "parameters—over 26 times fewer parameters than ResNet-18, delivering ultra-fast inference suitable for embedded mill hardware.\n\n"
        "Looking at our complementary multi-task models: our single-stage YOLO detector reached 71.85% mAP at 0.5 IoU, and our U-Net "
        "segmenter achieved 66.71% mean IoU. We emphasize that the segmentation model was trained under weak supervision using "
        "bounding-box pseudo-masks, which explains why it overestimates crack boundaries compared to theoretical pixel-level masks."
    )

    # =========================================================================
    # SLIDE 6: FINAL WORKING INSPECTION PLATFORM (100s)
    # =========================================================================
    s6 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s6)
    add_header(s6, "Platform Implementation & Demonstration",
               "Industrial Surface Quality Intelligence Platform",
               "Interactive Web-Based Quality Inspection Dashboard (Gradio & PyTorch)")
    add_footer(s6, 6)

    # Main Area: Actual Working Dashboard Screenshot (~75% width: 8.8 inches)
    create_card(s6, Inches(0.8), Inches(1.85), Inches(8.8), Inches(4.95), "Working Gradio Inspection Dashboard")
    dash_img_path = os.path.join(PROJECT_ROOT, "results", "predictions", "live_inspection_dashboard_demo.png")
    if os.path.exists(dash_img_path):
        s6.shapes.add_picture(dash_img_path, Inches(0.95), Inches(2.25), width=Inches(8.5), height=Inches(4.4))

    # Right Area: Three-Step Workflow (~25% width: 2.7 inches)
    create_card(s6, Inches(9.8), Inches(1.85), Inches(2.733), Inches(4.95), "Three Main Functions")
    steps_ui = [
        ("1. Upload Image", "Load raw plate image or select staged NEU-DET sample."),
        ("2. Detect & Classify", "Select model backbone; run YOLO detection & U-Net damage segmentation."),
        ("3. Quality Report", "Inspect probabilities, bounding boxes, damage %, and download full Markdown report.")
    ]
    cur_y = Inches(2.3)
    for st, sd in steps_ui:
        spill = s6.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(9.95), cur_y, Inches(2.433), Inches(1.15))
        spill.fill.solid(); spill.fill.fore_color.rgb = C_WHITE
        spill.line.color.rgb = C_BORDER; spill.line.width = Pt(1)
        tf_s = spill.text_frame; tf_s.word_wrap = True; tf_s.margin_left = Inches(0.12); tf_s.margin_top = Inches(0.08)
        p_st = tf_s.paragraphs[0]; p_st.text = st
        p_st.font.name = "Calibri"; p_st.font.size = Pt(12); p_st.font.bold = True; p_st.font.color.rgb = C_NAVY
        p_sd = tf_s.add_paragraph(); p_sd.text = sd
        p_sd.font.name = "Calibri"; p_sd.font.size = Pt(10.5); p_sd.font.color.rgb = C_CHARCOAL
        cur_y += Inches(1.25)

    pill_demo = s6.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(9.95), Inches(6.1), Inches(2.433), Inches(0.55))
    pill_demo.fill.solid(); pill_demo.fill.fore_color.rgb = C_SOFT_BLUE
    pill_demo.line.color.rgb = C_BLUE_BORDER
    tf_pd = pill_demo.text_frame; tf_pd.word_wrap = True; tf_pd.margin_top = Inches(0.08)
    p_pd = tf_pd.paragraphs[0]; p_pd.text = "🟢 Ready for Live Unseen Demo"; p_pd.alignment = PP_ALIGN.CENTER
    p_pd.font.name = "Calibri"; p_pd.font.size = Pt(11); p_pd.font.bold = True; p_pd.font.color.rgb = C_NAVY

    s6.notes_slide.notes_text_frame.text = (
        "SLIDE 6 SPEAKER SCRIPT (Duration: ~100 seconds, including Live Demonstration)\n\n"
        "To make our deep learning models usable on a manufacturing floor, we integrated them into an interactive web-based "
        "application: the Industrial Surface Quality Intelligence Platform, built using Python and Gradio.\n\n"
        "The interface is structured around three simple operational steps:\n"
        "Step 1: The operator uploads a steel plate image or chooses a staged sample from the line.\n"
        "Step 2: The operator selects the classification backbone and toggles YOLO bounding box localization and U-Net defect segmentation.\n"
        "Step 3: Clicking 'Analyze Surface Image' triggers multi-model inference in under 500 milliseconds, outputting predicted defect "
        "class probabilities, annotated bounding boxes, a translucent damage overlay, a definitive Pass/Review/Reject disposition, "
        "and a downloadable Markdown inspection report.\n\n"
        "[AT THIS POINT, TRANSITION TO LIVE GRADIO DEMO]:\n"
        "'Allow me to now switch to the live application running on localhost port 7860 to demonstrate inference on an unseen surface plate...'"
    )

    # =========================================================================
    # SLIDE 7: CONCLUSION AND FUTURE SCOPE (50s)
    # =========================================================================
    s7 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s7)
    add_header(s7, "Summary & Future Roadmap",
               "Conclusion and Future Scope",
               "Key Project Outcomes, Technical Limitations, and Research Directions")
    add_footer(s7, 7)

    col_w = Inches(3.75)
    
    # Column 1: Main Achievements
    c1_ach = s7.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.85), col_w, Inches(4.1))
    c1_ach.fill.solid(); c1_ach.fill.fore_color.rgb = C_BG_CARD
    c1_ach.line.color.rgb = C_BORDER; c1_ach.line.width = Pt(1)
    tf_c1 = c1_ach.text_frame; tf_c1.word_wrap = True; tf_c1.margin_left = Inches(0.18); tf_c1.margin_top = Inches(0.14)
    p_c1_h = tf_c1.paragraphs[0]; p_c1_h.text = "Main Achievements"
    p_c1_h.font.name = "Calibri"; p_c1_h.font.size = Pt(15); p_c1_h.font.bold = True; p_c1_h.font.color.rgb = C_NAVY
    p_c1_b = tf_c1.add_paragraph()
    p_c1_b.text = (
        "\n1. Developed and compared multiple deep learning models, establishing ResNet-18 (99.44%) as the accuracy benchmark.\n\n"
        "2. Evaluated training improvements including learning rates, optimizers, and skip connections without dropout.\n\n"
        "3. Built a working multi-task inspection platform unifying classification, detection, and segmentation."
    )
    p_c1_b.font.name = "Calibri"; p_c1_b.font.size = Pt(12); p_c1_b.font.color.rgb = C_CHARCOAL

    # Column 2: Limitations
    c2_lim = s7.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(4.783), Inches(1.85), col_w, Inches(4.1))
    c2_lim.fill.solid(); c2_lim.fill.fore_color.rgb = C_BG_CARD
    c2_lim.line.color.rgb = C_BORDER; c2_lim.line.width = Pt(1)
    tf_c2 = c2_lim.text_frame; tf_c2.word_wrap = True; tf_c2.margin_left = Inches(0.18); tf_c2.margin_top = Inches(0.14)
    p_c2_h = tf_c2.paragraphs[0]; p_c2_h.text = "Project Limitations"
    p_c2_h.font.name = "Calibri"; p_c2_h.font.size = Pt(15); p_c2_h.font.bold = True; p_c2_h.font.color.rgb = C_NAVY
    p_c2_b = tf_c2.add_paragraph()
    p_c2_b.text = (
        "\n1. Limited Defect Scope: Trained and benchmarked exclusively on six known surface defect classes from NEU-DET.\n\n"
        "2. Weakly Supervised Segmentation: U-Net is trained on bounding-box pseudo-masks; fine micro-crack boundaries are approximate.\n\n"
        "3. Offline Processing: Tested on static plate images rather than continuous high-speed video feeds."
    )
    p_c2_b.font.name = "Calibri"; p_c2_b.font.size = Pt(12); p_c2_b.font.color.rgb = C_CHARCOAL

    # Column 3: Future Scope
    c3_fut = s7.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(8.766), Inches(1.85), col_w, Inches(4.1))
    c3_fut.fill.solid(); c3_fut.fill.fore_color.rgb = C_BG_CARD
    c3_fut.line.color.rgb = C_BORDER; c3_fut.line.width = Pt(1)
    tf_c3 = c3_fut.text_frame; tf_c3.word_wrap = True; tf_c3.margin_left = Inches(0.18); tf_c3.margin_top = Inches(0.14)
    p_c3_h = tf_c3.paragraphs[0]; p_c3_h.text = "Future Scope"
    p_c3_h.font.name = "Calibri"; p_c3_h.font.size = Pt(15); p_c3_h.font.bold = True; p_c3_h.font.color.rgb = C_NAVY
    p_c3_b = tf_c3.add_paragraph()
    p_c3_b.text = (
        "\n1. Dataset Expansion: Incorporate multi-material industrial surfaces including ceramics, textiles, and aluminum.\n\n"
        "2. Pixel-Level Ground Truth: Annotate polygon masks to train fully-supervised instance segmentation.\n\n"
        "3. Edge Deployment: Optimize model weights using TensorRT / ONNX for real-time Jetson mill deployment."
    )
    p_c3_b.font.name = "Calibri"; p_c3_b.font.size = Pt(12); p_c3_b.font.color.rgb = C_CHARCOAL

    # Closing Thank You Banner
    b_thank = s7.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(6.15), Inches(11.733), Inches(0.65))
    b_thank.fill.solid(); b_thank.fill.fore_color.rgb = C_SOFT_BLUE
    b_thank.line.color.rgb = C_BLUE_BORDER
    tf_th = b_thank.text_frame; tf_th.word_wrap = True; tf_th.margin_top = Inches(0.12)
    p_th = tf_th.paragraphs[0]; p_th.text = "Thank You  •  Questions & Evaluation Discussion"; p_th.alignment = PP_ALIGN.CENTER
    p_th.font.name = "Calibri"; p_th.font.size = Pt(16); p_th.font.bold = True; p_th.font.color.rgb = C_NAVY

    s7.notes_slide.notes_text_frame.text = (
        "SLIDE 7 SPEAKER SCRIPT (Duration: ~50 seconds)\n\n"
        "In conclusion, this project successfully translates deep learning theory into an industrial quality inspection solution.\n\n"
        "Our three main achievements are: developing and benchmarking five deep learning backbones where ResNet-18 achieved 99.44% "
        "accuracy, systematically verifying hyperparameter and skip-connection dynamics without dropout, and delivering an operational "
        "multi-task platform that unifies classification, detection, and segmentation.\n\n"
        "We also acknowledge two genuine limitations: our models are restricted to six known defect classes, and our U-Net segmentation "
        "is trained under weak supervision using bounding-box pseudo-masks.\n\n"
        "For future work, we plan to collect pixel-level polygon masks, expand to multi-material datasets, and deploy TensorRT-optimized "
        "engines directly to industrial edge devices on continuous production lines.\n\n"
        "Thank you for your time. I am now ready for your questions."
    )

    pptx_path = os.path.join(OUT_DIR, "Industrial_Surface_Defect_Inspection_Concise_Final.pptx")
    prs.save(pptx_path)
    print("Successfully built concise presentation deck:", pptx_path)

if __name__ == "__main__":
    build_concise_deck()
