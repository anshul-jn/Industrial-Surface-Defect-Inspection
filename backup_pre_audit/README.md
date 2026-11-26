# Industrial Surface Defect Inspection Platform

**Course:** Deep Learning (Semester 5)  
**Project:** Project 02 — Industrial Surface Defect Inspection Platform  
**Domain:** Manufacturing Quality Control & Computer Vision  

---

## 1. Project Overview
This repository contains the complete, academically defensible, end-to-end deep learning platform for automated industrial surface defect inspection on hot-rolled steel strips. Using the benchmark **NEU-DET** dataset, the system implements:
1. Fundamental neural network mathematical foundations from scratch (NumPy).
2. Optimization algorithms and biological learning rules.
3. Baseline CNN, Custom Deep CNN, and Transfer Learning with ResNet-18.
4. Bounding-box Object Detection & Localization (Pascal VOC).
5. Weakly-Supervised Semantic Segmentation (WSSS) and IoU evaluation.
6. Transformer-based Defect Report Encoder.
7. Generative defect synthesis using VAE / GAN.
8. Controlled innovation experiments & ablation study.
9. Comprehensive performance evaluation & error analysis.
10. Interactive Jupyter-based inspection deployment application.

All project code is implemented **strictly inside Jupyter Notebooks (`.ipynb`)** without separate external `.py` code modules, in strict adherence to university academic rules.

---

## 2. Directory Structure
```
Industrial_Surface_Defect_Inspection/
├── dataset/                     # NEU-DET (1,800 images + 1,800 XML annotations)
│   └── NEU-DET/
│       ├── train/               # 1,440 images across 6 classes
│       └── validation/          # 360 images across 6 classes
├── notebooks/                   # 23 complete executable Jupyter Notebooks
│   ├── 01_Dataset_Exploration.ipynb
│   ├── 02_Data_Preprocessing.ipynb
│   ├── 03_Tensor_Mathematics.ipynb
│   ├── 04_Neurons_and_MLP.ipynb
│   ├── 05_Optimization_Algorithms.ipynb
│   ├── 06_Learning_Rules.ipynb
│   ├── 07_Baseline_CNN.ipynb
│   ├── 08_Custom_CNN.ipynb
│   ├── 09_ResNet_Classification.ipynb
│   ├── 10_Object_Detection.ipynb
│   ├── 11_Image_Segmentation.ipynb
│   ├── 12_Architecture_Comparison.ipynb
│   ├── 13_Transformer_Encoder.ipynb
│   ├── 14_GAN_VAE.ipynb
│   ├── 15_Innovation_Experiments.ipynb
│   ├── 16_Final_Evaluation.ipynb
│   ├── 17_Industrial_Inspection_Application.ipynb
│   ├── 18_ResNet50_Transfer_Learning.ipynb
│   ├── 19_Skip_Connections_Analysis.ipynb
│   ├── 20_Learning_Rate_Experiments.ipynb
│   ├── 21_Loss_Function_Experiments.ipynb
│   ├── 22_Multiple_Model_Comparison.ipynb
│   └── 23_Comprehensive_Ablation_Study.ipynb
├── saved_models/                # Checkpoints of trained neural models (.pth / .pt)
├── results/                     # Empirical evaluation outputs
│   ├── graphs/                  # Loss, accuracy, convergence curves
│   ├── confusion_matrices/      # Multi-class confusion matrices
│   ├── predictions/             # Detection & segmentation visual overlays
│   └── comparisons/             # Benchmarks & ablation tables
├── documentation/               # Academic records and reports
│   ├── project_proposal.md
│   ├── dataset_card.md
│   ├── experiment_log.csv
│   ├── source_contribution_log.md
│   ├── ai_assistance_log.md
│   ├── model_card.md
│   ├── project_report.md
│   └── originality_declaration_template.md
├── requirements.txt
└── README.md
```

---

## 3. Environment & Execution
- **Python:** 3.13.1
- **PyTorch:** 2.11.0+cu128 (CUDA Enabled)
- **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU (6.0 GB VRAM)

To install dependencies:
```bash
pip install -r requirements.txt
```

To run the notebooks:
```bash
jupyter notebook
```
Open and run notebooks sequentially from `01_Dataset_Exploration.ipynb` to `23_Comprehensive_Ablation_Study.ipynb`. All notebooks contain complete explanations, theory, actual execution outputs, convergence graphs, comparison tables, and academic viva voce defense notes.
