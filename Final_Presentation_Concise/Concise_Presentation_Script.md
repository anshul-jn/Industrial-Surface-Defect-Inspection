# Concise 8-Minute Project Presentation Script

**Project Title:** Industrial Surface Defect Inspection Platform  
**Application:** Industrial Surface Quality Intelligence Platform  
**Course:** CSAI3027P — Deep Learning (Semester V)  
**Evaluation:** University Viva & Final Project Demonstration  
**Duration:** Exactly 8 Minutes (480 Seconds)  
**Total Slides:** 7 Widescreen Slides  

---

## Complete Timing Breakdown

| Slide | Topic | Target Time | Cumulative Time |
| :---: | :--- | :---: | :---: |
| **Slide 1** | Project Introduction & Manufacturing Challenge | 40s | 0:40 |
| **Slide 2** | Dataset and Preprocessing Pipeline | 55s | 1:35 |
| **Slide 3** | Proposed System Architecture & Multi-Task Workflow | 75s | 2:50 |
| **Slide 4** | Training Experiments and Empirical Sweeps | 85s | 4:15 |
| **Slide 5** | Model Comparison & Quantitative Results | 75s | 5:30 |
| **Slide 6** | Working Platform & Live Demonstration | 100s | 7:10 |
| **Slide 7** | Conclusion, Limitations, and Future Scope | 50s | 8:00 |

---

## Slide 1: Project Introduction (0:00 – 0:40 | 40 Seconds)

**[SLIDE 1 DISPLAYED]**

> "Good morning, respected professor and members of the evaluation panel.
>
> Today, I am presenting my Deep Learning project: the **Industrial Surface Defect Inspection Platform**.
>
> In continuous hot-rolled steel manufacturing, manual visual inspection is slow, subjective, and highly prone to human fatigue. When surface defects like micro-cracks or rolled-in scale go unnoticed, they lead to catastrophic structural failures in downstream automotive and construction products.
>
> The objective of this project was to engineer an automated, deep learning-based quality inspection platform. As shown on the slide, the system takes a raw steel surface image, passes it through an integrated deep learning pipeline, and outputs an actionable manufacturing decision: **Pass**, **Review**, or **Reject** in under 500 milliseconds.
>
> Let us begin by examining the dataset that forms the foundation of this work."

---

## Slide 2: Dataset and Preprocessing (0:40 – 1:35 | 55 Seconds)

**[TRANSITION TO SLIDE 2]**

> "For our experimental evaluation, we utilized the benchmark **Northeastern University Surface Defect Database (NEU-DET)**.
>
> The dataset contains **1,800 grayscale surface images**, evenly distributed across six industrial defect categories: **Crazing**, **Inclusion**, **Patches**, **Pitted Surface**, **Rolled-in Scale**, and **Scratches**—with exactly 300 images per class at 200 by 200 resolution.
>
> To ensure scientific rigor and eliminate data leakage, we partitioned the images into an **80% training set (1,440 images)**, a **10% validation set (180 images)**, and a **strictly held-out 10% test set (180 images)** using class-stratified sampling.
>
> Our preprocessing pipeline performs three essential steps:
> 1. **Per-channel normalization**, scaling pixel values to zero mean and unit variance.
> 2. **Data augmentation**, applying random horizontal and vertical flips during training to improve generalization.
> 3. **Leakage-safe tensor ingestion**, ensuring the test set remained completely unseen during optimization.
>
> Notice that flaws like crazing have faint, low-contrast edges, which informed our deep convolutional feature design."

---

## Slide 3: Proposed System Architecture (1:35 – 2:50 | 75 Seconds)

**[TRANSITION TO SLIDE 3]**

> "Here we present the end-to-end architecture of our inspection platform.
>
> In modern manufacturing, image classification alone is insufficient; engineers need to know *what* the defect is, *where* it is located, and *how much* surface area is damaged. Therefore, our pipeline branches into three complementary deep learning tasks:
>
> **First, Defect Classification:** Using our benchmarked CNN and ResNet backbones, this branch determines the metallurgical defect category with statistical confidence—for example, distinguishing critical structural crazing from minor surface scratches.
>
> **Second, Object Detection:** A single-stage, grid-based YOLO detector predicts bounding box coordinates across a 10 by 10 spatial grid to localize individual defect instances.
>
> **Third, Semantic Segmentation:** A U-Net encoder-decoder model generates a pixel-level damage heatmap, calculating the exact percentage of damaged surface area. Because the original NEU-DET provides bounding-box annotations, our U-Net was trained under weak supervision using bounding-box pseudo-masks.
>
> All three outputs feed into our **Quality Decision Engine**, which automatically issues a disposition: **Pass** for clean plates, **Review** for minor surface imperfections requiring automated buffing, or **Reject** for severe structural flaws."

---

## Slide 4: Training Experiments and Improvements (2:50 – 4:15 | 85 Seconds)

**[TRANSITION TO SLIDE 4]**

> "To develop these models, we conducted extensive, controlled empirical experiments organized into four distinct groups:
>
> **1. Model Architectures:** We started from a 3-stage baseline CNN and progressed to a custom 4-stage CNN featuring Batch Normalization and Global Average Pooling. In strict compliance with project constraints, **zero dropout** was used throughout; instead, Batch Normalization and weight decay provided regularization.
>
> **2. Hyperparameter Optimization:** We evaluated learning rates from $10^{-2}$ down to $10^{-4}$ across SGD, Momentum, Adam, and AdamW. As shown in the experimental plot on the right, an initial learning rate of **$\eta = 10^{-3}$ with Adam** delivered the fastest and most stable convergence. A high rate of $10^{-2}$ diverged with severe loss oscillations, while $10^{-4}$ stalled prematurely.
>
> **3. Architectural Improvements:** We empirically evaluated ImageNet transfer learning and residual skip connections. In our plain-versus-residual ablation studies, identity skip connections allowed gradients to flow directly through the backpropagation path, effectively resolving the vanishing gradient degradation seen in deeper plain networks.
>
> **4. Experimental Analysis:** Every training configuration was evaluated through comparative validation before freezing the model checkpoints."

---

## Slide 5: Model Comparison and Results (4:15 – 5:30 | 75 Seconds)

**[TRANSITION TO SLIDE 5]**

> "This slide presents our quantitative benchmark results, evaluated on the **strictly held-out 180-image test set**.
>
> As shown in the horizontal bar chart, **ResNet-18 achieved the highest classification accuracy at 99.44%**, with an identical Macro F1-score of **0.994**, misclassifying only a single test plate out of 180.
>
> However, on an industrial production line, accuracy must be balanced against parameter efficiency and edge latency. Here, our **Custom 4-Stage CNN represents our primary architectural achievement**: it achieved **98.33% test accuracy** with only **424,000 parameters**—making it over **26 times more compact** than ResNet-18 while maintaining sub-millisecond classification latency.
>
> For our complementary multi-task models:
> - Our single-stage **YOLO detector achieved 71.85% mAP at 0.5 IoU**.
> - Our **U-Net segmenter achieved 66.71% mean IoU**.
>
> We explicitly note that because the segmentation model was supervised using bounding-box pseudo-masks, the predicted mask boundaries represent conservative damage estimates rather than exact pixel ground truth."

---

## Slide 6: Working Inspection Platform (5:30 – 7:10 | 100 Seconds)

**[TRANSITION TO SLIDE 6]**

> "To make our deep learning models operationally usable, we deployed them into an interactive web application: the **Industrial Surface Quality Intelligence Platform**, built with Python and Gradio.
>
> The application operates through three straightforward steps:
> 1. **Upload:** The operator uploads a plate image or selects a staged sample.
> 2. **Execute:** The operator chooses any of the five classification models and toggles YOLO detection and U-Net segmentation.
> 3. **Report:** The system displays defect probabilities, bounding boxes, damage percentages, and exports a full Markdown inspection dossier in under 500 milliseconds.
>
> **[TRANSITION TO LIVE DEMO ON SCREEN]**
>
> *'Allow me to now switch to the running platform on localhost port 7860 to demonstrate live inference...'*
>
> *[Action: In the browser, upload an unseen test image or select a sample plate like Patches. Click 'Analyze Surface Image'].*
>
> *'As you can see, within 420 milliseconds, the Custom CNN identifies the defect as PATCHES with 96.1% confidence. The YOLO detector localizes the flaw instance, U-Net highlights the damaged region, and the Quality Engine issues a clear REJECT decision with recommended scrap diversion. The full inspection report can be downloaded with one click.'*"

---

## Slide 7: Conclusion and Future Scope (7:10 – 8:00 | 50 Seconds)

**[TRANSITION TO SLIDE 7]**

> "To conclude, this project successfully bridges deep learning theory and manufacturing quality assurance.
>
> **Our main achievements are:**
> 1. Developing and comparing five deep learning architectures, establishing ResNet-18 (99.44%) as our accuracy benchmark.
> 2. Empirically evaluating learning rates, optimizers, and skip connections under strict zero-dropout constraints.
> 3. Delivering an operational, multi-task inspection platform that unifies classification, localization, and segmentation.
>
> **We also acknowledge two genuine limitations:**
> 1. The models are evaluated on six known defect categories from NEU-DET.
> 2. Segmentation relies on weakly-supervised bounding-box pseudo-masks.
>
> **For future scope**, we plan to expand the dataset to multi-material surfaces (such as ceramics and fabrics), gather polygon-level ground truth annotations, and compile the PyTorch models using TensorRT for embedded edge hardware on continuous production lines.
>
> Thank you for your time. I am now ready to answer your questions."

---

*End of 8-Minute Spoken Script.*
