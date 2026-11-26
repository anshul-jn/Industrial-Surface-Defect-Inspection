# Dataset Card: NEU-DET (Northeastern University Surface Defect Database)

## 1. Summary
The NEU surface defect database consists of six kinds of typical surface defects of hot-rolled steel strips: Crazing (Cr), Inclusion (In), Patches (Pa), Pitted Surface (PS), Rolled-in Scale (RS), and Scratches (Sc).

## 2. Dataset Structure
- **Total Images:** 1,800
- **Format:** JPEG (.jpg)
- **Dimensions:**  \times 200$ pixels
- **Color Space:** 3-channel RGB (grayscale encoded)
- **Train Split:** 1,440 images (240 per class)
- **Validation Split:** 360 images (60 per class)
- **Balance:** Perfectly balanced (300 images per class across dataset, exactly 16.67% per class)

## 3. Annotations
- **Type:** Pascal VOC XML bounding box annotations
- **Total XML files:** 1,800
- **Bounding Box Keys:** xmin, ymin, xmax, ymax
- **Objects:** Single and multi-defect annotations per image.

## 4. Data Quality & Audit Findings
- **Corrupted Images:** 0
- **Duplicates:** Exactly 1 byte-identical duplicate detected via MD5: patches_105.jpg and patches_101.jpg in train set.
- **Split Annotation Anomaly:** crazing_240.jpg resides in 	rain/images/crazing/, but its annotation crazing_240.xml resides in alidation/annotations/. Handled programmatically via cross-split mapping to preserve raw files intact.
- **Missing Annotations:** No native pixel-level segmentation masks or raw textual reports exist. Bounding-box derived pseudo-masks and structured metadata report corpora are academically formulated.
