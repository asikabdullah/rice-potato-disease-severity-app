# 🌾🥔 Rice & Potato Leaf Disease Diagnosis, Grad-CAM & Lesion Severity Estimator

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://crop-disease-inspector.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

🔗 **Live Web App:** **[https://crop-disease-inspector.streamlit.app](https://crop-disease-inspector.streamlit.app)**

An explainable Deep Learning & Computer Vision web application built from a **Plant Pathology (M.S.)** perspective to diagnose foliar diseases in **Rice** and **Potato**, visualize model attention with **Grad-CAM**, quantify necrotic lesion severity (`%` leaf area affected), and deliver **BRRI & BARI-aligned** management recommendations.

---

## Hold-Out Model Performance & Confusion Matrices

Both deployed `MobileNetV2` models (`224 × 224` RGB, ImageNet transfer learning + top-30-layer fine-tuning at `lr = 1e-5`) were evaluated on a **20% hold-out validation split (`seed = 42`)** with zero test-time augmentation:

| Crop Model | Dataset Source | Total Images ($N$) | Hold-Out Split ($n$) | Hold-Out Accuracy | Macro F1-Score | Weighted F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Rice (`rice_mobilenetv2.keras`, 6 classes)** | [Rice Leafs Disease Dataset](https://www.kaggle.com/datasets/dedeikhsandwisaputra/rice-leafs-disease-dataset) | 2,628 | 525 | **87.24%** | **87.53%** | **87.21%** |
| **Potato (`potato_mobilenetv2.keras`, 3 classes)** | [PlantVillage Potato Subset](https://www.kaggle.com/datasets/arjuntejaswi/plant-village) (*Hughes & Salathé, 2015*) | 2,152 | 430 | **98.14%** | **96.45%** | **98.16%** |

![Hold-Out Confusion Matrices for Rice and Potato MobileNetV2 Models](assets/confusion_matrices_rice_potato.png)

### Per-Class Hold-Out Metrics

#### 🌾 Rice (*Oryza sativa*) — 6 Classes ($n = 525$)
| Disease / Condition | Causal Pathogen | Precision | Recall | F1-Score | Support |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Bacterial Leaf Blight (BLB)** | *Xanthomonas oryzae* pv. *oryzae* | 0.9692 | 0.8750 | **0.9197** | 72 |
| **Brown Spot** | *Bipolaris oryzae* | 0.8041 | 0.8478 | **0.8254** | 92 |
| **Healthy Rice Leaf** | — | 0.9556 | 0.9053 | **0.9297** | 95 |
| **Leaf Blast** | *Magnaporthe oryzae* (*Pyricularia oryzae*) | 0.8732 | 0.6889 | **0.7702** | 90 |
| **Leaf Scald** | *Microdochium oryzae* | 0.9859 | 0.9091 | **0.9459** | 77 |
| **Narrow Brown Spot** | *Cercospora janseana* | 0.7557 | 1.0000 | **0.8609** | 99 |

#### 🥔 Potato (*Solanum tuberosum*) — 3 Classes ($n = 430$)
| Disease / Condition | Causal Pathogen | Precision | Recall | F1-Score | Support |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Early Blight** | *Alternaria solani* | 1.0000 | 0.9945 | **0.9972** | 182 |
| **Late Blight** | *Phytophthora infestans* | 0.9854 | 0.9760 | **0.9807** | 208 |
| **Healthy Potato Leaf** | — | 0.8837 | 0.9500 | **0.9157** | 40 |

### Plant Pathological Error Analysis & Limitations
1. **Why Rice Leaf Blast Recall is Lower (`68.9%`) than Leaf Scald (`90.9%`):** In the confusion matrix, 15 *Leaf Blast* hold-out leaves are predicted as *Brown Spot* and 9 as *Narrow Brown Spot*. Pathologically, early or nutrient-stressed *Magnaporthe oryzae* lesions before developing characteristic gray sporulating centers closely resemble oval *Bipolaris oryzae* spots and linear *Cercospora janseana* necrotic streaks in RGB imagery alone.
2. **Controlled-Background Inflation (PlantVillage):** Potato accuracy (`98.14%`) reflects detached leaves photographed on uniform backgrounds. Under real field-canopy clutter, soil splash, and mixed infections, accuracy drops substantially—which is why this app pairs every prediction with **Grad-CAM spatial verification** so a user can immediately see whether the network attended to actual necrotic lesions or background artifacts.
3. **Color-Based Lesion Severity (`OpenCV` HSV + LAB):** Threshold segmentation reliably estimates necrotic `%` leaf area on single-leaf photos, but senescent yellow leaf tips or mud spots can inflate severity estimates unless photographed against a clean backdrop.

---

## Visual Diagnosis Demos (Rice & Potato)

### 🌾 Rice Leaf Disease Diagnosis, Grad-CAM & Lesion Severity
![Rice Output Demo](assets/demo_rice_output.jpg)

### 🥔 Potato Leaf Disease Diagnosis, Grad-CAM & Lesion Severity
![Potato Output Demo](assets/demo_output.jpg)

---

## Key Technical Highlights
- **Transfer Learning (`MobileNetV2` / TensorFlow & Keras):** Two-stage training (frozen ImageNet backbone head warmup followed by top-30-layer fine-tuning at `1e-5` learning rate) for fast CPU/cloud inference.
- **Explainable AI (`Grad-CAM`):** Computes gradients on the final convolutional activation (`out_relu`) to confirm the model focuses on actual disease lesions rather than background artifacts.
- **Quantitative Disease Severity (`OpenCV` HSV + LAB Segmentation):** Segments total leaf area vs. healthy chlorophyll tissue to calculate `%` necrotic lesion area and assign a **0–4 Plant Pathology Severity Rating**.
- **Actionable Plant Clinic Advisory:** Maps predictions to pathogen taxonomy, diagnostic symptoms, and **BRRI / BARI** integrated disease management advice.

---

## Project Structure
```text
rice-potato-disease-severity-app/
├── assets/
│   ├── confusion_matrices_rice_potato.png
│   ├── demo_output.jpg
│   └── demo_rice_output.jpg
├── models/
│   ├── potato_mobilenetv2.keras
│   └── rice_mobilenetv2.keras
├── notebooks/
│   └── train_rice_mobilenetv2.py
├── sample_images/
│   ├── potato_late_blight_sample.jpg
│   └── rice_disease_sample.jpg
├── src/
│   ├── advisory.py
│   ├── gradcam.py
│   └── severity.py
├── app.py
└── requirements.txt
```

## Run Locally
```bash
git clone https://github.com/asikabdullah/rice-potato-disease-severity-app.git
cd rice-potato-disease-severity-app
pip install -r requirements.txt
streamlit run app.py
```
