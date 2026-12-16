# 🌾🥔 Rice & Potato Leaf Disease Diagnosis, Grad-CAM & Lesion Severity Estimator

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://crop-disease-inspector.streamlit.app/)

🔗 **Live Web App:** **[https://crop-disease-inspector.streamlit.app](https://crop-disease-inspector.streamlit.app)**

An explainable Deep Learning & Computer Vision web application built from a **Plant Pathology (M.S.)** perspective to diagnose foliar diseases in **Rice** and **Potato**, visualize model attention with **Grad-CAM**, quantify necrotic lesion severity (`%` leaf area affected), and deliver **BRRI & BARI-aligned** management recommendations.

## Visual Diagnosis Demos (Rice & Potato)

### 🌾 Rice Leaf Disease Diagnosis, Grad-CAM & Lesion Severity
![Rice Output Demo](assets/demo_rice_output.jpg)

### 🥔 Potato Leaf Disease Diagnosis, Grad-CAM & Lesion Severity
![Potato Output Demo](assets/demo_output.jpg)

---

## Supported Crops & Pathogens

### 🌾 Rice (*Oryza sativa*) — 6 Classes (BRRI Guidelines)
| Condition | Causal Pathogen |
| :--- | :--- |
| **Leaf Blast** | *Magnaporthe oryzae* (*Pyricularia oryzae*) |
| **Bacterial Leaf Blight (BLB)** | *Xanthomonas oryzae* pv. *oryzae* |
| **Brown Spot** | *Bipolaris oryzae* |
| **Leaf Scald** | *Microdochium oryzae* |
| **Narrow Brown Spot** | *Cercospora janseana* |
| **Healthy Rice Leaf** | — |

### 🥔 Potato (*Solanum tuberosum*) — 3 Classes (BARI Guidelines)
| Condition | Causal Pathogen |
| :--- | :--- |
| **Late Blight** | *Phytophthora infestans* |
| **Early Blight** | *Alternaria solani* |
| **Healthy Potato Leaf** | — |

---

## Key Technical Highlights
- **Transfer Learning (`MobileNetV2` / TensorFlow & Keras):** Fine-tuned convolutional backbones for rapid, lightweight inference suitable for cloud and edge deployment.
- **Explainable AI (`Grad-CAM`):** Computes gradients on the final convolutional activation (`out_relu`) to confirm the model focuses on actual disease lesions rather than background artifacts.
- **Quantitative Disease Severity (`OpenCV` HSV + LAB Segmentation):** Segments total leaf area vs. healthy chlorophyll tissue to calculate `%` necrotic lesion area and assign a **0–4 Plant Pathology Severity Rating**.
- **Actionable Plant Clinic Advisory:** Maps predictions to pathogen taxonomy, diagnostic symptoms, and **BRRI / BARI** integrated disease management advice.

---

## Project Structure
```text
rice-potato-disease-severity-app/
├── assets/
│   └── demo_output.jpg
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
pip install -r requirements.txt
streamlit run app.py
```
