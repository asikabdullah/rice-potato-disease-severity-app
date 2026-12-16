from pathlib import Path
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

from src.advisory import ADVISORY
from src.gradcam import generate_gradcam
from src.severity import estimate_severity

BASE_DIR = Path(__file__).resolve().parent

CROP_CONFIG = {
    "🌾 Rice (ধান — Blast, BLB, Brown Spot ও অন্যান্য)": {
        "model_path": BASE_DIR / "models" / "rice_mobilenetv2.keras",
        "sample_image": BASE_DIR / "sample_images" / "rice_disease_sample.jpg",
        "sample_label": "🧪 টেস্ট ডেমো ছবি ব্যবহার করুন (Sample Rice Leaf)",
        "classes": [
            "Rice___Bacterial_leaf_blight",
            "Rice___Brown_spot",
            "Rice___Healthy",
            "Rice___Leaf_blast",
            "Rice___Leaf_scald",
            "Rice___Narrow_brown_spot",
        ],
        "prompt": "ধানের পাতার একটি ছবি আপলোড করুন (JPG/PNG)",
    },
    "🥔 Potato (আলু — Early Blight, Late Blight, Healthy)": {
        "model_path": BASE_DIR / "models" / "potato_mobilenetv2.keras",
        "sample_image": BASE_DIR / "sample_images" / "potato_late_blight_sample.jpg",
        "sample_label": "🧪 টেস্ট ডেমো ছবি ব্যবহার করুন (Sample Potato Late Blight Leaf)",
        "classes": [
            "Potato___Early_blight",
            "Potato___Late_blight",
            "Potato___healthy",
        ],
        "prompt": "আলুর পাতার একটি ছবি আপলোড করুন (JPG/PNG)",
    },
}

st.set_page_config(page_title="Rice & Potato Disease AI", page_icon="🌾", layout="wide")
st.title("🌾🥔 Rice & Potato Leaf Disease Diagnosis, Grad-CAM & Severity Estimator")
st.caption(
    "Developed by a Plant Pathologist (M.S.) | MobileNetV2 + Grad-CAM + OpenCV Lesion Quantification | BRRI & BARI Advisory"
)


@st.cache_resource
def load_trained_model(model_path_str: str):
    return tf.keras.models.load_model(model_path_str)


crop_choice = st.radio(
    "ফসল নির্বাচন করুন (Select Crop):",
    options=list(CROP_CONFIG.keys()),
    horizontal=True,
)

cfg = CROP_CONFIG[crop_choice]
model_path = cfg["model_path"]

if not model_path.exists():
    st.warning(
        f"`{model_path.name}` মডেল ফাইলটি এখনো `models/` ফোল্ডারে পাওয়া যায়নি।"
    )
    st.stop()

model = load_trained_model(str(model_path))

uploaded_file = st.file_uploader(cfg["prompt"], type=["jpg", "jpeg", "png"])
use_sample = False
if uploaded_file is None and cfg["sample_image"].exists():
    use_sample = st.checkbox(cfg["sample_label"], value=False)

image = None
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
elif use_sample:
    image = Image.open(cfg["sample_image"]).convert("RGB")

if image is not None:
    rgb_arr = np.array(image)

    resized = np.array(image.resize((224, 224)), dtype=np.float32)
    input_tensor = np.expand_dims(resized, axis=0)
    preprocessed = tf.keras.applications.mobilenet_v2.preprocess_input(input_tensor.copy())

    preds = model.predict(preprocessed, verbose=0)[0]
    pred_idx = int(np.argmax(preds))
    pred_class = cfg["classes"][pred_idx]
    confidence = float(preds[pred_idx]) * 100

    gradcam_img = generate_gradcam(model, preprocessed, rgb_arr)
    severity_pct, grade, lesion_img = estimate_severity(rgb_arr, pred_class)
    info = ADVISORY[pred_class]

    col1, col2, col3 = st.columns(3)
    with col1:
        st.image(image.resize((224, 224)), caption="1. Original Leaf", use_container_width=True)
    with col2:
        st.image(gradcam_img, caption="2. Grad-CAM (Model Focus)", use_container_width=True)
    with col3:
        st.image(lesion_img, caption="3. Lesion Segmentation (Red)", use_container_width=True)

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Diagnosis", info["name"])
    m2.metric("Model Confidence", f"{confidence:.2f}%")
    m3.metric("Lesion Area (Severity)", f"{severity_pct}%")

    st.progress(min(int(severity_pct), 100), text=f"Pathology Rating: **{grade}**")
    st.markdown(f"**Pathogen:** *{info['pathogen']}*")
    st.markdown(f"**লক্ষণ:** {info['symptoms']}")
    st.info(f"**পরামর্শ ({info['institute']}):** {info['management']}")
