import cv2
import numpy as np

HEALTHY_CLASSES = {"Potato___healthy", "Rice___Healthy"}


def estimate_severity(rgb_image: np.ndarray, predicted_class: str):
    img = cv2.resize(rgb_image, (224, 224))
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)

    # 1. Segment whole leaf (handles gray, white, and dark studio/field backgrounds)
    s_channel = hsv[:, :, 1]
    v_channel = hsv[:, :, 2]
    b_channel = lab[:, :, 2]

    not_neutral_bg = (s_channel > 32) | ((b_channel > 136) & (v_channel < 240))
    not_pure_black = v_channel > 22
    raw_leaf = (not_neutral_bg & not_pure_black).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(raw_leaf, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    leaf_mask = np.zeros_like(closed)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(leaf_mask, [largest], -1, 255, thickness=cv2.FILLED)

    # 2. Healthy green tissue mask
    healthy_green = cv2.inRange(hsv, np.array([32, 35, 40]), np.array([92, 255, 255]))

    # 3. Diseased lesion mask = Total Leaf - Healthy Green
    lesion_mask = cv2.bitwise_and(leaf_mask, cv2.bitwise_not(healthy_green))

    leaf_pixels = int(np.count_nonzero(leaf_mask))
    lesion_pixels = int(np.count_nonzero(lesion_mask))

    if predicted_class in HEALTHY_CLASSES or leaf_pixels == 0:
        severity_pct = 0.0
        lesion_mask[:] = 0
    else:
        severity_pct = round((lesion_pixels / leaf_pixels) * 100, 2)

    # 4. Plant Pathology Severity Rating Scale (0-4)
    if severity_pct == 0:
        grade = "Grade 0 — Healthy (0%)"
    elif severity_pct <= 5:
        grade = "Grade 1 — Mild Infection (1–5%)"
    elif severity_pct <= 20:
        grade = "Grade 2 — Moderate Infection (6–20%)"
    elif severity_pct <= 50:
        grade = "Grade 3 — Severe Infection (21–50%)"
    else:
        grade = "Grade 4 — Critical / Blighted (>50%)"

    # Highlight diseased lesions in red
    overlay = img.copy()
    overlay[lesion_mask > 0] = [255, 50, 50]
    blended = cv2.addWeighted(img, 0.65, overlay, 0.35, 0)

    return severity_pct, grade, blended
