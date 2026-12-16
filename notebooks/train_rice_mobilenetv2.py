# Run this cell in Google Colab (Runtime -> T4 GPU) to train & download rice_mobilenetv2.keras
import os, re, shutil
import kagglehub
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report

# 1. Download Rice Leafs Disease Dataset (6 classes including Blast & Bacterial Leaf Blight)
path = kagglehub.dataset_download("dedeikhsandwisaputra/rice-leafs-disease-dataset")
print("Downloaded to:", path)

CLASS_MAP = {
    "bacterialleafblight": "Rice___Bacterial_leaf_blight",
    "brownspot": "Rice___Brown_spot",
    "healthy": "Rice___Healthy",
    "leafblast": "Rice___Leaf_blast",
    "leafscald": "Rice___Leaf_scald",
    "narrowbrownspot": "Rice___Narrow_brown_spot",
}

target_dir = "/content/rice_dataset"
os.makedirs(target_dir, exist_ok=True)
for canonical in CLASS_MAP.values():
    os.makedirs(os.path.join(target_dir, canonical), exist_ok=True)

idx = 0
for root, _, files in os.walk(path):
    folder_norm = re.sub(r"[^a-z]", "", os.path.basename(root).lower())
    if folder_norm in CLASS_MAP:
        dest_cls = CLASS_MAP[folder_norm]
        for fname in files:
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                idx += 1
                shutil.copy2(
                    os.path.join(root, fname),
                    os.path.join(target_dir, dest_cls, f"{idx}_{fname}"),
                )

for cls in sorted(os.listdir(target_dir)):
    print(cls, "->", len(os.listdir(os.path.join(target_dir, cls))), "images")

# 2. Train / Validation Split
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

train_ds = tf.keras.utils.image_dataset_from_directory(
    target_dir, validation_split=0.2, subset="training", seed=42, image_size=IMG_SIZE, batch_size=BATCH_SIZE
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    target_dir, validation_split=0.2, subset="validation", seed=42, image_size=IMG_SIZE, batch_size=BATCH_SIZE
)
class_names = train_ds.class_names
print("Class order:", class_names)

preprocess = tf.keras.applications.mobilenet_v2.preprocess_input
augment = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.15),
])

train_ds = train_ds.map(lambda x, y: (preprocess(augment(x, training=True)), y)).prefetch(tf.data.AUTOTUNE)
val_ds_prep = val_ds.map(lambda x, y: (preprocess(x), y)).prefetch(tf.data.AUTOTUNE)

# 3. MobileNetV2 Transfer Learning (6 Rice classes)
base_model = tf.keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights="imagenet")
base_model.trainable = False

x = tf.keras.layers.GlobalAveragePooling2D()(base_model.output)
x = tf.keras.layers.Dropout(0.3)(x)
outputs = tf.keras.layers.Dense(len(class_names), activation="softmax")(x)

model = tf.keras.Model(inputs=base_model.input, outputs=outputs)
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train_ds, validation_data=val_ds_prep, epochs=8)

# 4. Fine-tuning top 30 layers
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train_ds, validation_data=val_ds_prep, epochs=7)

# 5. Evaluation & Download
y_true, y_pred = [], []
for imgs, labels in val_ds_prep:
    preds = model.predict(imgs, verbose=0)
    y_true.extend(labels.numpy())
    y_pred.extend(np.argmax(preds, axis=1))

print(classification_report(y_true, y_pred, target_names=class_names))

model.save("rice_mobilenetv2.keras")
from google.colab import files
files.download("rice_mobilenetv2.keras")
