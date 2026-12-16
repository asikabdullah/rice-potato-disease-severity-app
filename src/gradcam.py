import cv2
import numpy as np
import tensorflow as tf


def _find_target_conv_layer(model):
    layer_names = [layer.name for layer in model.layers]
    if "out_relu" in layer_names:
        return "out_relu"
    for layer in reversed(model.layers):
        try:
            shape = layer.output.shape
            if len(shape) == 4:
                return layer.name
        except Exception:
            continue
    raise ValueError("Could not find a 4D convolutional layer for Grad-CAM.")


def generate_gradcam(model, preprocessed_input, original_rgb, last_conv_layer_name=None):
    if last_conv_layer_name is None:
        last_conv_layer_name = _find_target_conv_layer(model)

    grad_model = tf.keras.Model(
        inputs=model.input,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(preprocessed_input)
        if isinstance(predictions, (list, tuple)):
            predictions = predictions[0]
        class_idx = tf.argmax(predictions[0])
        loss = predictions[:, class_idx]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    heatmap = heatmap.numpy()

    img = cv2.resize(original_rgb, (224, 224))
    heatmap_resized = cv2.resize(heatmap, (224, 224))
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    superimposed = cv2.addWeighted(img, 0.6, heatmap_color, 0.4, 0)
    return superimposed
