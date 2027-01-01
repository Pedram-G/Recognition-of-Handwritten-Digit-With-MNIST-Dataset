"""Grad-CAM heatmaps for the CNN models (Selvaraju et al., 2017)."""

import numpy as np


def last_conv_layer(model):
    """Return the last convolutional layer of a Keras model."""
    for layer in reversed(model.layers):
        if "conv" in layer.__class__.__name__.lower():
            return layer
    raise ValueError("Model has no convolutional layer.")


def make_gradcam_heatmap(model, image, pred_index=None):
    """Grad-CAM heatmap in [0, 1] for one (1, 28, 28, 1) image."""
    import keras
    import tensorflow as tf

    layer = last_conv_layer(model)
    grad_model = keras.Model(model.inputs, [layer.output, model.output])
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image)
        if pred_index is None:
            pred_index = int(np.argmax(predictions[0]))
        class_channel = predictions[:, pred_index]
    grads = tape.gradient(class_channel, conv_outputs)
    pooled = np.mean(grads.numpy(), axis=(0, 1, 2))
    conv = conv_outputs.numpy()[0]
    heatmap = np.maximum(conv @ pooled, 0)
    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()
    return heatmap.astype(np.float32), pred_index


def overlay_heatmap(image, heatmap, alpha=0.45):
    """Blend a small heatmap over a 28x28 grayscale image; returns RGB uint8."""
    from PIL import Image

    base = np.asarray(image, dtype=np.float32).reshape(28, 28)
    if base.max() <= 1.0:
        base = base * 255.0
    heat = np.asarray(
        Image.fromarray((np.clip(heatmap, 0, 1) * 255).astype(np.uint8)).resize(
            (28, 28), Image.BILINEAR
        ),
        dtype=np.float32,
    )
    # Simple red-yellow colormap without a matplotlib dependency.
    rgb = np.stack([heat, heat * heat / 255.0, np.zeros_like(heat)], axis=-1)
    gray = np.repeat(base[:, :, None], 3, axis=2)
    blended = (1 - alpha) * gray + alpha * rgb
    return np.clip(blended, 0, 255).astype(np.uint8)
