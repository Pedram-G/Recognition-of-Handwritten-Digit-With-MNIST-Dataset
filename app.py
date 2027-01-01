"""Gradio demo: draw a digit, get the best model's prediction.

Local only: ``pip install -e ".[demo]"`` then ``python app.py``.
Draw white on black, as in MNIST (the sketchpad default is inverted
automatically when the border is bright).
"""

import numpy as np

from mnist_cnn.predict import DEFAULT_MODEL_PATH, predict_digit

_model = None


def _load_model():
    global _model
    if _model is None:
        import keras

        _model = keras.models.load_model(DEFAULT_MODEL_PATH)
    return _model


def predict_sketch(sketch):
    """Predict from a Gradio sketchpad value; returns a label dict."""
    if sketch is None:
        return {}
    image = sketch["composite"] if isinstance(sketch, dict) else sketch
    array = np.asarray(image)
    if array.ndim == 3:
        array = array[..., :3].mean(axis=2)
    # MNIST is light-on-dark; invert when the canvas border is bright.
    border = np.concatenate([array[0], array[-1], array[:, 0], array[:, -1]])
    invert = bool(border.mean() > 127)
    _, probabilities = predict_digit(
        _load_model(), array.astype(np.uint8), invert=invert
    )
    return {str(d): float(p) for d, p in enumerate(probabilities)}


def main():
    import gradio as gr

    demo = gr.Interface(
        fn=predict_sketch,
        inputs=gr.Sketchpad(label="Draw a digit"),
        outputs=gr.Label(num_top_classes=3, label="Prediction"),
        title="MNIST CNN digit recognition",
        description="Case-2 CNN (99.20% MNIST test accuracy). Draw a digit.",
    )
    demo.launch()


if __name__ == "__main__":
    main()
