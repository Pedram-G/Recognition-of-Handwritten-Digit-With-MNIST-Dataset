"""Predict the digit in an image with the trained best model.

MNIST digits are light strokes on a dark background. For a photo or scan
of dark ink on light paper, pass --invert.

Example:
    mnist-predict path/to/digit.png
    mnist-predict path/to/digit.png --invert --model results/best_model.keras
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def _default_model_path():
    """Locate results/best_model.keras from the repo root or the package."""
    candidates = [
        Path.cwd() / "results" / "best_model.keras",
        Path(__file__).resolve().parents[2] / "results" / "best_model.keras",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


DEFAULT_MODEL_PATH = _default_model_path()
IMAGE_SIZE = (28, 28)


def preprocess_image(image, invert=False):
    """Return an image as a (1, 28, 28, 1) float32 array scaled to [0, 1].

    Accepts a file path, a PIL Image, or a NumPy array (grayscale or
    colour, uint8 or float). Colour/alpha images are flattened onto a
    white background and converted to grayscale before resizing.
    """
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            pil_image = opened.copy()
    elif isinstance(image, Image.Image):
        pil_image = image
    else:
        array = np.asarray(image)
        if array.dtype != np.uint8:
            scale = 255.0 if array.max() <= 1.0 else 1.0
            array = np.clip(array * scale, 0, 255).astype(np.uint8)
        pil_image = Image.fromarray(array)

    if pil_image.mode in ("RGBA", "LA", "P"):
        pil_image = pil_image.convert("RGBA")
        background = Image.new("RGBA", pil_image.size, (255, 255, 255, 255))
        pil_image = Image.alpha_composite(background, pil_image)
    grayscale = pil_image.convert("L").resize(IMAGE_SIZE, Image.LANCZOS)

    pixels = np.asarray(grayscale, dtype=np.float32) / 255.0
    if invert:
        pixels = 1.0 - pixels
    return pixels.reshape(1, *IMAGE_SIZE, 1)


def predict_digit(model, image, invert=False):
    """Return (predicted digit, class probabilities) for one image."""
    probabilities = np.asarray(model.predict(preprocess_image(image, invert=invert)))
    probabilities = probabilities.reshape(-1)
    return int(np.argmax(probabilities)), probabilities


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to the digit image.")
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Trained model to load (default: results/best_model.keras).",
    )
    parser.add_argument(
        "--invert",
        action="store_true",
        help="Invert colours first (for dark ink on light paper).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    # Imported lazily so preprocessing can be unit-tested without Keras.
    import keras

    model = keras.models.load_model(args.model)
    digit, probabilities = predict_digit(model, args.image, invert=args.invert)
    print(f"Predicted digit: {digit}")
    print("Class probabilities:")
    for label, probability in enumerate(probabilities):
        print(f"  {label}: {probability:.4f}")


if __name__ == "__main__":
    main()
