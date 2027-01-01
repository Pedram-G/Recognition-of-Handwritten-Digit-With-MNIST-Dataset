"""Error analysis + Grad-CAM figure for the shipped best model."""

import json
from pathlib import Path

import keras
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mnist_cnn.data import load_data
from mnist_cnn.error_analysis import summarize_errors
from mnist_cnn.gradcam import make_gradcam_heatmap, overlay_heatmap

root = Path(__file__).resolve().parents[1]
model = keras.models.load_model(root / "results/best_model.keras")
_, x_test, _, y_test = load_data()
probabilities = model.predict(x_test, verbose=0)
y_true = np.argmax(y_test, axis=1)
y_pred = np.argmax(probabilities, axis=1)
summary = summarize_errors(y_true, y_pred, probabilities)
(root / "results/error_analysis.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))

# Figure: 8 correct (top, Grad-CAM) + 8 errors (bottom)
correct = np.where(y_true == y_pred)[0][:8]
errors = np.where(y_true != y_pred)[0][:8]
fig, axes = plt.subplots(4, 8, figsize=(12, 6))
for col, idx in enumerate(correct):
    heat, _ = make_gradcam_heatmap(model, x_test[idx : idx + 1])
    axes[0, col].imshow(x_test[idx, :, :, 0], cmap="gray")
    axes[0, col].set_title(f"true {y_true[idx]}", fontsize=9)
    axes[1, col].imshow(overlay_heatmap(x_test[idx, :, :, 0], heat))
    axes[1, col].set_title("Grad-CAM", fontsize=9)
for col, idx in enumerate(errors):
    heat, _ = make_gradcam_heatmap(model, x_test[idx : idx + 1])
    axes[2, col].imshow(x_test[idx, :, :, 0], cmap="gray")
    axes[2, col].set_title(f"{y_true[idx]}->{y_pred[idx]}", fontsize=9, color="red")
    axes[3, col].imshow(overlay_heatmap(x_test[idx, :, :, 0], heat))
    axes[3, col].set_title("Grad-CAM", fontsize=9)
for ax in axes.ravel():
    ax.axis("off")
fig.suptitle("Correct predictions (top) and errors (bottom) with Grad-CAM")
fig.tight_layout()
out = root / "figures/gradcam_errors.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=150)
print("saved", out)
