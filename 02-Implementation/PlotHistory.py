"""Plot training/validation accuracy for each model case."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe: figures are saved, not shown
import matplotlib.pyplot as plt  # noqa: E402


def Plot_History(net_history, output_path=None):
    """Plot accuracy curves; save to output_path if given, else show."""
    count = len(net_history)
    cols = 2
    rows = (count + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(10, 4 * rows), squeeze=False)
    fig.suptitle("Training and validation accuracy by model case")

    for i, history in enumerate(net_history):
        ax = axs[i // cols][i % cols]
        ax.set_title(f"Model case {i + 1}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.grid(True)
        ax.plot(history.history["accuracy"], "-o", label="train")
        ax.plot(history.history["val_accuracy"], "-o", label="validation")
        ax.legend()

    for j in range(count, rows * cols):
        axs[j // cols][j % cols].axis("off")

    fig.tight_layout()
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150)
    else:
        plt.show()
    plt.close(fig)
    return output_path
