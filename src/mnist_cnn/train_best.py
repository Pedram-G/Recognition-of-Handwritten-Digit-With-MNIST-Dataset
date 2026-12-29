"""Train only the best architecture (case 2) and save it for inference.

Uses the same protocol as the six-model comparison in mnist_cnn.train
(15 epochs, batch size 100, seed 42, validation split 0.2 by default),
then writes to the output directory:

- best_model.keras            the trained model, loadable by mnist-predict
- confusion_matrix.png        test-set confusion matrix
- classification_report.json  per-class precision/recall/F1 and accuracy

Example:
    mnist-train-best --epochs 15 --batch-size 100 --seed 42 \
        --output-dir results
"""

import argparse
from pathlib import Path

import keras
import numpy as np

from mnist_cnn.data import load_data
from mnist_cnn.evaluate import (
    classification_report,
    confusion_matrix,
    plot_confusion_matrix,
    save_classification_report,
)
from mnist_cnn.models import ARCHITECTURES, build_model

BEST_CASE = "case_2"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--validation-split", type=float, default=0.2)
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed, fixed for reproducibility."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    return parser.parse_args()


def main():
    args = parse_args()
    keras.utils.set_random_seed(args.seed)

    X_train, X_test, Y_train, Y_test = load_data()
    config = ARCHITECTURES[BEST_CASE]
    print(f"=== {BEST_CASE}: {config['description']} ===")
    model = build_model(BEST_CASE, config)
    model.fit(
        X_train,
        Y_train,
        batch_size=args.batch_size,
        epochs=args.epochs,
        validation_split=args.validation_split,
    )
    test_loss, test_accuracy = model.evaluate(X_test, Y_test)

    y_true = np.argmax(Y_test, axis=1)
    y_pred = np.argmax(model.predict(X_test), axis=1)
    report = {
        "model": BEST_CASE,
        "architecture": config["description"],
        "protocol": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "validation_split": args.validation_split,
        },
        "test_loss": round(float(test_loss), 4),
        **classification_report(y_true, y_pred),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "best_model.keras"
    model.save(model_path)
    plot_path = plot_confusion_matrix(
        confusion_matrix(y_true, y_pred), args.output_dir / "confusion_matrix.png"
    )
    report_path = save_classification_report(
        report, args.output_dir / "classification_report.json"
    )

    print(f"\nTest loss: {test_loss:.4f}  Test accuracy: {test_accuracy * 100:.2f}%")
    print(f"Saved: {model_path}, {plot_path}, {report_path}")


if __name__ == "__main__":
    main()
