"""Multi-seed retraining of the best architecture (case 2).

Same protocol as mnist-train-best (15 epochs, batch 100, validation
split 0.2) repeated over several seeds; reports mean +/- sample std of
validation and test accuracy. The shipped best_model.keras remains the
seed-42 model; this run quantifies seed variance, it does not select a
model on the test set.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def summarize(values):
    """Mean and sample standard deviation (ddof=1)."""
    values = [float(v) for v in values]
    return {
        "mean": round(float(np.mean(values)), 6),
        "sample_std": round(float(np.std(values, ddof=1)), 6)
        if len(values) > 1
        else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 7])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--validation-split", type=float, default=0.2)
    parser.add_argument("--output", type=Path, default=Path("results/multiseed.json"))
    args = parser.parse_args()

    import keras

    from mnist_cnn.data import load_data
    from mnist_cnn.models import ARCHITECTURES, build_model

    x_train, x_test, y_train, y_test = load_data()
    runs = []
    for seed in args.seeds:
        keras.utils.set_random_seed(seed)
        model = build_model("case_2", ARCHITECTURES["case_2"])
        history = model.fit(
            x_train,
            y_train,
            batch_size=args.batch_size,
            epochs=args.epochs,
            validation_split=args.validation_split,
            verbose=0,
        )
        test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
        run = {
            "seed": seed,
            "best_val_accuracy": round(float(max(history.history["val_accuracy"])), 6),
            "test_loss": round(float(test_loss), 6),
            "test_accuracy": round(float(test_accuracy), 6),
        }
        runs.append(run)
        print(run, flush=True)
    result = {
        "architecture": "case_2",
        "protocol": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "validation_split": args.validation_split,
            "seeds": args.seeds,
        },
        "runs": runs,
        "best_val_accuracy": summarize([r["best_val_accuracy"] for r in runs]),
        "test_accuracy": summarize([r["test_accuracy"] for r in runs]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
