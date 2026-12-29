"""Train and compare the six CNN architectures on MNIST.

Example:
    mnist-train --epochs 15 --batch-size 100 --seed 42

Results are printed and saved to the output directory as results.csv,
results.json and training_history.png.
"""

import argparse
from pathlib import Path

import keras

from mnist_cnn.data import load_data
from mnist_cnn.models import ARCHITECTURES, create_models
from mnist_cnn.plotting import plot_history
from mnist_cnn.reporting import build_results_rows, print_result, save_results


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
    models = create_models()
    descriptions = [cfg["description"] for cfg in ARCHITECTURES.values()]

    histories = []
    test_results = []
    for model, description in zip(models, descriptions, strict=True):
        print(f"\n=== {model.name}: {description} ===")
        histories.append(
            model.fit(
                X_train,
                Y_train,
                batch_size=args.batch_size,
                epochs=args.epochs,
                validation_split=args.validation_split,
            )
        )
        test_results.append(model.evaluate(X_test, Y_test))

    rows = build_results_rows(
        histories, test_results, models, descriptions, args.batch_size
    )
    print_result(rows)
    csv_path, json_path = save_results(rows, args.output_dir)
    plot_path = plot_history(histories, args.output_dir / "training_history.png")
    print(f"\nSaved: {csv_path}, {json_path}, {plot_path}")


if __name__ == "__main__":
    main()
