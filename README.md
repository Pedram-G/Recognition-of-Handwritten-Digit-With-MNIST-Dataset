# Handwritten Digit Recognition with MNIST: CNN Architecture Comparison

A controlled comparison of six convolutional neural network architectures for
handwritten digit recognition on the [MNIST dataset](https://www.kaggle.com/datasets/hojjatk/mnist-dataset),
following the reference article
[*Recognition of Handwritten Digit using Convolutional Neural Network in Python
with TensorFlow and Comparison of Performance for Various Hidden Layers*](https://ieeexplore.ieee.org/abstract/document/8975496).

## What is compared

All six cases share the same backbone (Conv 32 → Conv 64, 3×3 kernels, ReLU,
Adam optimizer, categorical cross-entropy). They differ in pooling placement,
dropout, and the presence of a dense hidden layer:

| Case | Pooling | Dropout | Dense hidden layer |
|------|---------|---------|--------------------|
| 1 | after both conv blocks | 0.25 / 0.5 | 128 units |
| 2 | after each conv block | 0.25 / 0.5 | 128 units |
| 3 | after both conv blocks | none | 128 units |
| 4 | after each conv block | none | 128 units |
| 5 | after both conv blocks | none | none |
| 6 | after each conv block | 0.25 (dense) | 128 units |

## Method

- **Data:** 60,000 training and 10,000 test images (28×28 grayscale).
  Pixels are normalized to [0, 1]; labels are one-hot encoded.
- **Validation:** 20% of the training set is held out during training.
  The test set is used only for final evaluation.
- **Training:** 15 epochs, batch size 100, fixed random seed (42) by default.
- **Outputs:** per-case best validation accuracy, test loss and test accuracy
  are printed and saved as `results/results.csv` and `results/results.json`,
  with accuracy curves in `results/training_history.png`.

## How to run

```bash
pip install -r requirements.txt
cd 02-Implementation
python Main.py --epochs 15 --batch-size 100 --seed 42
```

Useful options: `--validation-split`, `--output-dir`. Run
`python Main.py --help` for details.

## Tests

```bash
pip install pytest
pytest
```

## Repository structure

```text
01-Reference Paper/   Reference article
02-Implementation/    LoadData, CreateModel, PlotHistory, PrintResult, Main
03-Figures/           Figures from the original run
tests/                Unit tests for preprocessing and result reporting
```

## Notes and limitations

- Results depend on hardware and library versions; the fixed seed makes runs
  reproducible on the same environment, not bit-identical across machines.
- MNIST is a saturated benchmark; this project is an architecture ablation
  study, not a state-of-the-art claim.
- Earlier figures in `03-Figures/` come from the original run, before input
  normalization and the reporting fixes; rerun `Main.py` for current numbers.

## License

MIT — see [LICENSE](LICENSE).
