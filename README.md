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

## Results

Measured on 2026-12-29 with the fixed code (normalized inputs, corrected
reporting), running the full protocol:
`python Main.py --epochs 15 --batch-size 100 --seed 42 --output-dir ../results`.

Environment: Python 3.12.3, TensorFlow 2.22.1 with Keras 3.16.0
(TensorFlow backend), NumPy 2.3.5, Matplotlib 3.11.2, CPU only
(AMD EPYC 9D25, 4 vCPUs), seed 42, 15 epochs, batch size 100,
validation split 0.2. Total training time was about 44 minutes.
Raw outputs are committed in [`results/`](results/) (`results.csv`,
`results.json`, `training_history.png`).

| Case | Architecture | Params | Best val acc % | Test loss | Test acc % |
|------|--------------|-------:|---------------:|----------:|-----------:|
| 1 | 2 conv blocks, 1 pool, dropout 0.25/0.5, dense 128 | 1,199,882 | 99.12 | 0.0334 | 99.10 |
| 2 | 2 conv blocks, pool each block, dropout 0.25/0.5, dense 128 | 225,034 | 99.15 | 0.0247 | 99.20 |
| 3 | 2 conv blocks, 1 pool, no dropout, dense 128 | 1,199,882 | 99.03 | 0.0442 | 99.01 |
| 4 | 2 conv blocks, pool each block, no dropout, dense 128 | 225,034 | 98.96 | 0.0448 | 98.89 |
| 5 | 2 conv blocks, 1 pool, no dropout, no dense hidden layer | 110,986 | 98.68 | 0.0614 | 98.75 |
| 6 | 2 conv blocks, pool each block, dense 128, dropout 0.25 | 225,034 | 99.19 | 0.0261 | 99.14 |

Case 2 (pooling after each conv block, dropout 0.25/0.5) reached the best
test accuracy (99.20%) and lowest test loss with about one fifth of the
parameters of the single-pool variants; case 6 had the best validation
accuracy (99.19%). Removing dropout (cases 3–5) consistently hurt
generalization despite higher final training accuracy.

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
03-Figures/           Figures from the original run (historical)
results/              Measured results (CSV/JSON) and accuracy curves
tests/                Unit tests for preprocessing and result reporting
```

## Notes and limitations

- Results depend on hardware and library versions; the fixed seed makes runs
  reproducible on the same environment, not bit-identical across machines.
- MNIST is a saturated benchmark; this project is an architecture ablation
  study, not a state-of-the-art claim.
- Figures in `03-Figures/` are historical, from the original run before the
  input-normalization and reporting fixes; the Results section above and
  `results/` hold the current numbers.

## License

MIT — see [LICENSE](LICENSE).
