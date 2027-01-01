# Handwritten Digit Recognition with MNIST: CNN Architecture Comparison

A controlled comparison of six convolutional neural network architectures for
handwritten digit recognition on the [MNIST dataset](https://www.kaggle.com/datasets/hojjatk/mnist-dataset),
following the reference article
[*Recognition of Handwritten Digit using Convolutional Neural Network in Python
with TensorFlow and Comparison of Performance for Various Hidden Layers*](https://ieeexplore.ieee.org/abstract/document/8975496).

[فارسی](README.fa.md)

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
`mnist-train --epochs 15 --batch-size 100 --seed 42 --output-dir results`.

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

![Training and validation accuracy by model case](results/training_history.png)

### Best model

Case 2 was retrained on its own with the same protocol (test accuracy
99.20%, test loss 0.0271) and saved as
[`results/best_model.keras`](results/best_model.keras) for inference.
Its test-set confusion matrix and per-class precision/recall/F1 are in
[`results/classification_report.json`](results/classification_report.json)
(macro-average F1 0.9919; the weakest digit is 9, with 98.02% recall —
most often confused with 4):

![Confusion matrix of the best model on the test set](results/confusion_matrix.png)

### Robustness, errors and deployment (v1.1.0)

- **Multi-seed:** retraining case 2 with seeds 42/1/7 (same protocol)
  gives test accuracy **99.12% ± 0.11%** (mean ± sample std;
  per-seed 99.20/99.16/98.99) and best validation accuracy
  99.17% ± 0.05% ([`results/multiseed.json`](results/multiseed.json)).
  The shipped `best_model.keras` remains the seed-42 model; no model
  was selected on the test set.
- **Error analysis:** the shipped model makes 80 errors in 10,000
  ([`results/error_analysis.json`](results/error_analysis.json)).
  Digit 9 accounts for 20 of them (9→4 is the top confusion, 8 cases),
  followed by 5 (12) and 8 (11). Mean confidence is 0.997 on correct
  predictions versus 0.778 on errors. Grad-CAM for correct predictions
  and errors (`scripts/error_analysis.py`):

![Grad-CAM for correct predictions and errors](figures/gradcam_errors.png)

- **ONNX:** `results/best_model.onnx` (883 KB) matches Keras to a max
  probability difference of 2.4e-07 on a 100-image batch. Mean latency
  on this CPU: single image 10.4 ms (ONNX Runtime) vs 76.4 ms (Keras
  `predict`, dominated by framework overhead); batch of 100: 19.9 ms
  vs 84.1 ms ([`results/onnx_benchmark.json`](results/onnx_benchmark.json)).
- **Demo:** a local Gradio sketchpad (`app.py`): draw a digit and get
  the top-3 predictions.

## How to run

Install the package (editable) from the repository root:

```bash
pip install -e .
```

Train and compare all six architectures:

```bash
mnist-train --epochs 15 --batch-size 100 --seed 42 --output-dir results
```

Useful options: `--validation-split`, `--output-dir`. Run
`mnist-train --help` for details. (`python -m mnist_cnn.train` works too.)

To retrain only the best architecture (case 2), save it as
`results/best_model.keras`, and regenerate the confusion matrix and
per-class classification report:

```bash
mnist-train-best --epochs 15 --batch-size 100 --seed 42 --output-dir results
```

To predict the digit in an image with the saved model (add `--invert`
for dark ink on light paper, since MNIST digits are light on dark):

```bash
mnist-predict path/to/digit.png
mnist-predict path/to/digit.png --invert
```

Multi-seed retraining, ONNX export/benchmark and the demo:

```bash
mnist-multiseed --seeds 42 1 7
pip install -e ".[onnx]" && mnist-export-onnx
pip install -e ".[demo]" && python app.py
python scripts/error_analysis.py
```

## Tests

```bash
pip install -e ".[dev]"
pytest
ruff check .
ruff format --check .
```

Linting/formatting use [Ruff](https://docs.astral.sh/ruff/) (configured in
`pyproject.toml`); `.pre-commit-config.yaml` runs the same checks on
commit, and Dependabot keeps dependencies and GitHub Actions up to date.

## Repository structure

```text
src/mnist_cnn/        Installable package
  data.py             MNIST loading and preprocessing
  models.py           The six CNN architectures
  train.py            Train and compare all six cases (mnist-train)
  train_best.py       Retrain case 2 and save it (mnist-train-best)
  evaluate.py         Confusion matrix and per-class report
  predict.py          Predict a digit from an image (mnist-predict)
  plotting.py         Training-history plots
  reporting.py        Result tables and CSV/JSON output
  multiseed.py        Multi-seed retraining (mnist-multiseed)
  onnx_tools.py       ONNX export + benchmark (mnist-export-onnx)
  gradcam.py          Grad-CAM heatmaps
  error_analysis.py   Top confusions and error summary
app.py                Gradio sketchpad demo (local)
scripts/              Error-analysis / Grad-CAM figure generation
figures/              Grad-CAM figure
results/              Measured results (CSV/JSON), accuracy curves,
                      confusion matrix, classification report, best model
tests/                Unit tests for preprocessing, metrics and reporting
pyproject.toml        Package metadata, entry points, Ruff configuration
```

## Notes and limitations

- Results depend on hardware and library versions; the fixed seed makes runs
  reproducible on the same environment, not bit-identical across machines.
- MNIST is a saturated benchmark; this project is an architecture ablation
  study, not a state-of-the-art claim.

## References

- Siddique, F., Sakib, S., & Siddique, M. A. B. "Recognition of
  Handwritten Digit using Convolutional Neural Network in Python with
  Tensorflow and Comparison of Performance for Various Hidden Layers."
  International University of Business Agriculture and Technology,
  Dhaka, Bangladesh. The architecture variants compared here follow
  this article.
- LeCun, Y., Cortes, C., & Burges, C. J. C. "The MNIST Database of
  Handwritten Digits." http://yann.lecun.com/exdb/mnist/

## License

MIT — see [LICENSE](LICENSE).
