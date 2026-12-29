"""Unit tests that do not require training a model."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "02-Implementation"))

from LoadData import preprocess_images  # noqa: E402
from PrintResult import build_results_rows, format_results_table  # noqa: E402


def test_preprocess_normalizes_and_reshapes():
    images = np.zeros((2, 28, 28), dtype=np.uint8)
    images[0, 0, 0] = 255
    processed = preprocess_images(images)
    assert processed.shape == (2, 28, 28, 1)
    assert processed.dtype == np.float32
    assert processed.max() == 1.0
    assert processed.min() == 0.0


def test_preprocess_rejects_wrong_shape():
    with pytest.raises(ValueError):
        preprocess_images(np.zeros((28, 28), dtype=np.uint8))


def test_results_rows_report_test_loss_as_loss_not_percent():
    history = SimpleNamespace(
        history={
            "accuracy": [0.90, 0.98],
            "val_accuracy": [0.91, 0.97],
        }
    )
    model = SimpleNamespace(name="case_1", count_params=lambda: 12345)
    rows = build_results_rows(
        [history], [(0.0312, 0.991)], [model], ["test architecture"], 100
    )
    assert rows[0]["test_loss"] == 0.0312
    assert rows[0]["test_accuracy_pct"] == 99.1
    assert rows[0]["best_val_epoch"] == 2
    assert "0.0312" in format_results_table(rows)


def test_six_architectures_build():
    pytest.importorskip("keras")
    from CreateModel import Create_Models

    models = Create_Models()
    assert len(models) == 6
    assert [m.name for m in models] == [f"case_{i}" for i in range(1, 7)]
    assert all(m.output_shape == (None, 10) for m in models)
