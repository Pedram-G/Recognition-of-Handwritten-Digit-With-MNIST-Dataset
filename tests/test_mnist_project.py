"""Unit tests that do not require training a model."""

from types import SimpleNamespace

import numpy as np
import pytest

from mnist_cnn.data import preprocess_images
from mnist_cnn.reporting import build_results_rows, format_results_table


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
    from mnist_cnn.models import create_models

    models = create_models()
    assert len(models) == 6
    assert [m.name for m in models] == [f"case_{i}" for i in range(1, 7)]
    assert all(m.output_shape == (None, 10) for m in models)


def test_confusion_matrix_counts():
    from mnist_cnn.evaluate import confusion_matrix

    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]
    matrix = confusion_matrix(y_true, y_pred, num_classes=3)
    assert matrix.tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    assert matrix.sum() == len(y_true)


def test_confusion_matrix_rejects_bad_labels():
    from mnist_cnn.evaluate import confusion_matrix

    with pytest.raises(ValueError):
        confusion_matrix([0, 1], [0], num_classes=3)
    with pytest.raises(ValueError):
        confusion_matrix([0, 3], [0, 1], num_classes=3)


def test_classification_report_per_class_metrics():
    from mnist_cnn.evaluate import classification_report

    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]
    report = classification_report(y_true, y_pred, num_classes=3)
    assert report["accuracy"] == pytest.approx(4 / 6, abs=1e-4)
    assert report["per_class"]["1"]["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert report["per_class"]["1"]["recall"] == 1.0
    assert report["per_class"]["2"]["support"] == 2
    assert report["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]


def test_preprocess_image_shape_range_and_invert():
    from mnist_cnn.predict import preprocess_image

    image = np.zeros((56, 56), dtype=np.uint8)
    image[14:42, 14:42] = 255
    processed = preprocess_image(image)
    assert processed.shape == (1, 28, 28, 1)
    assert processed.dtype == np.float32
    assert processed.min() == 0.0
    assert processed.max() == 1.0
    inverted = preprocess_image(image, invert=True)
    assert np.allclose(inverted, 1.0 - processed)


def test_preprocess_image_colour_array():
    from mnist_cnn.predict import preprocess_image

    processed = preprocess_image(np.full((10, 10, 3), 255, dtype=np.uint8))
    assert processed.shape == (1, 28, 28, 1)
    assert np.allclose(processed, 1.0)


def test_predict_digit_with_fake_model():
    from mnist_cnn.predict import predict_digit

    class FakeModel:
        def predict(self, batch):
            assert batch.shape == (1, 28, 28, 1)
            return np.array(
                [[0.1, 0.05, 0.05, 0.7, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01]]
            )

    digit, probabilities = predict_digit(
        FakeModel(), np.zeros((28, 28), dtype=np.uint8)
    )
    assert digit == 3
    assert probabilities.shape == (10,)
    assert probabilities[3] == pytest.approx(0.7)


def test_top_confusions_and_error_summary():
    from mnist_cnn.error_analysis import summarize_errors, top_confusions

    y_true = [9, 9, 9, 4, 7]
    y_pred = [4, 4, 9, 9, 7]
    assert top_confusions(y_true, y_pred)[0] == {
        "true": 9,
        "predicted": 4,
        "count": 2,
    }
    summary = summarize_errors(y_true, y_pred)
    assert summary["errors"] == 3
    assert summary["errors_by_true_class"]["9"] == 2


def test_multiseed_summarize_sample_std():
    from mnist_cnn.multiseed import summarize

    result = summarize([0.99, 0.98, 1.0])
    assert result["mean"] == pytest.approx(0.99)
    assert result["sample_std"] == pytest.approx(0.01)


def test_overlay_heatmap_shape():
    from mnist_cnn.gradcam import overlay_heatmap

    image = np.zeros((28, 28), dtype=np.float32)
    heatmap = np.linspace(0, 1, 49, dtype=np.float32).reshape(7, 7)
    overlay = overlay_heatmap(image, heatmap)
    assert overlay.shape == (28, 28, 3)
    assert overlay.dtype == np.uint8


def test_gradcam_heatmap_range():
    pytest.importorskip("keras")
    from mnist_cnn.gradcam import make_gradcam_heatmap
    from mnist_cnn.models import ARCHITECTURES, build_model

    model = build_model("case_2", ARCHITECTURES["case_2"])
    heatmap, pred = make_gradcam_heatmap(model, np.zeros((1, 28, 28, 1), np.float32))
    assert heatmap.shape == (11, 11)
    assert 0.0 <= heatmap.min() <= heatmap.max() <= 1.0
    assert 0 <= pred <= 9
