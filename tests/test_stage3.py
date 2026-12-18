"""Unit tests for Stage 3 (`src/train.py` and `src/evaluate.py`).

All core training-pipeline orchestration, metrics calculation, confusion-matrix
row normalization, JSON report formatting, and missing-weights guards run using
mocked datasets/models in Python's standard library. Plot-rendering tests run
automatically when `matplotlib` is installed.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

from src import config
from src.evaluate import (
    build_evaluation_report,
    compute_confusion_matrix,
    compute_evaluation_metrics,
    evaluate_model_on_samples,
    evaluate_on_test_split,
    normalize_confusion_matrix,
    save_confusion_matrix_plot,
    save_evaluation_report,
)
from src.model import ModelWeightsNotFoundError
from src.train import (
    build_training_callbacks,
    prepare_for_training,
    save_training_curves,
    save_training_history,
    verify_dataset_class_order,
)

HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None


class _FakeDataset:
    """Chainable mock mimicking tf.data.Dataset transformations."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []
        self.map_fn = None

    def cache(self, *args: object) -> "_FakeDataset":
        self.calls.append(("cache", args))
        return self

    def map(self, fn: object) -> "_FakeDataset":
        self.calls.append(("map", fn))
        self.map_fn = fn
        return self

    def shuffle(self, buffer_size: int) -> "_FakeDataset":
        self.calls.append(("shuffle", buffer_size))
        return self

    def repeat(self) -> "_FakeDataset":
        self.calls.append(("repeat", None))
        return self

    def batch(self, batch_size: int) -> "_FakeDataset":
        self.calls.append(("batch", batch_size))
        return self

    def prefetch(self, buffer_size: object) -> "_FakeDataset":
        self.calls.append(("prefetch", buffer_size))
        return self


class TestTrainingPipeline(unittest.TestCase):
    """Verify training setup, preprocessing parity, callbacks, and history export."""

    def test_verify_dataset_class_order_accepts_exact_and_rejects_mismatch(self) -> None:
        good_info = types.SimpleNamespace(
            features={"label": types.SimpleNamespace(names=list(config.EUROSAT_CLASSES))}
        )
        self.assertEqual(verify_dataset_class_order(good_info), list(config.EUROSAT_CLASSES))

        swapped = list(reversed(config.EUROSAT_CLASSES))
        bad_info = types.SimpleNamespace(
            features={"label": types.SimpleNamespace(names=swapped)}
        )
        with self.assertRaises(ValueError):
            verify_dataset_class_order(bad_info)

    def test_prepare_for_training_preserves_raw_pixels_and_pipeline_order(self) -> None:
        fake_tf = types.SimpleNamespace(
            one_hot=lambda label, depth: (label, depth),
            data=types.SimpleNamespace(AUTOTUNE="AUTO"),
        )
        fake_ds = _FakeDataset()

        prepared = prepare_for_training(
            fake_ds,
            cache=True,
            batch_size=64,
            shuffle_buffer_size=1000,
            num_classes=10,
            tf_module=fake_tf,
        )

        self.assertIs(prepared, fake_ds)
        call_names = [name for name, _ in fake_ds.calls]
        self.assertEqual(
            call_names,
            ["cache", "map", "shuffle", "repeat", "batch", "prefetch"],
        )

        # Verify map preserves raw image values (no /255.0 normalization)
        raw_image = [[[255, 128, 0]]]
        mapped_img, mapped_label = fake_ds.map_fn({"image": raw_image, "label": 3})
        self.assertIs(mapped_img, raw_image)
        self.assertEqual(mapped_label, (3, 10))

    def test_build_training_callbacks_targets_models_checkpoint(self) -> None:
        fake_checkpoint = mock.MagicMock(name="ModelCheckpointInstance")
        fake_tf = types.SimpleNamespace(
            keras=types.SimpleNamespace(
                callbacks=types.SimpleNamespace(
                    ModelCheckpoint=mock.MagicMock(return_value=fake_checkpoint)
                )
            )
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "models" / "satellite-classification.h5"
            callbacks = build_training_callbacks(checkpoint_path=ckpt_path, tf_module=fake_tf)

        self.assertEqual(callbacks, [fake_checkpoint])
        fake_tf.keras.callbacks.ModelCheckpoint.assert_called_once_with(
            filepath=str(ckpt_path),
            save_best_only=True,
            monitor="val_loss",
            verbose=1,
        )

    def test_save_training_history_writes_reproduced_metadata(self) -> None:
        sample_history = {
            "loss": [0.42, 0.21],
            "accuracy": [0.85, 0.93],
            "val_loss": [0.30, 0.19],
            "val_accuracy": [0.89, 0.94],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "training_history.json"
            saved = save_training_history(
                sample_history,
                output_path=out_path,
                epochs=2,
                batch_size=64,
                model_path=Path("models/satellite-classification.h5"),
            )
            data = json.loads(saved.read_text(encoding="utf-8"))

        self.assertEqual(data["result_type"], "reproduced_training")
        self.assertFalse(data["is_baseline"])
        self.assertEqual(data["epochs_completed"], 2)
        self.assertEqual(data["history"]["val_accuracy"], [0.89, 0.94])


class TestEvaluationMetricsAndConfusionMatrix(unittest.TestCase):
    """Verify exact metrics computation, row-normalization, and report structure."""

    def test_confusion_matrix_row_normalization_sums_rows_to_one(self) -> None:
        # 3-class asymmetric example to ensure row sums (not column sums) are used
        y_true = [0, 0, 0, 0, 1, 1, 2]
        y_pred = [0, 0, 0, 1, 1, 2, 2]

        raw = compute_confusion_matrix(y_true, y_pred, num_classes=3)
        self.assertEqual(
            raw,
            [
                [3, 1, 0],  # row sum = 4
                [0, 1, 1],  # row sum = 2
                [0, 0, 1],  # row sum = 1
            ],
        )

        norm = normalize_confusion_matrix(raw)
        self.assertAlmostEqual(norm[0][0], 0.75, places=6)
        self.assertAlmostEqual(norm[0][1], 0.25, places=6)
        self.assertAlmostEqual(norm[1][1], 0.50, places=6)
        self.assertAlmostEqual(norm[1][2], 0.50, places=6)
        self.assertAlmostEqual(norm[2][2], 1.00, places=6)
        for row in norm:
            self.assertAlmostEqual(sum(row), 1.0, places=6)

    def test_normalize_confusion_matrix_handles_zero_support_row(self) -> None:
        norm = normalize_confusion_matrix([[2, 0], [0, 0]])
        self.assertEqual(norm, [[1.0, 0.0], [0.0, 0.0]])

    def test_compute_evaluation_metrics_matches_hand_calculated_values(self) -> None:
        # 3 classes: A, B, C
        # y_true = [0, 0, 1, 1, 2] -> supports: A=2, B=2, C=1 (total=5)
        # y_pred = [0, 1, 1, 1, 2] -> correct: 4/5 = 0.80
        # Class A: TP=1, FP=0, FN=1 -> P=1.0, R=0.5, F1=2/3
        # Class B: TP=2, FP=1, FN=0 -> P=2/3, R=1.0, F1=0.8
        # Class C: TP=1, FP=0, FN=0 -> P=1.0, R=1.0, F1=1.0
        y_true = [0, 0, 1, 1, 2]
        y_pred = [0, 1, 1, 1, 2]
        metrics = compute_evaluation_metrics(y_true, y_pred, class_names=["A", "B", "C"])

        overall = metrics["overall"]
        self.assertEqual(metrics["num_samples"], 5)
        self.assertAlmostEqual(overall["accuracy"], 0.8, places=6)
        self.assertAlmostEqual(overall["macro_precision"], (1.0 + 2 / 3 + 1.0) / 3, places=6)
        self.assertAlmostEqual(overall["macro_recall"], (0.5 + 1.0 + 1.0) / 3, places=6)
        self.assertAlmostEqual(overall["macro_f1"], (2 / 3 + 0.8 + 1.0) / 3, places=6)
        self.assertAlmostEqual(
            overall["weighted_f1"],
            (2 * (2 / 3) + 2 * 0.8 + 1 * 1.0) / 5,
            places=6,
        )
        self.assertEqual(metrics["per_class"]["A"]["support"], 2)
        self.assertAlmostEqual(metrics["per_class"]["B"]["precision"], 2 / 3, places=6)

    def test_evaluate_model_on_samples_with_mocked_model_saves_json(self) -> None:
        mock_model = mock.MagicMock()
        # 10 EuroSAT classes, 3 test samples: indices 0, 1, 9
        row0 = [0.9] + [0.01] * 9
        row1 = [0.01, 0.9] + [0.01] * 8
        row9 = [0.01] * 9 + [0.9]
        mock_model.predict.return_value = [row0, row1, row9]

        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "evaluation_metrics.json"
            report = evaluate_model_on_samples(
                model=mock_model,
                images=[[[0]], [[0]], [[0]]],
                labels=[0, 1, 9],
                model_path="models/mock.h5",
                output_json_path=out_json,
                confusion_matrix_path=None,  # Skip PNG plot in non-matplotlib check
            )
            saved = json.loads(out_json.read_text(encoding="utf-8"))

        self.assertEqual(saved["result_type"], "reproduced_evaluation")
        self.assertFalse(saved["is_baseline"])
        self.assertAlmostEqual(saved["metrics"]["accuracy"], 1.0, places=6)
        self.assertEqual(
            saved["recorded_baseline_reference"]["test_accuracy"],
            config.RECORDED_BASELINE_METRICS["test_accuracy"],
        )
        self.assertEqual(report["dataset"]["num_samples"], 3)

    def test_evaluate_on_test_split_raises_when_weights_missing(self) -> None:
        with mock.patch("src.config.resolve_model_path", return_value=None):
            with self.assertRaises(ModelWeightsNotFoundError):
                evaluate_on_test_split()


@unittest.skipUnless(HAS_MATPLOTLIB, "Requires matplotlib installed")
class TestStage3Plotting(unittest.TestCase):
    """Verify training curve and confusion matrix plotting when matplotlib is present."""

    def test_plots_save_non_empty_pngs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            curves_path = Path(tmpdir) / "training_curves.png"
            cm_path = Path(tmpdir) / "cm.png"

            save_training_curves(
                {
                    "loss": [0.4, 0.2],
                    "val_loss": [0.3, 0.15],
                    "accuracy": [0.85, 0.92],
                    "val_accuracy": [0.88, 0.94],
                },
                output_path=curves_path,
            )
            save_confusion_matrix_plot(
                [[1.0 if i == j else 0.0 for j in range(10)] for i in range(10)],
                output_path=cm_path,
            )
            self.assertGreater(curves_path.stat().st_size, 0)
            self.assertGreater(cm_path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

