"""Unit tests for Stage 4 dashboard helpers and app syntax (`app.py`)."""

from __future__ import annotations

import json
from pathlib import Path
import py_compile
import tempfile
import unittest

from src import config
from src.dashboard_helpers import (
    build_class_reference_rows,
    build_per_class_rows,
    build_probability_rows,
    get_evaluation_state,
    get_training_state,
    load_json_artifact,
)
from src.predict import format_prediction_result


class TestDashboardHelpers(unittest.TestCase):
    """Verify dashboard data loading, error handling, and chart row formatting."""

    def test_missing_evaluation_and_training_artifacts_report_pending(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            eval_state = get_evaluation_state(
                metrics_path=tmp / "missing_eval.json",
                cm_plot_path=tmp / "missing_cm.png",
            )
            train_state = get_training_state(
                history_path=tmp / "missing_history.json",
                curves_path=tmp / "missing_curves.png",
            )

        self.assertFalse(eval_state["available"])
        self.assertIsNone(eval_state["reproduced"])
        self.assertIn("Evaluation pending", eval_state["status_message"])
        self.assertEqual(
            eval_state["baseline"]["test_accuracy"],
            config.RECORDED_BASELINE_METRICS["test_accuracy"],
        )

        self.assertFalse(train_state["available"])
        self.assertIn("Training analytics pending", train_state["status_message"])

    def test_corrupted_json_returns_graceful_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_json = Path(tmpdir) / "bad.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            data, error = load_json_artifact(bad_json)

        self.assertIsNone(data)
        self.assertIsNotNone(error)
        self.assertIn("Unable to read", error)

    def test_valid_evaluation_and_training_json_load_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            eval_path = tmp / "evaluation_metrics.json"
            history_path = tmp / "training_history.json"

            eval_payload = {
                "result_type": "reproduced_evaluation",
                "is_baseline": False,
                "evaluated_at_utc": "2026-12-18T00:00:00+00:00",
                "model_path": "models/satellite-classification.h5",
                "dataset": {"num_samples": 5400},
                "metrics": {"accuracy": 0.95, "macro_f1": 0.94},
                "per_class_metrics": {
                    "Forest": {
                        "display_name": "Forest",
                        "precision": 0.96,
                        "recall": 0.97,
                        "f1_score": 0.965,
                        "support": 600,
                    }
                },
                "confusion_matrix": {"labels": ["Forest"], "normalized": [[1.0]]},
            }
            history_payload = {
                "epochs_configured": 5,
                "epochs_completed": 5,
                "batch_size": 64,
                "history": {"accuracy": [0.8, 0.9], "val_accuracy": [0.82, 0.91]},
            }
            eval_path.write_text(json.dumps(eval_payload), encoding="utf-8")
            history_path.write_text(json.dumps(history_payload), encoding="utf-8")

            eval_state = get_evaluation_state(metrics_path=eval_path, cm_plot_path=tmp / "none.png")
            train_state = get_training_state(history_path=history_path, curves_path=tmp / "none.png")

        self.assertTrue(eval_state["available"])
        self.assertFalse(eval_state["reproduced"]["is_baseline"])
        self.assertEqual(eval_state["reproduced"]["metrics"]["accuracy"], 0.95)
        self.assertEqual(len(eval_state["reproduced"]["per_class_rows"]), 1)
        self.assertEqual(eval_state["reproduced"]["per_class_rows"][0]["Code"], "Forest")

        self.assertTrue(train_state["available"])
        self.assertEqual(train_state["metadata"]["epochs_completed"], 5)

    def test_build_probability_rows_and_class_reference_rows(self) -> None:
        probs = [0.01] * 10
        probs[1] = 0.91  # Forest
        prediction = format_prediction_result(probs)

        prob_rows = build_probability_rows(prediction)
        self.assertEqual(len(prob_rows), 10)
        self.assertEqual(prob_rows[0]["Rank"], 1)
        self.assertEqual(prob_rows[0]["Class Code"], "Forest")
        self.assertAlmostEqual(prob_rows[0]["Confidence (%)"], 91.0, places=2)

        ref_rows = build_class_reference_rows()
        self.assertEqual(len(ref_rows), 10)
        self.assertEqual([r["Index"] for r in ref_rows], list(range(10)))

    def test_build_per_class_rows_preserves_eurosat_order(self) -> None:
        rows = build_per_class_rows(
            {
                "SeaLake": {"precision": 0.9, "recall": 0.9, "f1_score": 0.9, "support": 10},
                "AnnualCrop": {"precision": 0.8, "recall": 0.8, "f1_score": 0.8, "support": 12},
            }
        )
        self.assertEqual([r["Code"] for r in rows], ["AnnualCrop", "SeaLake"])

    def test_app_py_compiles_without_syntax_errors(self) -> None:
        app_path = config.PROJECT_ROOT / "app.py"
        py_compile.compile(str(app_path), doraise=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)

