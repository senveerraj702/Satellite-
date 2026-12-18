"""Pure-Python data loading and formatting helpers for the Streamlit dashboard.

Keeping artifact parsing, status checks, and table formatting out of `app.py`
makes the Streamlit UI cleaner and allows unit testing dashboard logic without
requiring Streamlit or TensorFlow to be installed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src import config
from src.predict import PredictionResult


def load_json_artifact(path: Path) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Safely load a JSON artifact from disk.

    Args:
        path: Path to a JSON file.

    Returns:
        Tuple ``(parsed_dict, error_message)``. When the file does not exist,
        returns ``(None, None)``. When the file exists but cannot be parsed,
        returns ``(None, error_message)``.
    """
    if not path.is_file():
        return None, None

    try:
        raw_text = path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"Unable to read {path.name}: {exc}"

    if not isinstance(data, dict):
        return None, f"Invalid format in {path.name}: expected a JSON object."

    return data, None


def build_per_class_rows(
    per_class_metrics: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Convert per-class metrics dictionary into sorted display rows."""
    rows: List[Dict[str, Any]] = []
    for code in config.EUROSAT_CLASSES:
        entry = per_class_metrics.get(code)
        if not entry:
            continue
        rows.append(
            {
                "Code": code,
                "Land-Cover Class": entry.get("display_name", code),
                "Precision": float(entry.get("precision", 0.0)),
                "Recall": float(entry.get("recall", 0.0)),
                "F1 Score": float(entry.get("f1_score", 0.0)),
                "Support": int(entry.get("support", 0)),
            }
        )
    return rows


def get_evaluation_state(
    metrics_path: Path = config.EVALUATION_METRICS_PATH,
    cm_plot_path: Path = config.CONFUSION_MATRIX_PATH,
) -> Dict[str, Any]:
    """Load reproduced evaluation state alongside historical baseline metrics.

    Never fabricates metrics when `evaluation_metrics.json` is missing.
    """
    data, error = load_json_artifact(metrics_path)
    cm_image = cm_plot_path if cm_plot_path.is_file() else None

    if error is not None:
        return {
            "available": False,
            "error": error,
            "status_message": error,
            "reproduced": None,
            "cm_image_path": cm_image,
            "baseline": dict(config.RECORDED_BASELINE_METRICS),
        }

    if data is None:
        return {
            "available": False,
            "error": None,
            "status_message": (
                "Evaluation pending: no reproduced test evaluation file was found at "
                f"`{metrics_path.relative_to(config.PROJECT_ROOT) if metrics_path.is_relative_to(config.PROJECT_ROOT) else metrics_path}`. "
                "Run `python -m src.evaluate` after placing or training `models/satellite-classification.h5`."
            ),
            "reproduced": None,
            "cm_image_path": cm_image,
            "baseline": dict(config.RECORDED_BASELINE_METRICS),
        }

    per_class_rows = build_per_class_rows(data.get("per_class_metrics", {}))
    return {
        "available": True,
        "error": None,
        "status_message": "Reproduced test-split evaluation loaded.",
        "reproduced": {
            "result_type": data.get("result_type", "reproduced_evaluation"),
            "is_baseline": bool(data.get("is_baseline", False)),
            "evaluated_at_utc": data.get("evaluated_at_utc"),
            "model_path": data.get("model_path"),
            "dataset": data.get("dataset", {}),
            "metrics": data.get("metrics", {}),
            "per_class_rows": per_class_rows,
            "confusion_matrix": data.get("confusion_matrix", {}),
        },
        "cm_image_path": cm_image,
        "baseline": dict(config.RECORDED_BASELINE_METRICS),
    }


def get_training_state(
    history_path: Path = config.TRAINING_HISTORY_PATH,
    curves_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load reproduced training history and training curve availability."""
    resolved_curves = curves_path or (config.RESULTS_DIR / "training_curves.png")
    curves_image = resolved_curves if resolved_curves.is_file() else None
    data, error = load_json_artifact(history_path)

    if error is not None:
        return {
            "available": False,
            "error": error,
            "status_message": error,
            "metadata": None,
            "history": {},
            "curves_image_path": curves_image,
        }

    if data is None:
        return {
            "available": False,
            "error": None,
            "status_message": (
                "Training analytics pending: no reproduced training history found at "
                "`results/training_history.json`. Run `python -m src.train` in Google Colab "
                "and copy the `results/` artifacts here."
            ),
            "metadata": None,
            "history": {},
            "curves_image_path": curves_image,
        }

    return {
        "available": True,
        "error": None,
        "status_message": "Reproduced training history loaded.",
        "metadata": {
            "trained_at_utc": data.get("trained_at_utc"),
            "epochs_configured": data.get("epochs_configured"),
            "epochs_completed": data.get("epochs_completed"),
            "batch_size": data.get("batch_size"),
            "checkpoint_path": data.get("checkpoint_path"),
            "is_baseline": bool(data.get("is_baseline", False)),
        },
        "history": data.get("history", {}),
        "curves_image_path": curves_image,
    }


def build_probability_rows(prediction: PredictionResult) -> List[Dict[str, Any]]:
    """Format all 10 class probabilities from a PredictionResult for charts/tables."""
    return [
        {
            "Rank": item.rank,
            "Class Code": item.class_code,
            "Land-Cover Class": item.display_name,
            "Probability": item.probability,
            "Confidence (%)": round(item.probability * 100.0, 2),
            "Color": item.color_hex,
            "Description": item.description,
        }
        for item in prediction.ranked_classes
    ]


def build_class_reference_rows() -> List[Dict[str, Any]]:
    """Return structured metadata rows for all 10 EuroSAT classes."""
    rows: List[Dict[str, Any]] = []
    for code in config.EUROSAT_CLASSES:
        meta = config.CLASS_METADATA[code]
        rows.append(
            {
                "Index": meta.index,
                "Class Code": meta.code,
                "Display Name": meta.display_name,
                "Description": meta.description,
            }
        )
    return rows

