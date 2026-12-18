"""Evaluation pipeline and metrics computation for EuroSAT classification.

Evaluates trained model weights on the untouched 20% EuroSAT test split
(``train[60%:80%]``), computes comprehensive overall and per-class metrics,
generates a properly row-normalized confusion matrix (fixing the column-sum
normalization bug in the original notebook), and saves structured JSON results
distinct from the original notebook's recorded baseline metrics.

Usage (Google Colab or Python 3.10–3.12 environment):
    python -m src.evaluate
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src import config
from src.model import load_trained_model


def compute_confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    num_classes: int = config.NUM_CLASSES,
) -> List[List[int]]:
    """Compute a raw integer confusion matrix of shape ``[num_classes][num_classes]``.

    Rows represent true labels and columns represent predicted labels.

    Args:
        y_true: Ground-truth integer class indices.
        y_pred: Predicted integer class indices.
        num_classes: Total number of classes.

    Returns:
        2D list of integer counts.

    Raises:
        ValueError: If lengths mismatch, inputs are empty, or indices are out of range.
    """
    true_list = [int(v) for v in y_true]
    pred_list = [int(v) for v in y_pred]

    if len(true_list) != len(pred_list):
        raise ValueError(
            f"y_true ({len(true_list)}) and y_pred ({len(pred_list)}) must have the same length."
        )
    if not true_list:
        raise ValueError("Cannot compute confusion matrix from empty predictions.")

    matrix: List[List[int]] = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for t_idx, p_idx in zip(true_list, pred_list):
        if not (0 <= t_idx < num_classes) or not (0 <= p_idx < num_classes):
            raise ValueError(
                f"Label indices must be in [0, {num_classes - 1}], got true={t_idx}, pred={p_idx}."
            )
        matrix[t_idx][p_idx] += 1
    return matrix


def normalize_confusion_matrix(
    raw_matrix: Sequence[Sequence[int | float]],
) -> List[List[float]]:
    """Row-normalize a confusion matrix so each true-class row sums to 1.0.

    Note:
        This fixes the bug in the original notebook (Cell 22), which divided
        by ``cmn.sum(axis=0)[:, np.newaxis]`` (column sums across rows) rather
        than row sums. Dividing each row by its row sum produces true-class
        recall proportions along the diagonal. Rows with zero support stay 0.0.
    """
    normalized: List[List[float]] = []
    for row in raw_matrix:
        row_total = float(sum(row))
        if row_total <= 0.0:
            normalized.append([0.0 for _ in row])
        else:
            normalized.append([float(cell) / row_total for cell in row])
    return normalized


def compute_evaluation_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str] = config.EUROSAT_CLASSES,
) -> Dict[str, Any]:
    """Compute overall, per-class, and confusion-matrix metrics from predictions.

    Computes exact accuracy, macro/weighted precision, recall, and F1-score,
    per-class precision/recall/F1/support, and raw + row-normalized confusion
    matrices without requiring external packages at runtime.

    Args:
        y_true: Ground-truth integer class indices.
        y_pred: Predicted integer class indices.
        class_names: Ordered sequence of class names matching indices ``0..N-1``.

    Returns:
        Dictionary containing overall metrics, per-class metrics, and
        confusion matrix arrays.
    """
    num_classes = len(class_names)
    raw_cm = compute_confusion_matrix(y_true, y_pred, num_classes=num_classes)
    norm_cm = normalize_confusion_matrix(raw_cm)

    total_samples = sum(sum(row) for row in raw_cm)
    total_correct = sum(raw_cm[i][i] for i in range(num_classes))
    accuracy = float(total_correct) / float(total_samples)

    per_class: Dict[str, Dict[str, Any]] = {}
    precisions: List[float] = []
    recalls: List[float] = []
    f1s: List[float] = []
    supports: List[int] = []

    for idx, code in enumerate(class_names):
        tp = raw_cm[idx][idx]
        support = sum(raw_cm[idx])  # TP + FN
        predicted_total = sum(raw_cm[r][idx] for r in range(num_classes))  # TP + FP

        precision = float(tp) / float(predicted_total) if predicted_total > 0 else 0.0
        recall = float(tp) / float(support) if support > 0 else 0.0
        f1 = (
            (2.0 * precision * recall) / (precision + recall)
            if (precision + recall) > 0.0
            else 0.0
        )

        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        supports.append(support)

        meta = config.CLASS_METADATA.get(code)
        per_class[code] = {
            "index": idx,
            "display_name": meta.display_name if meta else code,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "support": support,
        }

    macro_precision = sum(precisions) / float(num_classes)
    macro_recall = sum(recalls) / float(num_classes)
    macro_f1 = sum(f1s) / float(num_classes)

    weighted_precision = (
        sum(p * s for p, s in zip(precisions, supports)) / float(total_samples)
    )
    weighted_recall = (
        sum(r * s for r, s in zip(recalls, supports)) / float(total_samples)
    )
    weighted_f1 = (
        sum(f * s for f, s in zip(f1s, supports)) / float(total_samples)
    )

    return {
        "num_samples": total_samples,
        "overall": {
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "macro_precision": macro_precision,
            "macro_recall": macro_recall,
            "weighted_precision": weighted_precision,
            "weighted_recall": weighted_recall,
        },
        "per_class": per_class,
        "confusion_matrix": {
            "normalization": "true_row",
            "labels": list(class_names),
            "raw_counts": raw_cm,
            "normalized": norm_cm,
        },
    }


def build_evaluation_report(
    metrics_payload: Dict[str, Any],
    model_path: Path | str,
    dataset_split: str = config.TEST_SPLIT,
) -> Dict[str, Any]:
    """Wrap computed metrics into a structured report separate from baseline metrics."""
    return {
        "result_type": "reproduced_evaluation",
        "is_baseline": False,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": str(model_path),
        "dataset": {
            "name": config.TFDS_DATASET_NAME,
            "config": config.TFDS_DATASET_CONFIG,
            "split": dataset_split,
            "num_samples": metrics_payload["num_samples"],
        },
        "metrics": metrics_payload["overall"],
        "per_class_metrics": metrics_payload["per_class"],
        "confusion_matrix": metrics_payload["confusion_matrix"],
        "recorded_baseline_reference": config.RECORDED_BASELINE_METRICS,
    }


def save_evaluation_report(
    report: Dict[str, Any],
    output_path: Path = config.EVALUATION_METRICS_PATH,
) -> Path:
    """Write the evaluation report dictionary to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return output_path


def save_confusion_matrix_plot(
    normalized_cm: Sequence[Sequence[float]],
    class_names: Sequence[str] = config.EUROSAT_CLASSES,
    output_path: Path = config.CONFUSION_MATRIX_PATH,
    title: str = "Reproduced EuroSAT Test Set Confusion Matrix (Row-Normalized)",
) -> Path:
    """Render and save a clean heatmap of the row-normalized confusion matrix."""
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required to plot the confusion matrix."
        ) from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10.5, 9))
    try:
        import seaborn as sns  # type: ignore

        sns.heatmap(
            normalized_cm,
            annot=True,
            fmt=".2f",
            vmin=0.0,
            vmax=1.0,
            cmap="YlGnBu",
            xticklabels=list(class_names),
            yticklabels=list(class_names),
            ax=ax,
        )
    except ImportError:
        im = ax.imshow(normalized_cm, cmap="YlGnBu", vmin=0.0, vmax=1.0)
        fig.colorbar(im, ax=ax)
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(list(class_names), rotation=45, ha="right")
        ax.set_yticklabels(list(class_names))

    ax.set_title(title)
    ax.set_ylabel("True Land-Cover Class")
    ax.set_xlabel("Predicted Land-Cover Class")
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def evaluate_model_on_samples(
    model: Any,
    images: Any,
    labels: Sequence[int],
    model_path: Path | str = "in-memory-model",
    batch_size: int = config.BATCH_SIZE,
    output_json_path: Optional[Path] = config.EVALUATION_METRICS_PATH,
    confusion_matrix_path: Optional[Path] = config.CONFUSION_MATRIX_PATH,
) -> Dict[str, Any]:
    """Run batch prediction on test images/labels, compute metrics, and save outputs.

    Separating this helper from TFDS loading makes evaluation easy to test with
    mocked models and synthetic arrays.
    """
    try:
        raw_probs = model.predict(images, batch_size=batch_size, verbose=0)
    except TypeError:
        raw_probs = model.predict(images)

    # Convert softmax probability rows to argmax class indices without hard NumPy requirement
    predicted_indices: List[int] = []
    for row in raw_probs:
        row_vals = [float(x) for x in row]
        best_idx = max(range(len(row_vals)), key=lambda i: row_vals[i])
        predicted_indices.append(best_idx)

    metrics_payload = compute_evaluation_metrics(labels, predicted_indices)
    report = build_evaluation_report(metrics_payload, model_path=model_path)

    if output_json_path is not None:
        save_evaluation_report(report, output_path=output_json_path)

    if confusion_matrix_path is not None:
        save_confusion_matrix_plot(
            metrics_payload["confusion_matrix"]["normalized"],
            output_path=confusion_matrix_path,
        )

    return report


def evaluate_on_test_split(
    model_path: Optional[Path | str] = None,
    test_ds: Optional[Any] = None,
    ds_info: Optional[Any] = None,
    data_dir: Optional[Path | str] = None,
    output_json_path: Path = config.EVALUATION_METRICS_PATH,
    confusion_matrix_path: Path = config.CONFUSION_MATRIX_PATH,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Load trained weights and evaluate on the untouched EuroSAT test split.

    Args:
        model_path: Optional `.h5` weights path (defaults to searching
            ``models/satellite-classification.h5`` then ``results/``).
        test_ds: Optional preloaded TFDS test split.
        ds_info: Optional TFDS info object.
        data_dir: Optional TFDS cache directory.
        output_json_path: Destination JSON file for structured metrics.
        confusion_matrix_path: Destination PNG file for normalized confusion matrix.
        max_samples: Optional cap on test examples (defaults to all 5,400 samples).

    Returns:
        Structured evaluation report dictionary.
    """
    config.ensure_project_directories()
    # Load model first so missing weights fail fast without downloading TFDS data
    model = load_trained_model(model_path=model_path)
    resolved_model_path = config.resolve_model_path(model_path) or Path(str(model_path))

    try:
        import numpy as np  # type: ignore
    except ImportError as exc:
        raise ImportError("NumPy is required to evaluate on the EuroSAT test split.") from exc

    if test_ds is None or ds_info is None:
        from src.train import _import_tfds, verify_dataset_class_order

        tfds = _import_tfds()
        load_kwargs: Dict[str, Any] = {}
        if data_dir is not None:
            load_kwargs["data_dir"] = str(data_dir)
        _, ds_info = tfds.load(config.TFDS_DATASET_NAME, with_info=True, **load_kwargs)
        verify_dataset_class_order(ds_info)
        test_ds = tfds.load(
            config.TFDS_DATASET_NAME, split=config.TEST_SPLIT, **load_kwargs
        )

    n_test = (
        int(max_samples)
        if max_samples is not None
        else int(ds_info.splits["train"].num_examples * 0.2)
    )

    # Collect images and labels in a single pass so order is guaranteed identical
    images_list: List[Any] = []
    labels_list: List[int] = []
    for sample in test_ds.take(n_test):
        images_list.append(sample["image"])
        labels_list.append(int(sample["label"]))

    images = np.array(images_list)
    labels = np.array(labels_list, dtype=np.int64)

    report = evaluate_model_on_samples(
        model=model,
        images=images,
        labels=labels,
        model_path=resolved_model_path,
        output_json_path=output_json_path,
        confusion_matrix_path=confusion_matrix_path,
    )

    overall = report["metrics"]
    print(f"Evaluated {report['dataset']['num_samples']} test images:")
    print(f"  Accuracy:          {overall['accuracy']:.4f}")
    print(f"  Macro F1:          {overall['macro_f1']:.4f}")
    print(f"  Weighted F1:       {overall['weighted_f1']:.4f}")
    print(f"  Macro Precision:   {overall['macro_precision']:.4f}")
    print(f"  Macro Recall:      {overall['macro_recall']:.4f}")
    print(f"Saved JSON metrics to:       {output_json_path}")
    print(f"Saved confusion matrix to:   {confusion_matrix_path}")
    return report


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate trained EuroSAT model on the untouched 20% test split."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Optional path to trained .h5 weights file.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=config.EVALUATION_METRICS_PATH,
        help="Path to save evaluation JSON metrics.",
    )
    parser.add_argument(
        "--cm-plot",
        type=Path,
        default=config.CONFUSION_MATRIX_PATH,
        help="Path to save normalized confusion matrix PNG.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional TFDS cache directory.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entrypoint for evaluation."""
    args = _parse_args(argv)
    evaluate_on_test_split(
        model_path=args.model_path,
        data_dir=args.data_dir,
        output_json_path=args.output_json,
        confusion_matrix_path=args.cm_plot,
    )


if __name__ == "__main__":
    main()

