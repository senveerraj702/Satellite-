"""Colab-ready training pipeline for EuroSAT Land-Cover Classification.

This script reproduces the original notebook's 60/20/20 EuroSAT data split,
raw RGB [0, 255] preprocessing, and EfficientNetV2-L transfer-learning setup,
while adding:
- Automatic directory creation (`models/`, `results/`).
- Keras 2 compatibility on TensorFlow 2.16+ / Google Colab (`TF_USE_LEGACY_KERAS=1`).
- Verification of the TFDS EuroSAT class-label order against `src/config.py`.
- Saving the best checkpoint to `models/satellite-classification.h5`.
- Exporting training history JSON and training/validation accuracy & loss curves.

Usage (Google Colab or Python 3.10–3.12 environment):
    python -m src.train --epochs 5 --batch-size 64
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from src import config
from src.model import TensorFlowUnavailableError, _import_tf_dependencies, build_model


def _import_tfds() -> Any:
    """Import ``tensorflow_datasets`` with a clear error message if missing."""
    try:
        import tensorflow_datasets as tfds  # type: ignore
    except ImportError as exc:
        raise TensorFlowUnavailableError(
            "tensorflow-datasets is required to load EuroSAT splits. "
            "Install via `pip install tensorflow-datasets` or run in Google Colab."
        ) from exc
    return tfds


def verify_dataset_class_order(
    ds_info: Any,
    expected_classes: Sequence[str] = config.EUROSAT_CLASSES,
) -> List[str]:
    """Verify TFDS dataset label names match `config.EUROSAT_CLASSES` order.

    Args:
        ds_info: DatasetInfo object returned by ``tfds.load(..., with_info=True)``.
        expected_classes: Expected ordered tuple/list of class names.

    Returns:
        List of verified class names from ``ds_info``.

    Raises:
        ValueError: If dataset labels differ in count or ordering.
    """
    actual_classes = list(ds_info.features["label"].names)
    expected_list = list(expected_classes)
    if actual_classes != expected_list:
        raise ValueError(
            "EuroSAT dataset label order mismatch! "
            f"Expected {expected_list}, got {actual_classes}."
        )
    return actual_classes


def load_eurosat_splits(
    data_dir: Optional[UnionPath] = None,
) -> Tuple[Any, Any, Any, Any]:
    """Load the EuroSAT 60% train / 20% test / 20% validation TFDS splits.

    Args:
        data_dir: Optional TFDS directory (useful in Google Colab to cache
            downloads on Google Drive).

    Returns:
        Tuple ``(train_ds, test_ds, valid_ds, ds_info)``.
    """
    _import_tf_dependencies()
    tfds = _import_tfds()

    load_kwargs: Dict[str, Any] = {}
    if data_dir is not None:
        load_kwargs["data_dir"] = str(data_dir)

    _, ds_info = tfds.load(config.TFDS_DATASET_NAME, with_info=True, **load_kwargs)
    verify_dataset_class_order(ds_info)

    train_ds = tfds.load(
        config.TFDS_DATASET_NAME, split=config.TRAIN_SPLIT, **load_kwargs
    )
    test_ds = tfds.load(
        config.TFDS_DATASET_NAME, split=config.TEST_SPLIT, **load_kwargs
    )
    valid_ds = tfds.load(
        config.TFDS_DATASET_NAME, split=config.VAL_SPLIT, **load_kwargs
    )
    return train_ds, test_ds, valid_ds, ds_info


UnionPath = Path | str


def prepare_for_training(
    dset: Any,
    cache: bool | str = True,
    batch_size: int = config.BATCH_SIZE,
    shuffle_buffer_size: int = config.SHUFFLE_BUFFER_SIZE,
    num_classes: int = config.NUM_CLASSES,
    tf_module: Optional[Any] = None,
) -> Any:
    """Prepare a TFDS EuroSAT split matching the original notebook pipeline.

    Preserves raw ``d["image"]`` pixel scale (``[0, 255]``) and applies
    one-hot label encoding, caching, shuffling, infinite repeating, batching,
    and background prefetching.

    Args:
        dset: Unbatched TFDS dataset yielding ``{"image": ..., "label": ...}``.
        cache: True for in-memory cache, string path for file cache, or False.
        batch_size: Mini-batch size (default 64).
        shuffle_buffer_size: Shuffle buffer size (default 1000).
        num_classes: Number of land-cover classes (default 10).
        tf_module: Optional TensorFlow module (helpful for dependency injection in tests).

    Returns:
        Prepared ``tf.data.Dataset`` yielding ``(image_batch, one_hot_labels)``.
    """
    tf = tf_module if tf_module is not None else _import_tf_dependencies()[0]

    if cache:
        if isinstance(cache, str):
            dset = dset.cache(cache)
        else:
            dset = dset.cache()

    # Preserve original notebook preprocessing: raw image tensor + one-hot label
    dset = dset.map(lambda d: (d["image"], tf.one_hot(d["label"], num_classes)))
    dset = dset.shuffle(buffer_size=shuffle_buffer_size)
    dset = dset.repeat()
    dset = dset.batch(batch_size)

    autotune = getattr(
        tf.data,
        "AUTOTUNE",
        getattr(getattr(tf.data, "experimental", None), "AUTOTUNE", -1),
    )
    dset = dset.prefetch(buffer_size=autotune)
    return dset


def build_training_callbacks(
    checkpoint_path: Path = config.DEFAULT_MODEL_PATH,
    tf_module: Optional[Any] = None,
) -> List[Any]:
    """Create Keras callbacks for saving the best validation-loss checkpoint.

    Args:
        checkpoint_path: Destination ``.h5`` path (default:
            ``models/satellite-classification.h5``).
        tf_module: Optional TensorFlow module for testing.

    Returns:
        List of Keras callbacks.
    """
    tf = tf_module if tf_module is not None else _import_tf_dependencies()[0]
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    model_checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(checkpoint_path),
        save_best_only=True,
        monitor="val_loss",
        verbose=1,
    )
    return [model_checkpoint]


def normalize_history_dict(raw_history: Dict[str, Iterable[Any]]) -> Dict[str, List[float]]:
    """Convert Keras ``history.history`` values into plain JSON-serializable floats."""
    return {
        key: [float(value) for value in values]
        for key, values in raw_history.items()
    }


def save_training_history(
    history_dict: Dict[str, Iterable[Any]],
    output_path: Path = config.TRAINING_HISTORY_PATH,
    epochs: int = config.EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    model_path: Path = config.DEFAULT_MODEL_PATH,
) -> Path:
    """Persist reproduced training history to JSON with run metadata."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean_history = normalize_history_dict(history_dict)

    payload: Dict[str, Any] = {
        "result_type": "reproduced_training",
        "is_baseline": False,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_url": config.TFHUB_MODEL_URL,
        "input_shape": list(config.INPUT_SHAPE),
        "epochs_configured": int(epochs),
        "epochs_completed": len(clean_history.get("loss", [])),
        "batch_size": int(batch_size),
        "checkpoint_path": str(model_path),
        "history": clean_history,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def save_training_curves(
    history_dict: Dict[str, Iterable[Any]],
    output_path: Optional[Path] = None,
) -> Path:
    """Plot and save side-by-side training/validation accuracy and loss curves.

    Args:
        history_dict: Dictionary containing ``loss``, ``val_loss``,
            ``accuracy``, and ``val_accuracy`` lists.
        output_path: Target PNG file path (defaults to
            ``results/training_curves.png``).

    Returns:
        Path to the saved figure.
    """
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required to save training curves. Install via `pip install matplotlib`."
        ) from exc

    target_path = output_path or (config.RESULTS_DIR / "training_curves.png")
    target_path.parent.mkdir(parents=True, exist_ok=True)

    clean = normalize_history_dict(history_dict)
    num_epochs = len(clean.get("loss", []) or clean.get("accuracy", []))
    epochs_axis = list(range(1, num_epochs + 1))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Accuracy subplot
    if "accuracy" in clean:
        axes[0].plot(epochs_axis, clean["accuracy"], marker="o", label="Train Accuracy")
    if "val_accuracy" in clean:
        axes[0].plot(epochs_axis, clean["val_accuracy"], marker="s", label="Validation Accuracy")
    axes[0].set_title("Training vs. Validation Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    # Loss subplot
    if "loss" in clean:
        axes[1].plot(epochs_axis, clean["loss"], marker="o", label="Train Loss")
    if "val_loss" in clean:
        axes[1].plot(epochs_axis, clean["val_loss"], marker="s", label="Validation Loss")
    axes[1].set_title("Training vs. Validation Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Categorical Cross-Entropy Loss")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(target_path, dpi=150)
    plt.close(fig)
    return target_path


def run_training(
    epochs: int = config.EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    checkpoint_path: Path = config.DEFAULT_MODEL_PATH,
    history_path: Path = config.TRAINING_HISTORY_PATH,
    curves_path: Optional[Path] = None,
    data_dir: Optional[UnionPath] = None,
    cache: bool | str = True,
    evaluate_after: bool = True,
) -> Dict[str, Any]:
    """Execute the end-to-end EuroSAT training workflow and save outputs.

    Args:
        epochs: Number of training epochs (original notebook uses 5).
        batch_size: Mini-batch size (original notebook uses 64).
        checkpoint_path: Where to save the best `.h5` checkpoint.
        history_path: Where to save training history JSON.
        curves_path: Where to save training/validation curves PNG.
        data_dir: Optional TFDS storage/cache path (helpful in Colab/Drive).
        cache: Dataset caching setting passed to ``prepare_for_training``.
        evaluate_after: When True, immediately evaluates the best checkpoint on
            the untouched test split using ``src.evaluate``.

    Returns:
        Summary dictionary containing paths and training history (plus
        evaluation report if ``evaluate_after=True``).
    """
    config.ensure_project_directories()
    tf, _ = _import_tf_dependencies()

    print("Loading EuroSAT dataset splits (60% train / 20% test / 20% val)...")
    train_raw, test_raw, valid_raw, ds_info = load_eurosat_splits(data_dir=data_dir)
    num_examples = int(ds_info.splits["train"].num_examples)

    train_ds = prepare_for_training(
        train_raw,
        cache=cache,
        batch_size=batch_size,
        shuffle_buffer_size=config.SHUFFLE_BUFFER_SIZE,
        tf_module=tf,
    )
    valid_ds = prepare_for_training(
        valid_raw,
        cache=cache,
        batch_size=batch_size,
        shuffle_buffer_size=config.SHUFFLE_BUFFER_SIZE,
        tf_module=tf,
    )

    n_training_steps = max(1, int(num_examples * 0.6) // batch_size)
    n_validation_steps = max(1, int(num_examples * 0.2) // batch_size)

    print("Building preserved EfficientNetV2-L model...")
    model = build_model(trainable=config.FINE_TUNE_BACKBONE, compile_model=True)
    callbacks = build_training_callbacks(checkpoint_path=checkpoint_path, tf_module=tf)

    print(
        f"Starting training for {epochs} epoch(s) "
        f"({n_training_steps} train steps, {n_validation_steps} val steps)..."
    )
    history = model.fit(
        train_ds,
        validation_data=valid_ds,
        steps_per_epoch=n_training_steps,
        validation_steps=n_validation_steps,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )

    saved_history_path = save_training_history(
        history.history,
        output_path=history_path,
        epochs=epochs,
        batch_size=batch_size,
        model_path=checkpoint_path,
    )
    saved_curves_path = save_training_curves(
        history.history,
        output_path=curves_path,
    )
    print(f"Saved best model checkpoint to: {checkpoint_path}")
    print(f"Saved training history JSON to: {saved_history_path}")
    print(f"Saved training curves plot to:  {saved_curves_path}")

    summary: Dict[str, Any] = {
        "checkpoint_path": str(checkpoint_path),
        "history_path": str(saved_history_path),
        "curves_path": str(saved_curves_path),
        "history": normalize_history_dict(history.history),
    }

    if evaluate_after:
        from src.evaluate import evaluate_on_test_split

        print("Evaluating best saved checkpoint on untouched 20% test split...")
        eval_report = evaluate_on_test_split(
            model_path=checkpoint_path,
            test_ds=test_raw,
            ds_info=ds_info,
        )
        summary["evaluation"] = eval_report

    return summary


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the EuroSAT EfficientNetV2 model (Colab-ready pipeline)."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=config.EPOCHS,
        help=f"Number of training epochs (default: {config.EPOCHS}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=config.BATCH_SIZE,
        help=f"Mini-batch size (default: {config.BATCH_SIZE}).",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=config.DEFAULT_MODEL_PATH,
        help="Destination path for best .h5 model checkpoint.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional TFDS cache directory (e.g., Google Drive path in Colab).",
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Skip post-training evaluation on the untouched test split.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entrypoint for training."""
    args = _parse_args(argv)
    run_training(
        epochs=args.epochs,
        batch_size=args.batch_size,
        checkpoint_path=args.checkpoint_path,
        data_dir=args.data_dir,
        evaluate_after=not args.skip_eval,
    )


if __name__ == "__main__":
    main()

