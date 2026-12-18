"""Model architecture definition and safe loading for EuroSAT classification.

This module preserves the exact EfficientNetV2-L feature-extractor architecture
from the original notebook while handling TensorFlow/Keras compatibility and
missing model weights safely.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from src import config


class ModelError(Exception):
    """Base exception raised for model setup or loading failures."""


class TensorFlowUnavailableError(ModelError):
    """Raised when TensorFlow or TensorFlow Hub is not available in this Python env."""


class ModelWeightsNotFoundError(ModelError, FileNotFoundError):
    """Raised when trained `.h5` model weights cannot be found on disk."""


def _import_tf_dependencies() -> Tuple[Any, Any]:
    """Import TensorFlow and TensorFlow Hub with Keras 2 compatibility enabled.

    `tensorflow_hub.KerasLayer` requires legacy Keras 2 behavior on TensorFlow
    2.16 and newer. Setting ``TF_USE_LEGACY_KERAS=1`` before importing
    TensorFlow ensures compatibility across TensorFlow 2.15–2.18+ and Colab.

    Returns:
        Tuple of ``(tensorflow, tensorflow_hub)`` modules.

    Raises:
        TensorFlowUnavailableError: If ``tensorflow`` or ``tensorflow_hub`` is
            not installed.
    """
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

    try:
        import tensorflow as tf  # type: ignore
    except ImportError as exc:
        raise TensorFlowUnavailableError(
            "TensorFlow is not installed in the current Python environment. "
            "Install dependencies from requirements.txt using Python 3.10–3.12 "
            "or run training/inference in Google Colab."
        ) from exc

    try:
        import tensorflow_hub as hub  # type: ignore
    except ImportError as exc:
        raise TensorFlowUnavailableError(
            "tensorflow-hub is not installed. Run `pip install tensorflow-hub tf-keras`."
        ) from exc

    return tf, hub


def build_model(
    trainable: bool = config.FINE_TUNE_BACKBONE,
    compile_model: bool = False,
) -> Any:
    """Build the original EfficientNetV2-L EuroSAT classification model.

    Architecture matches the original notebook:
        1. ``hub.KerasLayer`` (EfficientNetV2-L ImageNet-1k feature vector, 1280-d)
        2. ``Dense(10, activation="softmax")``

    Args:
        trainable: Whether to allow fine-tuning of the TF Hub backbone weights.
        compile_model: If True, compile with ``adam`` and
            ``categorical_crossentropy`` for training/evaluation.

    Returns:
        A built ``tf.keras.Sequential`` model expecting ``(None, 64, 64, 3)`` inputs.
    """
    tf, hub = _import_tf_dependencies()

    # Preserve the exact TF Hub feature extractor configuration from the notebook
    feature_extractor = hub.KerasLayer(
        config.TFHUB_MODEL_URL,
        output_shape=[config.FEATURE_VECTOR_DIM],
        trainable=trainable,
    )

    model = tf.keras.Sequential(
        [
            feature_extractor,
            tf.keras.layers.Dense(config.NUM_CLASSES, activation="softmax"),
        ],
        name="eurosat_efficientnet_v2",
    )
    model.build([None, *config.INPUT_SHAPE])

    if compile_model:
        model.compile(
            loss="categorical_crossentropy",
            optimizer="adam",
            metrics=["accuracy"],
        )

    return model


def load_trained_model(model_path: Optional[str | Path] = None) -> Any:
    """Load trained weights into the preserved EfficientNetV2 architecture.

    Args:
        model_path: Optional path to a `.h5` weights/checkpoint file. When
            omitted, searches ``models/satellite-classification.h5`` and
            ``results/satellite-classification.h5``.

    Returns:
        A ready-to-predict Keras model with loaded weights.

    Raises:
        ModelWeightsNotFoundError: If no `.h5` file exists at the searched paths.
        TensorFlowUnavailableError: If TensorFlow/Hub cannot be imported.
        ModelError: If loading the `.h5` file fails due to corruption or mismatch.
    """
    resolved_path = config.resolve_model_path(model_path)
    if resolved_path is None:
        searched = ", ".join(str(p) for p in config.MODEL_SEARCH_PATHS)
        target = str(model_path) if model_path is not None else searched
        raise ModelWeightsNotFoundError(
            f"Trained model weights were not found ({target}). "
            "Train the model in Google Colab (using src/train.py or the updated "
            "notebook) and place `satellite-classification.h5` in `models/`. "
            "Predictions are disabled until valid weights are available."
        )

    tf, hub = _import_tf_dependencies()

    # Rebuilding the exact architecture and calling `load_weights` avoids
    # cross-version H5 custom-layer serialization issues while loading weights
    # saved by `ModelCheckpoint` in `.h5` format.
    model = build_model(trainable=config.FINE_TUNE_BACKBONE, compile_model=False)
    try:
        model.load_weights(str(resolved_path))
        return model
    except Exception as load_weights_exc:
        # Fallback: attempt full-model loading with explicit KerasLayer mapping
        try:
            return tf.keras.models.load_model(
                str(resolved_path),
                custom_objects={"KerasLayer": hub.KerasLayer},
                compile=False,
            )
        except Exception as load_model_exc:
            raise ModelError(
                f"Failed to load model weights from '{resolved_path}': "
                f"{load_weights_exc} (fallback load_model error: {load_model_exc})"
            ) from load_model_exc


def get_model_status(model_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Inspect environment and weights availability without raising errors.

    Args:
        model_path: Optional explicit path to check for trained weights.

    Returns:
        Dictionary summarizing weights presence, TensorFlow availability,
        and readiness for live inference.
    """
    resolved_path = config.resolve_model_path(model_path)
    tf_available = importlib.util.find_spec("tensorflow") is not None
    hub_available = importlib.util.find_spec("tensorflow_hub") is not None

    ready = bool(resolved_path is not None and tf_available and hub_available)
    if resolved_path is None:
        message = (
            "Model weights not found. Place `satellite-classification.h5` in "
            "`models/` or train via Google Colab."
        )
    elif not (tf_available and hub_available):
        message = (
            "Weights file found, but TensorFlow / TensorFlow Hub are not "
            "installed in this Python environment."
        )
    else:
        message = f"Ready for inference using weights at {resolved_path.name}."

    return {
        "weights_found": resolved_path is not None,
        "weights_path": str(resolved_path) if resolved_path is not None else None,
        "tensorflow_available": tf_available,
        "hub_available": hub_available,
        "ready_for_inference": ready,
        "message": message,
    }

