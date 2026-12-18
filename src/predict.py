"""Image preprocessing and inference utilities for EuroSAT classification.

Preprocessing intentionally matches the original training pipeline in
``Satellite_Image_Classification_With_Tensorflow.ipynb``:
- Images are converted to 3-channel RGB.
- Images are resized to ``64 x 64`` pixels.
- Pixel values are preserved in the ``[0, 255]`` scale (float32) rather than
  dividing by ``255.0``, because the original notebook passed raw ``uint8``
  ``eurosat/rgb`` images directly to ``m.fit`` and ``m.predict``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Sequence, Tuple, Union

from src import config
from src.model import load_trained_model


SUPPORTED_IMAGE_EXTENSIONS: Tuple[str, ...] = (".png", ".jpg", ".jpeg")

ImageInput = Union[str, Path, bytes, BinaryIO, Any]


@dataclass(frozen=True)
class ClassProbability:
    """Single land-cover class prediction probability entry."""

    rank: int
    class_index: int
    class_code: str
    display_name: str
    probability: float
    description: str
    color_hex: str


@dataclass(frozen=True)
class PredictionResult:
    """Structured result returned for a single satellite image prediction."""

    predicted_class: str
    display_name: str
    class_index: int
    confidence: float
    description: str
    probabilities: Dict[str, float]
    ranked_classes: List[ClassProbability]


def _import_imaging_dependencies() -> Tuple[Any, Any, Any]:
    """Import NumPy and Pillow cleanly with helpful error messages."""
    try:
        import numpy as np  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "NumPy is required for image preprocessing. Install via `pip install numpy`."
        ) from exc

    try:
        from PIL import Image, ImageOps  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Pillow is required for image loading/resizing. Install via `pip install pillow`."
        ) from exc

    return np, Image, ImageOps


def validate_image_extension(file_path: Union[str, Path]) -> Path:
    """Validate that a file path uses a supported image extension.

    Args:
        file_path: Path to a PNG, JPG, or JPEG image file.

    Returns:
        Normalized ``Path`` object.

    Raises:
        ValueError: If the extension is not one of ``.png``, ``.jpg``, ``.jpeg``.
    """
    path = Path(file_path)
    if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        supported = ", ".join(SUPPORTED_IMAGE_EXTENSIONS)
        raise ValueError(
            f"Unsupported image format '{path.suffix}'. Supported formats: {supported}."
        )
    return path


def load_rgb_image(image_source: ImageInput) -> Any:
    """Load an image from disk, bytes, file-like stream, or PIL Image as RGB.

    Args:
        image_source: File path, raw bytes, binary stream (e.g. Streamlit
            ``UploadedFile``), or an existing ``PIL.Image.Image``.

    Returns:
        A ``PIL.Image.Image`` converted to ``"RGB"`` mode.

    Raises:
        FileNotFoundError: If a path is provided and does not exist.
        ValueError: If the file extension is unsupported or image data is invalid.
    """
    _, Image, ImageOps = _import_imaging_dependencies()

    if isinstance(image_source, Image.Image):
        return ImageOps.exif_transpose(image_source).convert("RGB")

    if isinstance(image_source, (str, Path)):
        path = validate_image_extension(image_source)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        with Image.open(path) as img:
            return ImageOps.exif_transpose(img).convert("RGB")

    if isinstance(image_source, (bytes, bytearray)):
        if len(image_source) == 0:
            raise ValueError("Uploaded image bytes are empty.")
        try:
            with Image.open(BytesIO(image_source)) as img:
                return ImageOps.exif_transpose(img).convert("RGB")
        except Exception as exc:
            raise ValueError(f"Unable to decode image bytes: {exc}") from exc

    if hasattr(image_source, "read"):
        # Check optional `.name` attribute (e.g. Streamlit UploadedFile)
        filename = getattr(image_source, "name", None)
        if isinstance(filename, str) and Path(filename).suffix:
            validate_image_extension(filename)
        if hasattr(image_source, "seek"):
            image_source.seek(0)
        raw_bytes = image_source.read()
        if not raw_bytes:
            raise ValueError("Uploaded image stream is empty.")
        try:
            with Image.open(BytesIO(raw_bytes)) as img:
                return ImageOps.exif_transpose(img).convert("RGB")
        except Exception as exc:
            raise ValueError(f"Unable to decode uploaded image stream: {exc}") from exc

    raise TypeError(
        "image_source must be a file path, bytes, binary file-like object, or PIL Image."
    )


def resize_to_model_input(rgb_image: Any) -> Any:
    """Resize an RGB PIL Image to the model's expected ``64 x 64`` resolution."""
    _, Image, _ = _import_imaging_dependencies()
    resampling_enum = getattr(Image, "Resampling", Image)
    resample_filter = getattr(resampling_enum, "BILINEAR")
    return rgb_image.resize(config.INPUT_IMAGE_SIZE, resample=resample_filter)


def preprocess_image(image_source: ImageInput) -> Any:
    """Convert an image input into a model-ready ``(1, 64, 64, 3)`` batch array.

    Note on pixel scaling:
        The original notebook trained and evaluated directly on ``eurosat/rgb``
        images in the ``[0, 255]`` range without dividing by ``255.0``.
        To match the original training preprocessing exactly, this function
        keeps values in ``[0.0, 255.0]`` (cast to ``float32``).

    Args:
        image_source: File path, bytes, binary stream, or PIL Image.

    Returns:
        NumPy ``float32`` array with shape ``(1, 64, 64, 3)`` and values in
        ``[0.0, 255.0]``.
    """
    np, _, _ = _import_imaging_dependencies()

    rgb_image = load_rgb_image(image_source)
    resized = resize_to_model_input(rgb_image)

    # Keep [0, 255] scale to match original notebook preprocessing (no / 255.0)
    array = np.asarray(resized, dtype=np.float32)
    if array.shape != config.INPUT_SHAPE:
        raise ValueError(
            f"Expected preprocessed image shape {config.INPUT_SHAPE}, got {array.shape}."
        )
    return np.expand_dims(array, axis=0)


def format_prediction_result(raw_probabilities: Sequence[float] | Any) -> PredictionResult:
    """Map raw 10-class softmax outputs to structured EuroSAT class predictions.

    Args:
        raw_probabilities: Sequence or array of 10 probabilities (or shape ``(1, 10)``).

    Returns:
        ``PredictionResult`` containing the top predicted class, confidence
        score, and ranked probabilities for all 10 EuroSAT classes.

    Raises:
        ValueError: If the output length is not 10 or contains non-finite values.
    """
    # Convert array-like (e.g., NumPy array or nested list) into a flat 1D float list
    values = list(raw_probabilities)
    if len(values) == 1 and hasattr(values[0], "__iter__") and not isinstance(values[0], (str, bytes)):
        values = list(values[0])

    if len(values) != config.NUM_CLASSES:
        raise ValueError(
            f"Expected {config.NUM_CLASSES} class probabilities, received {len(values)}."
        )

    probs: List[float] = []
    for val in values:
        prob = float(val)
        if not math.isfinite(prob):
            raise ValueError("Model output contains non-finite probability values.")
        probs.append(prob)

    # Sort indices in descending probability order
    sorted_indices = sorted(range(config.NUM_CLASSES), key=lambda idx: probs[idx], reverse=True)

    ranked: List[ClassProbability] = []
    prob_map: Dict[str, float] = {}
    for rank, idx in enumerate(sorted_indices, start=1):
        code = config.EUROSAT_CLASSES[idx]
        meta = config.CLASS_METADATA[code]
        prob = probs[idx]
        prob_map[code] = prob
        ranked.append(
            ClassProbability(
                rank=rank,
                class_index=idx,
                class_code=code,
                display_name=meta.display_name,
                probability=prob,
                description=meta.description,
                color_hex=meta.color_hex,
            )
        )

    top = ranked[0]
    return PredictionResult(
        predicted_class=top.class_code,
        display_name=top.display_name,
        class_index=top.class_index,
        confidence=top.probability,
        description=top.description,
        probabilities=prob_map,
        ranked_classes=ranked,
    )


def predict_image(
    image_source: ImageInput,
    model: Optional[Any] = None,
    model_path: Optional[Union[str, Path]] = None,
) -> PredictionResult:
    """Run EuroSAT land-cover classification on a single image.

    Args:
        image_source: Uploaded image (path, bytes, file stream, or PIL Image).
        model: Optional preloaded Keras model (or mock model with ``.predict``).
        model_path: Optional path to `.h5` weights when ``model`` is None.

    Returns:
        ``PredictionResult`` with top class, confidence, and all 10 probabilities.

    Raises:
        ModelWeightsNotFoundError: When no weights file exists and no model is passed.
    """
    active_model = model if model is not None else load_trained_model(model_path)
    batch = preprocess_image(image_source)

    try:
        raw_output = active_model.predict(batch, verbose=0)
    except TypeError:
        raw_output = active_model.predict(batch)

    return format_prediction_result(raw_output[0])

