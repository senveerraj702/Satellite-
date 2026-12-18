"""Central configuration for the EuroSAT Satellite Image Classification project.

This module stores verified dataset metadata, original EfficientNetV2 model
constants, file paths, and the recorded baseline metrics from the original
notebook so every script and the Streamlit UI share one source of truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple


# ---------------------------------------------------------------------------
# Project Directory Layout
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
SRC_DIR: Path = PROJECT_ROOT / "src"
MODELS_DIR: Path = PROJECT_ROOT / "models"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
SAMPLES_DIR: Path = PROJECT_ROOT / "samples"

# Default model checkpoint locations (checked in priority order at inference time)
DEFAULT_MODEL_PATH: Path = MODELS_DIR / "satellite-classification.h5"
LEGACY_NOTEBOOK_MODEL_PATH: Path = RESULTS_DIR / "satellite-classification.h5"
MODEL_SEARCH_PATHS: Tuple[Path, ...] = (
    DEFAULT_MODEL_PATH,
    LEGACY_NOTEBOOK_MODEL_PATH,
)

# Generated evaluation and training outputs (created by src/train.py & src/evaluate.py)
EVALUATION_METRICS_PATH: Path = RESULTS_DIR / "evaluation_metrics.json"
TRAINING_HISTORY_PATH: Path = RESULTS_DIR / "training_history.json"
CONFUSION_MATRIX_PATH: Path = RESULTS_DIR / "confusion_matrix_reproduced.png"


# ---------------------------------------------------------------------------
# Verified EuroSAT Dataset Configuration (tfds: "eurosat" -> eurosat/rgb)
# ---------------------------------------------------------------------------
TFDS_DATASET_NAME: str = "eurosat"
TFDS_DATASET_CONFIG: str = "rgb"

# Exact label order defined by TensorFlow Datasets `eurosat` (`_LABELS`),
# matching indices 0 through 9 from `ds_info.features["label"].names`.
EUROSAT_CLASSES: Tuple[str, ...] = (
    "AnnualCrop",            # 0
    "Forest",                # 1
    "HerbaceousVegetation",  # 2
    "Highway",               # 3
    "Industrial",            # 4
    "Pasture",               # 5
    "PermanentCrop",         # 6
    "Residential",           # 7
    "River",                 # 8
    "SeaLake",               # 9
)

NUM_CLASSES: int = len(EUROSAT_CLASSES)
TOTAL_DATASET_EXAMPLES: int = 27000

# Original 60% / 20% / 20% dataset splits from the notebook
TRAIN_SPLIT: str = "train[:60%]"
TEST_SPLIT: str = "train[60%:80%]"
VAL_SPLIT: str = "train[80%:]"

TRAIN_EXAMPLES: int = int(TOTAL_DATASET_EXAMPLES * 0.6)  # 16,200
TEST_EXAMPLES: int = int(TOTAL_DATASET_EXAMPLES * 0.2)   # 5,400
VAL_EXAMPLES: int = int(TOTAL_DATASET_EXAMPLES * 0.2)    # 5,400


@dataclass(frozen=True)
class ClassInfo:
    """Human-readable metadata for each EuroSAT land-cover class."""

    index: int
    code: str
    display_name: str
    description: str
    color_hex: str


CLASS_METADATA: Dict[str, ClassInfo] = {
    "AnnualCrop": ClassInfo(
        index=0,
        code="AnnualCrop",
        display_name="Annual Crop",
        description="Seasonal agricultural fields planted and harvested within a single year.",
        color_hex="#E6B800",
    ),
    "Forest": ClassInfo(
        index=1,
        code="Forest",
        display_name="Forest",
        description="Dense tree cover including broadleaf, coniferous, and mixed woodlands.",
        color_hex="#1B6B3A",
    ),
    "HerbaceousVegetation": ClassInfo(
        index=2,
        code="HerbaceousVegetation",
        display_name="Herbaceous Vegetation",
        description="Natural grasslands, shrubland, and non-woody open vegetation.",
        color_hex="#68A357",
    ),
    "Highway": ClassInfo(
        index=3,
        code="Highway",
        display_name="Highway",
        description="Major roads, motorways, interchanges, and surrounding transport corridors.",
        color_hex="#6C757D",
    ),
    "Industrial": ClassInfo(
        index=4,
        code="Industrial",
        display_name="Industrial",
        description="Factories, warehouses, commercial complexes, and large industrial roofs.",
        color_hex="#8C4A9E",
    ),
    "Pasture": ClassInfo(
        index=5,
        code="Pasture",
        display_name="Pasture",
        description="Managed grazing meadows and fenced agricultural grasslands.",
        color_hex="#9ACD32",
    ),
    "PermanentCrop": ClassInfo(
        index=6,
        code="PermanentCrop",
        display_name="Permanent Crop",
        description="Long-term agricultural plantations such as orchards, vineyards, and olive groves.",
        color_hex="#D97724",
    ),
    "Residential": ClassInfo(
        index=7,
        code="Residential",
        display_name="Residential",
        description="Urban and suburban housing neighborhoods with streets and yards.",
        color_hex="#D64550",
    ),
    "River": ClassInfo(
        index=8,
        code="River",
        display_name="River",
        description="Flowing freshwater channels, streams, and adjacent riverbanks.",
        color_hex="#2E86AB",
    ),
    "SeaLake": ClassInfo(
        index=9,
        code="SeaLake",
        display_name="Sea / Lake",
        description="Large open water bodies including inland lakes, reservoirs, and coastal seas.",
        color_hex="#124E78",
    ),
}


# ---------------------------------------------------------------------------
# Original EfficientNetV2 Model & Training Hyperparameters
# ---------------------------------------------------------------------------
# Verified TF Hub feature extractor used in the original notebook.
# Note: On TensorFlow 2.16+, `hub.KerasLayer` requires legacy Keras 2
# (`tf-keras` package with TF_USE_LEGACY_KERAS=1 set before importing TF).
TFHUB_MODEL_URL: str = (
    "https://tfhub.dev/google/imagenet/efficientnet_v2_imagenet1k_l/feature_vector/2"
)
FEATURE_VECTOR_DIM: int = 1280
INPUT_IMAGE_SIZE: Tuple[int, int] = (64, 64)
INPUT_CHANNELS: int = 3
INPUT_SHAPE: Tuple[int, int, int] = (64, 64, 3)

# Training settings matching the original notebook
BATCH_SIZE: int = 64
EPOCHS: int = 5
SHUFFLE_BUFFER_SIZE: int = 1000
FINE_TUNE_BACKBONE: bool = True


# ---------------------------------------------------------------------------
# Original Notebook Recorded Baseline Metrics (Read-Only Reference)
# ---------------------------------------------------------------------------
# These numbers come directly from the saved cell outputs of the original
# notebook (`Satellite_Image_Classification_With_Tensorflow.ipynb`).
# They are stored purely as a historical reference and are kept separate from
# any evaluation metrics reproduced by our own training runs.
RECORDED_BASELINE_METRICS: Dict[str, object] = {
    "source": "Original Colab notebook run (TensorFlow 2.8.2, 5 epochs)",
    "dataset_split": "eurosat/rgb train[60%:80%] (5,400 test images)",
    "test_accuracy": 0.9672222,
    "test_macro_f1": 0.966319313827482,
    "best_checkpoint_epoch": 4,
    "best_val_loss": 0.1021,
    "best_val_accuracy": 0.9637,
    "best_val_f1": 0.9629,
    "total_params": 117_759_658,
    "trainable_params": 117_247_082,
    "non_trainable_params": 512_576,
}


def ensure_project_directories() -> None:
    """Create local output directories (`models/`, `results/`) if missing."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def resolve_model_path(explicit_path: Optional[str | Path] = None) -> Optional[Path]:
    """Return the first existing `.h5` weights file path, or None if missing.

    Args:
        explicit_path: Optional user-supplied path to a saved `.h5` weights file.

    Returns:
        Path to an existing weights file, or None when no trained weights exist.
    """
    if explicit_path is not None:
        candidate = Path(explicit_path)
        return candidate if candidate.is_file() else None

    for path in MODEL_SEARCH_PATHS:
        if path.is_file():
            return path
    return None

