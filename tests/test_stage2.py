"""Unit tests for Stage 2 (`src/model.py` and `src/predict.py`).

Tests that rely only on Python's standard library (class mapping, result
formatting, missing-model handling, mocked architecture verification, and
mocked predictions) always run. Image-decoding tests run automatically when
`pillow` and `numpy` are installed.
"""

from __future__ import annotations

import importlib.util
from io import BytesIO
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

from src import config
from src.model import (
    ModelWeightsNotFoundError,
    build_model,
    get_model_status,
    load_trained_model,
)
from src.predict import (
    PredictionResult,
    format_prediction_result,
    predict_image,
    preprocess_image,
    validate_image_extension,
)

HAS_PIL = importlib.util.find_spec("PIL") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None


class TestClassMappingAndFormatting(unittest.TestCase):
    """Verify EuroSAT class order and probability formatting logic."""

    def test_eurosat_class_order_matches_tfds(self) -> None:
        expected = (
            "AnnualCrop",
            "Forest",
            "HerbaceousVegetation",
            "Highway",
            "Industrial",
            "Pasture",
            "PermanentCrop",
            "Residential",
            "River",
            "SeaLake",
        )
        self.assertEqual(config.EUROSAT_CLASSES, expected)
        self.assertEqual(config.NUM_CLASSES, 10)

    def test_format_prediction_result_maps_all_indices(self) -> None:
        for expected_idx, expected_code in enumerate(config.EUROSAT_CLASSES):
            probs = [0.01] * config.NUM_CLASSES
            probs[expected_idx] = 0.91

            result = format_prediction_result(probs)
            self.assertIsInstance(result, PredictionResult)
            self.assertEqual(result.predicted_class, expected_code)
            self.assertEqual(result.class_index, expected_idx)
            self.assertAlmostEqual(result.confidence, 0.91, places=6)
            self.assertEqual(len(result.probabilities), config.NUM_CLASSES)
            self.assertEqual(len(result.ranked_classes), config.NUM_CLASSES)
            self.assertEqual(result.ranked_classes[0].rank, 1)
            self.assertEqual(result.ranked_classes[0].class_code, expected_code)

    def test_format_prediction_result_rejects_invalid_length_or_nan(self) -> None:
        with self.assertRaises(ValueError):
            format_prediction_result([0.2, 0.8])

        with self.assertRaises(ValueError):
            bad = [0.1] * 10
            bad[3] = float("nan")
            format_prediction_result(bad)


class TestMissingModelHandling(unittest.TestCase):
    """Verify missing weights are handled safely without fake predictions."""

    def test_load_trained_model_raises_when_weights_missing(self) -> None:
        missing_path = Path("models/does_not_exist_weights.h5")
        with self.assertRaises(ModelWeightsNotFoundError):
            load_trained_model(missing_path)

    def test_load_trained_model_default_search_raises_when_absent(self) -> None:
        with mock.patch("src.config.resolve_model_path", return_value=None):
            with self.assertRaises(ModelWeightsNotFoundError):
                load_trained_model()

    def test_predict_image_raises_without_faking_when_model_missing(self) -> None:
        with mock.patch("src.config.resolve_model_path", return_value=None):
            with self.assertRaises(ModelWeightsNotFoundError):
                predict_image("fake_image.png")

    def test_get_model_status_reports_missing_weights(self) -> None:
        with mock.patch("src.config.resolve_model_path", return_value=None):
            status = get_model_status()
            self.assertFalse(status["weights_found"])
            self.assertIsNone(status["weights_path"])
            self.assertFalse(status["ready_for_inference"])


class TestArchitectureAndMockedPrediction(unittest.TestCase):
    """Verify model construction spec and mocked prediction flow."""

    def test_build_model_preserves_original_efficientnetv2_spec(self) -> None:
        fake_tf = types.SimpleNamespace()
        fake_dense_layer = mock.MagicMock(name="DenseLayer")
        fake_sequential_instance = mock.MagicMock(name="SequentialModel")
        fake_keras = types.SimpleNamespace(
            Sequential=mock.MagicMock(return_value=fake_sequential_instance),
            layers=types.SimpleNamespace(Dense=mock.MagicMock(return_value=fake_dense_layer)),
        )
        fake_tf.keras = fake_keras

        fake_hub_layer = mock.MagicMock(name="KerasLayerInstance")
        fake_hub = types.SimpleNamespace(
            KerasLayer=mock.MagicMock(return_value=fake_hub_layer)
        )

        with mock.patch.dict(
            sys.modules,
            {"tensorflow": fake_tf, "tensorflow_hub": fake_hub},
        ):
            model = build_model(trainable=True, compile_model=True)

        fake_hub.KerasLayer.assert_called_once_with(
            config.TFHUB_MODEL_URL,
            output_shape=[1280],
            trainable=True,
        )
        fake_keras.layers.Dense.assert_called_once_with(10, activation="softmax")
        fake_keras.Sequential.assert_called_once_with(
            [fake_hub_layer, fake_dense_layer],
            name="eurosat_efficientnet_v2",
        )
        fake_sequential_instance.build.assert_called_once_with([None, 64, 64, 3])
        fake_sequential_instance.compile.assert_called_once_with(
            loss="categorical_crossentropy",
            optimizer="adam",
            metrics=["accuracy"],
        )
        self.assertIs(model, fake_sequential_instance)

    def test_predict_image_with_mocked_model_and_preprocessed_input(self) -> None:
        mock_model = mock.MagicMock()
        # Index 8 corresponds to 'River'
        mock_probs = [0.01, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01, 0.02, 0.88, 0.02]
        mock_model.predict.return_value = [mock_probs]

        fake_batch = [[[0.0]]]
        with mock.patch("src.predict.preprocess_image", return_value=fake_batch) as prep_mock:
            result = predict_image("dummy.png", model=mock_model)

        prep_mock.assert_called_once_with("dummy.png")
        mock_model.predict.assert_called_once_with(fake_batch, verbose=0)
        self.assertEqual(result.predicted_class, "River")
        self.assertEqual(result.display_name, "River")
        self.assertAlmostEqual(result.confidence, 0.88, places=6)
        self.assertEqual(len(result.probabilities), 10)

    def test_validate_image_extension_accepts_png_jpg_jpeg_only(self) -> None:
        self.assertEqual(validate_image_extension("tile.png").suffix, ".png")
        self.assertEqual(validate_image_extension("tile.JPG").suffix, ".JPG")
        self.assertEqual(validate_image_extension("tile.jpeg").suffix, ".jpeg")

        for bad in ("tile.bmp", "tile.gif", "tile.txt", "no_extension"):
            with self.assertRaises(ValueError):
                validate_image_extension(bad)


@unittest.skipUnless(HAS_PIL and HAS_NUMPY, "Requires pillow and numpy installed")
class TestImagePreprocessing(unittest.TestCase):
    """Verify RGB conversion, 64x64 resizing, and [0, 255] scale preservation."""

    def _make_image_bytes(self, mode: str, size: tuple[int, int], fmt: str) -> bytes:
        from PIL import Image  # type: ignore

        color = (120, 200, 80, 255) if mode == "RGBA" else (120, 200, 80) if mode == "RGB" else 150
        img = Image.new(mode, size, color=color)
        buf = BytesIO()
        img.save(buf, format=fmt)
        return buf.getvalue()

    def test_preprocess_rgba_png_and_grayscale_and_jpeg(self) -> None:
        import numpy as np  # type: ignore

        for mode, fmt in [("RGBA", "PNG"), ("L", "PNG"), ("RGB", "JPEG")]:
            raw = self._make_image_bytes(mode, (128, 96), fmt)
            batch = preprocess_image(raw)
            self.assertEqual(batch.shape, (1, 64, 64, 3))
            self.assertEqual(batch.dtype, np.float32)
            # Ensure pixel values remain in [0, 255] (not normalized to [0, 1])
            self.assertGreater(float(batch.max()), 1.0)
            self.assertLessEqual(float(batch.max()), 255.0)
            self.assertGreaterEqual(float(batch.min()), 0.0)

    def test_end_to_end_mocked_prediction_with_real_image_bytes(self) -> None:
        raw = self._make_image_bytes("RGB", (100, 100), "JPEG")
        mock_model = mock.MagicMock()
        # Index 1 corresponds to 'Forest'
        mock_model.predict.return_value = [[0.02, 0.85, 0.03, 0.01, 0.01, 0.02, 0.02, 0.02, 0.01, 0.01]]

        result = predict_image(BytesIO(raw), model=mock_model)
        self.assertEqual(result.predicted_class, "Forest")
        self.assertAlmostEqual(result.confidence, 0.85, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)

