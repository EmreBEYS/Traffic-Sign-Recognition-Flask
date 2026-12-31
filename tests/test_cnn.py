import tempfile
import unittest
from pathlib import Path

import numpy as np
from tensorflow import keras

from cnn import build_model


class CNNTests(unittest.TestCase):
    def test_legacy_comparison(self):
        legacy = build_model("legacy")
        self.assertEqual(legacy.count_params(), 356939)
        self.assertFalse(legacy.losses)
        with self.assertRaises(ValueError):
            build_model("unknown")

    def test_optimized_structure(self):
        model = build_model()
        self.assertEqual(model.input_shape, (None, 32, 32, 3))
        self.assertEqual(model.output_shape, (None, 43))
        self.assertEqual(model.count_params(), 143915)
        layers = model.layers
        self.assertEqual(sum(isinstance(x, keras.layers.BatchNormalization) for x in layers), 5)
        self.assertEqual(sum(isinstance(x, keras.layers.GlobalAveragePooling2D) for x in layers), 1)
        self.assertFalse(any(isinstance(x, keras.layers.Flatten) for x in layers))
        self.assertEqual(len(model.losses), 6)
        self.assertGreater(sum(float(loss) for loss in model.losses), 0)

    def test_training_and_h5_roundtrip(self):
        model = build_model()
        images = np.random.default_rng(42).random((4, 32, 32, 3), dtype=np.float32)
        labels = np.eye(43, dtype=np.float32)[:4]
        result = model.train_on_batch(images, labels, return_dict=True)
        self.assertTrue(np.isfinite(result["loss"]))
        scores = model(images, training=False).numpy()
        np.testing.assert_allclose(scores.sum(axis=1), 1, atol=1e-6)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "traffic_sign_model.h5"
            model.save(path)
            restored = keras.models.load_model(path, compile=False)
            np.testing.assert_allclose(restored(images, training=False).numpy(), scores, atol=1e-6)
