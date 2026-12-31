import tempfile
import unittest
from pathlib import Path

import numpy as np
from tensorflow import keras

from calibration import (
    calibration_stats, entropy, fit_temperature, load_logits_model, log_probs,
    read_temperature, save_temperature,
)
from gtsrb_split import split_for_calibration, split_tracks


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_known_temperature_and_nll(self):
        # A top-class confidence of 0.9 must become 0.75 for 3 correct out of 4.
        logits = np.tile([np.log(9), 0], (4, 1))
        y = np.array([0, 0, 0, 1])
        t = fit_temperature(logits, y)
        self.assertAlmostEqual(t, 2.0, places=7)
        before = calibration_stats(logits, y)
        after = calibration_stats(logits, y, t)
        self.assertLess(after["nll"], before["nll"])
        self.assertAlmostEqual(before["ece"], 0.15)
        self.assertAlmostEqual(after["ece"], 0.0)
        np.testing.assert_array_equal(log_probs(logits, t).argmax(1), logits.argmax(1))

    def test_entropy_and_extreme_logits(self):
        self.assertAlmostEqual(entropy(np.full(43, 1 / 43)), np.log(43))
        self.assertEqual(entropy(np.array([0, 1])), 0)
        logits = np.array([[1000, -1000], [0, 0], [0, 0]])
        stats = calibration_stats(logits, np.array([1, 0, 1]))
        self.assertAlmostEqual(stats["ece"], 1 / 3)
        self.assertTrue(np.isfinite(stats["nll"]))
        self.assertEqual(stats["bins"][-1]["count"], 1)
        with self.assertRaises(ValueError):
            log_probs(logits, 0)

    def test_metadata_follows_exact_model(self):
        path = self.root / "weights.h5"
        self.assertIsNone(read_temperature(path))
        path.write_bytes(b"first")
        save_temperature(path, 1.5, 100)
        self.assertEqual(read_temperature(path), 1.5)
        path.write_bytes(b"replacement")
        with self.assertWarns(UserWarning):
            self.assertIsNone(read_temperature(path))

    def test_logits_reproduce_softmax(self):
        model = keras.Sequential([keras.layers.Input((2,)),
                                  keras.layers.Dense(3, activation="softmax")])
        path = self.root / "model.keras"
        model.save(path)
        x = np.array([[1., -1.]], dtype=np.float32)
        logits = load_logits_model(path)(x).numpy()
        np.testing.assert_allclose(np.exp(log_probs(logits)), model(x).numpy(), atol=1e-6)

    def test_disjoint_tracks_and_stable_validation(self):
        folder = self.root / "0"
        folder.mkdir()
        for track in range(10):
            for frame in range(2):
                (folder / f"{track}_{frame}.ppm").touch()
        train, val, cal = split_for_calibration(self.root, 1)
        self.assertEqual(val, split_tracks(self.root, 1)[1])
        self.assertEqual((len(train), len(val), len(cal)), (14, 4, 2))
        groups = [{g for _, g in rows} for rows in (train, val, cal)]
        self.assertEqual(sum(map(len, groups)), len(set.union(*groups)))
        self.assertEqual(len(set.union(*groups)), 10)
