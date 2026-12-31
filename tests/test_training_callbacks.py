import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from tensorflow import keras

from training_callbacks import build_callbacks, export_best


class ControlledLoss(keras.callbacks.Callback):
    """Make epoch 2 the unique best and tag each epoch with a distinct weight."""

    def on_epoch_end(self, epoch, logs=None):
        logs["val_loss"] = 0.2 if epoch == 1 else 0.5
        self.model.set_weights([np.array([[epoch + 1]], dtype=np.float32)])


class TrainingCallbackTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.checkpoint = self.root / "models/best.keras"
        self.history_csv = self.root / "reports/history.csv"

    def fit_controlled(self, epochs):
        model = keras.Sequential([
            keras.layers.Input((1,)), keras.layers.Dense(1, use_bias=False)
        ])
        model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.01), loss="mse")
        x = np.ones((2, 1), dtype=np.float32)
        callbacks = build_callbacks(self.checkpoint, self.history_csv)
        history = model.fit(
            x, x, validation_data=(x, x), epochs=epochs, verbose=0,
            callbacks=[ControlledLoss(), *callbacks],
        )
        return model, history

    def test_plateau_early_stop_and_best_export(self):
        model, history = self.fit_controlled(20)
        self.assertEqual(len(history.epoch), 10)
        self.assertAlmostEqual(float(model.optimizer.learning_rate.numpy()), 0.0025)
        with self.history_csv.open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 10)
        self.assertAlmostEqual(float(rows[1]["val_loss"]), 0.2)
        self.assertAlmostEqual(float(rows[5]["learning_rate"]), 0.005)
        destination = self.root / "model.h5"
        export_best(self.checkpoint, destination)
        for candidate in (model, keras.models.load_model(self.checkpoint, compile=False),
                          keras.models.load_model(destination, compile=False)):
            np.testing.assert_allclose(candidate.get_weights()[0], [[2.0]])

    def test_checkpoint_when_epoch_limit_is_reached(self):
        _, history = self.fit_controlled(4)
        self.assertEqual(len(history.epoch), 4)
        best = keras.models.load_model(self.checkpoint, compile=False)
        np.testing.assert_allclose(best.get_weights()[0], [[2.0]])

    def test_reject_missing_or_nonfinite_validation_loss(self):
        guard = build_callbacks(self.checkpoint, self.history_csv)[0]
        for logs in ({}, {"val_loss": np.nan}, {"val_loss": np.inf}):
            with self.assertRaises(ValueError):
                guard.on_epoch_end(0, logs)
