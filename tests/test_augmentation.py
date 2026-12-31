import unittest
from importlib.util import find_spec

import numpy as np

from augmentation import augment_image, training_batches


class AugmentationTests(unittest.TestCase):
    def setUp(self):
        self.images = np.zeros((9, 32, 32, 3), dtype=np.float32)
        self.images[:, 8:24, 4:12, 0] = 1
        self.labels = np.eye(9, dtype=np.float32)

    def test_range_direction_and_clean_examples(self):
        rng = np.random.default_rng(42)
        source = self.images[0]
        outputs = np.stack([augment_image(source, rng) for _ in range(64)])
        self.assertEqual(outputs.shape, (64, 32, 32, 3))
        self.assertEqual(outputs.dtype, np.float32)
        self.assertTrue(np.all((outputs >= 0) & (outputs <= 1)))
        unchanged = np.all(outputs == source, axis=(1, 2, 3))
        self.assertTrue(unchanged.any() and not unchanged.all())
        red = outputs[:, :, :, 0]
        self.assertTrue(np.all(red[:, :, :16].sum((1, 2)) > red[:, :, 16:].sum((1, 2))))

    def test_epochs_reproducible_and_aligned(self):
        self.images[:, 0, 0, 2] = np.arange(9) / 10
        original = self.images.copy()
        batches = training_batches(self.images, self.labels, 4)
        repeat = training_batches(self.images, self.labels, 4)
        baseline = training_batches(self.images, self.labels, 4, augment=False)
        epochs = []
        for _ in range(2):
            seen = {}
            for size in (4, 4, 1):
                x, y = next(batches)
                x2, y2 = next(repeat)
                raw, targets = next(baseline)
                ids = y.argmax(axis=1)
                self.assertEqual(len(x), size)
                np.testing.assert_array_equal(y, targets)
                np.testing.assert_array_equal(raw, original[ids])
                np.testing.assert_array_equal(x, x2)
                np.testing.assert_array_equal(y, y2)
                seen.update(zip(ids, x))
            self.assertEqual(set(seen), set(range(9)))
            epochs.append(seen)
        self.assertTrue(any(not np.array_equal(epochs[0][i], epochs[1][i]) for i in range(9)))
        np.testing.assert_array_equal(self.images, original)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            next(training_batches(self.images, self.labels[:-1]))

    @unittest.skipUnless(find_spec("tensorflow"), "TensorFlow required for fit")
    def test_keras_fit(self):
        from tensorflow import keras

        model = keras.Sequential([
            keras.layers.Input((32, 32, 3)),
            keras.layers.GlobalAveragePooling2D(),
            keras.layers.Dense(9, activation="softmax"),
        ])
        model.compile(optimizer="adam", loss="categorical_crossentropy")
        history = model.fit(
            training_batches(self.images, self.labels, 4),
            steps_per_epoch=3, epochs=2, shuffle=False, verbose=0,
            validation_data=(self.images, self.labels),
        )
        self.assertEqual(len(history.history["val_loss"]), 2)
