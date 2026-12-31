"""Online training transforms for normalized RGB sign crops."""

import numpy as np
from PIL import Image, ImageFilter


def augment_image(image, rng):
    """Return a float32 RGB crop. Never mirror digits or directional arrows."""
    if rng.random() < 0.2:
        return image.copy()

    height, width = image.shape[:2]
    angle = np.deg2rad(rng.uniform(-8, 8))
    scale = rng.uniform(0.93, 1.07)
    dx, dy = rng.uniform(-0.05, 0.05, 2) * [width, height]

    # Pillow samples output -> input. Combine geometry into one interpolation.
    a, b = np.cos(angle) / scale, np.sin(angle) / scale
    cx, cy = width / 2, height / 2
    pad = int(np.ceil(max(height, width) * 0.25))
    affine = (
        a, b, pad + cx - a * (cx + dx) - b * (cy + dy),
        -b, a, pad + cy + b * (cx + dx) - a * (cy + dy),
    )
    pixels = np.rint(image * 255).astype(np.uint8)
    padded = np.pad(pixels, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    crop = Image.fromarray(padded).transform(
        (width, height), Image.Transform.AFFINE, affine, Image.Resampling.BILINEAR
    )
    if rng.random() < 0.15:
        crop = crop.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.7)))

    result = np.asarray(crop, dtype=np.float32) / 255.0
    mean = result.mean(axis=(0, 1), keepdims=True)
    result = (result - mean) * rng.uniform(0.85, 1.15) + mean
    result *= rng.uniform(0.85, 1.15)
    if rng.random() < 0.2:
        result += rng.normal(0, 0.015, result.shape)
    return np.clip(result, 0, 1).astype(np.float32, copy=False)


def training_batches(images, labels, batch_size=64, seed=42, augment=True):
    """Yield shuffled epochs, keeping label alignment and the final short batch."""
    if not len(images) or len(images) != len(labels) or batch_size <= 0:
        raise ValueError("Expected nonempty aligned images and labels and a positive batch size")
    # Keep sample order identical for augmented and baseline experiments.
    order_rng, transform_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    while True:
        order = order_rng.permutation(len(images))
        for start in range(0, len(images), batch_size):
            indices = order[start:start + batch_size]
            batch = images[indices]
            if augment:
                for i, image in enumerate(batch):
                    batch[i] = augment_image(image, transform_rng)
            yield batch, labels[indices]
