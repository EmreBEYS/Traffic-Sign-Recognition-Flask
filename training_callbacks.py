"""Validation-driven training and export for the Flask classifier."""

import math
from pathlib import Path

from tensorflow.keras.callbacks import (
    CSVLogger, Callback, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau,
)
from tensorflow.keras.models import load_model


class CheckValidationLoss(Callback):
    """Do not replace a usable checkpoint with an invalid run."""

    def on_epoch_end(self, epoch, logs=None):
        loss = (logs or {}).get("val_loss")
        if loss is None or not math.isfinite(loss):
            raise ValueError(f"Missing or non-finite val_loss at epoch {epoch + 1}")


def build_callbacks(checkpoint: Path, history_csv: Path):
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    history_csv.parent.mkdir(parents=True, exist_ok=True)
    # Keras interprets braces in checkpoint paths as epoch format fields.
    literal_path = str(checkpoint).replace("{", "{{").replace("}", "}}")
    return [
        CheckValidationLoss(),
        ModelCheckpoint(
            literal_path, monitor="val_loss", mode="min",
            save_best_only=True, verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss", mode="min", min_delta=0.0,
            factor=0.5, patience=3, min_lr=1e-6, verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss", mode="min", patience=8,
            restore_best_weights=True, verbose=1,
        ),
        CSVLogger(str(history_csv), append=False),
    ]


def export_best(checkpoint: Path, destination: Path):
    """Keep the app's H5 path while retaining the full best Keras checkpoint."""
    best = load_model(checkpoint, compile=False)
    best.save(destination, include_optimizer=False)
