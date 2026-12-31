"""Post-hoc temperature scaling. Only training fits T, on reserved tracks."""

import hashlib
import json
from pathlib import Path
import warnings

import numpy as np

from gtsrb_split import load_images

BINS = 15


def load_logits_model(path):
    """Expose the final Dense pre-activation on a private inference copy."""
    from tensorflow import keras

    model = keras.models.load_model(path, compile=False)
    last = model.layers[-1]
    if not isinstance(last, keras.layers.Dense) or last.activation != keras.activations.softmax:
        raise ValueError("Expected a Dense softmax classifier")
    last.activation = keras.activations.linear
    return model


def collect_scores(model, rows, num_classes, batch_size=64):
    scores, labels = [], []
    for start in range(0, len(rows), batch_size):
        images, actual = load_images(rows[start:start + batch_size], 32)
        batch = np.asarray(model.predict(images, verbose=0), dtype=np.float64)
        if batch.shape != (len(actual), num_classes) or not np.isfinite(batch).all():
            raise ValueError(f"Expected {num_classes} finite scores per image, got {batch.shape}")
        scores.append(batch)
        labels.append(actual)
    return np.concatenate(scores), np.concatenate(labels)


def log_probs(logits, temperature=1.0):
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    z = np.asarray(logits, dtype=np.float64)
    shifted = (z - z.max(axis=1, keepdims=True)) / temperature
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def entropy(probabilities):
    """Shannon entropy in nats, with 0 log(0) defined as zero."""
    p = np.asarray(probabilities, dtype=np.float64)
    return -(p * np.log(p, out=np.zeros_like(p), where=p > 0)).sum(axis=-1)


def fit_temperature(logits, labels):
    # NLL is convex in inverse temperature beta. Its derivative is
    # mean(E_p[logit] - true_logit). Bisect on [0.05, 20] including T=1.
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels)
    if (z.ndim != 2 or not len(z) or not np.isfinite(z).all()
            or y.shape != (len(z),) or not np.issubdtype(y.dtype, np.integer)
            or np.any((y < 0) | (y >= z.shape[1]))):
        raise ValueError("Invalid calibration logits or labels")
    delta = z - z[np.arange(len(z)), y, None]
    lo, hi, beta = 0.05, 20.0, 1.0
    for _ in range(48):
        gradient = (np.exp(log_probs(z, 1 / beta)) * delta).sum(axis=1).mean()
        if abs(gradient) < 1e-12:
            break
        if gradient > 0:
            hi = beta
        else:
            lo = beta
        beta = (lo + hi) / 2
    return 1 / beta


def calibration_stats(logits, labels, temperature=1.0):
    lp = log_probs(logits, temperature)
    p = np.exp(lp)
    conf = p.max(axis=1)
    correct = p.argmax(axis=1) == labels
    # Equal-width [left, right) bins. Include confidence 1 in the final bin.
    indices = np.minimum((conf * BINS).astype(int), BINS - 1)
    bins = []
    ece = 0.0
    for i in range(BINS):
        mask = indices == i
        if mask.any():
            accuracy = float(correct[mask].mean())
            confidence = float(conf[mask].mean())
            ece += float(mask.mean()) * abs(accuracy - confidence)
            bins.append(dict(index=i, count=int(mask.sum()), accuracy=accuracy,
                             confidence=confidence))
    return dict(ece=ece, nll=float(-lp[np.arange(len(p)), labels].mean()),
                mean_entropy_nats=float(entropy(p).mean()), bins=bins)


def sidecar(path):
    return Path(str(path) + ".calibration.json")


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_temperature(path, temperature, samples):
    record = dict(temperature=float(temperature), samples=samples, sha256=fingerprint(path))
    sidecar(path).write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")


def read_temperature(path):
    metadata = sidecar(path)
    if not metadata.is_file():
        return None
    try:
        record = json.loads(metadata.read_text(encoding="utf-8"))
        t = float(record["temperature"])
        if not 0.05 <= t <= 20 or record["sha256"] != fingerprint(path):
            raise ValueError("Invalid temperature or mismatched model")
        return t
    except (OSError, KeyError, TypeError, ValueError, OverflowError):
        warnings.warn(f"Ignoring invalid calibration: {metadata}")
        return None


def calibrate(model_path, checkpoint, rows, num_classes):
    model = load_logits_model(model_path)
    logits, labels = collect_scores(model, rows, num_classes)
    temperature = fit_temperature(logits, labels)
    for path in (model_path, checkpoint):
        save_temperature(path, temperature, len(labels))
    print(f"Kalibrasyon: T={temperature:.5f}, {len(labels)} görüntü")
