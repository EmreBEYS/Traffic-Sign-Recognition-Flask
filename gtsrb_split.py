"""Split GTSRB training images by physical sign, independently per class."""

import random
import re
from collections import defaultdict
from pathlib import Path

from PIL import Image
import numpy as np


def track_id(path, label):
    # Original track_frame.ppm or class_track_frame.png (repackaged GTSRB).
    match = re.fullmatch(r"(?:(\d+)_)?(\d+)_(\d+)", path.stem)
    if not match:
        raise ValueError(f"Cannot identify GTSRB track: {path}")
    prefix, track, _ = match.groups()
    if prefix is not None and int(prefix) != label:
        raise ValueError(f"Class prefix disagrees with directory: {path}")
    return label, int(track)


def split_tracks(root, num_classes=43, seed=42):
    """Return lists of (path, (class, track)) with about 20% validation tracks."""
    rng = random.Random(seed)
    train, val = [], []
    for label in range(num_classes):
        folders = {Path(root) / str(label), Path(root) / f"{label:05d}"}
        found = [folder for folder in folders if folder.is_dir()]
        if len(found) != 1:
            raise ValueError(f"Expected one directory for class {label} in {root}")
        groups = defaultdict(list)
        for path in sorted(found[0].iterdir()):
            if not path.is_file() or path.suffix.lower() not in {
                ".ppm", ".png", ".jpg", ".jpeg", ".bmp"
            }:
                continue
            groups[track_id(path, label)].append(path)
        if len(groups) < 2:
            raise ValueError(f"Class {label} needs at least two distinct tracks")
        val_groups = set(rng.sample(sorted(groups), max(1, round(len(groups) / 5))))
        for group, paths in groups.items():
            subset = val if group in val_groups else train
            subset.extend((path, group) for path in paths)

    overlap = {g for _, g in train} & {g for _, g in val}
    if overlap:
        raise RuntimeError(f"Shared tracks: {overlap}")
    return train, val


def split_for_calibration(root, num_classes=43, seed=42):
    """Keep validation unchanged and reserve 1/8 of the remaining tracks per class."""
    pool, val = split_tracks(root, num_classes, seed)
    groups = defaultdict(set)
    for _, group in pool:
        groups[group[0]].add(group)
    rng = random.Random(seed + 1)
    reserved = set()
    for label, tracks in groups.items():
        if len(tracks) < 2:
            raise ValueError(f"Class {label} needs at least three tracks for calibration")
        reserved.update(rng.sample(sorted(tracks), max(1, round(len(tracks) / 8))))
    train = [row for row in pool if row[1] not in reserved]
    calibration = [row for row in pool if row[1] in reserved]
    return train, val, calibration


def load_images(rows, size):
    images = np.empty((len(rows), size, size, 3), dtype=np.float32)
    labels = np.empty(len(rows), dtype=np.int64)
    for i, (path, (label, _)) in enumerate(rows):
        with Image.open(path) as image:
            images[i] = image.convert("RGB").resize((size, size))
        labels[i] = label
    images /= 255.0
    return images, labels


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default="DataSet/WorkingDataSet")
    train, val, calibration = split_for_calibration(parser.parse_args().root)
    for name, rows in (("Training", train), ("Validation", val), ("Calibration", calibration)):
        print(f"{name}: {len(rows)} images, {len({g for _, g in rows})} tracks")
    print("Shared tracks: 0")
