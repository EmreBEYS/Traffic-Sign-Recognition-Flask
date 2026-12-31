"""Evaluate the 43-class CNN on grouped validation or labeled GTSRB test data."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from calibration import BINS, calibration_stats, collect_scores, load_logits_model, read_temperature
from gtsrb_split import split_tracks
from labels import classes

N = len(classes)


def read_test_rows(csv_path, root):
    """Read official Filename;ClassId or repackaged Path,ClassId annotations."""
    rows = []
    seen = set()
    root = root.resolve()
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        delimiter = ";" if ";" in stream.readline() else ","
        stream.seek(0)
        reader = csv.DictReader(stream, delimiter=delimiter)
        fields = reader.fieldnames or []
        key = "Filename" if "Filename" in fields else "Path"
        if key not in fields or "ClassId" not in fields:
            raise ValueError("Expected Filename or Path and ClassId columns")
        for row in reader:
            path = (root / row[key]).resolve()
            label = int(row["ClassId"])
            if label not in classes or path in seen or not path.is_relative_to(root):
                raise ValueError(f"Invalid or duplicate test row {reader.line_num}: {row}")
            if not path.is_file():
                raise FileNotFoundError(path)
            seen.add(path)
            rows.append((path, (label, None)))
    if not rows:
        raise ValueError("Empty test set")
    return rows


def confusion_counts(scores, actual):
    matrix = np.zeros((N, N), dtype=np.int64)
    np.add.at(matrix, (actual, scores.argmax(axis=1)), 1)
    return matrix


def predict_matrix(model, rows, batch_size=64):
    return confusion_counts(*collect_scores(model, rows, N, batch_size))


def reliability_report(logits, labels, temperature, output):
    from matplotlib.figure import Figure

    output.mkdir(parents=True, exist_ok=True)
    report = {"temperature": temperature, "bin_count": BINS,
              "raw": calibration_stats(logits, labels)}
    if temperature is not None:
        report["calibrated"] = calibration_stats(logits, labels, temperature)
    figure = Figure(figsize=(6, 6), tight_layout=True)
    ax = figure.subplots()
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    for key in ("raw", "calibrated"):
        if key in report:
            bins = report[key]["bins"]
            ax.plot([b["confidence"] for b in bins], [b["accuracy"] for b in bins],
                    "o-", label=f"{key} (ECE {report[key]['ece']:.4f})")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean confidence", ylabel="Accuracy",
           title="Reliability diagram")
    ax.legend()
    figure.savefig(output / "reliability.png", dpi=150)
    return report


def metrics(matrix):
    """Rows are actual classes. Undefined ratios count as zero."""
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    tp = matrix.diagonal()
    if not support.sum():
        raise ValueError("No samples to evaluate")
    precision = tp / np.maximum(predicted, 1)
    recall = tp / np.maximum(support, 1)
    f1 = 2 * tp / np.maximum(support + predicted, 1)
    summary = {
        "samples": int(support.sum()),
        "accuracy": float(tp.sum() / support.sum()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "missing_classes": np.flatnonzero(support == 0).tolist(),
    }
    return summary, np.column_stack((precision, recall, f1))


def plot_matrix(matrix, path):
    cell, margin = 40, 80
    width = N * cell + margin
    image = Image.new("RGB", (width + 20, width + 20), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    draw.text((margin, 10), "Predicted class (columns)   /   True class (rows)"
              "   |   Counts, shaded by row percentage", fill="#183047", font=font)
    for i, row in enumerate(matrix):
        center = margin + i * cell + cell // 2
        for xy in ((center, 55), (53, center)):
            draw.text(xy, str(i), anchor="mm", fill="#183047", font=font)
        total = max(int(row.sum()), 1)
        for j, count in enumerate(row):
            x, y = margin + j * cell, margin + i * cell
            ratio = count / total
            tone = (7, 89, 133) if i == j else (185, 56, 18)
            color = tuple(round(245 + (v - 245) * ratio ** 0.5) for v in tone)
            draw.rectangle((x, y, x + cell - 2, y + cell - 2), fill=color)
            if count:
                draw.text((x + 19, y + 19), str(count), anchor="mm",
                          fill="white" if ratio > 0.4 else "#142337", font=font)
    image.save(path)


def write_reports(matrix, output, split, calibration=None):
    summary, scores = metrics(matrix)
    summary["split"] = split
    if calibration is not None:
        summary["calibration"] = calibration
    output.mkdir(parents=True, exist_ok=True)
    with (output / "classification_report.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "class_name", "precision", "recall", "f1", "support"])
        for i, row in enumerate(scores):
            writer.writerow([i, classes[i], *row, matrix[i].sum()])
    with (output / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["actual/predicted", *range(N)])
        for i, row in enumerate(matrix):
            writer.writerow([i, *row])
    plot_matrix(matrix, output / "confusion_matrix.png")
    report = json.dumps(summary, indent=2, allow_nan=False)
    (output / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/traffic_sign_model.h5"))
    parser.add_argument("--data", type=Path, default=Path("DataSet/WorkingDataSet"))
    parser.add_argument("--test-csv", type=Path, help="Use labeled test data instead of validation")
    parser.add_argument("--test-root", type=Path, help="Base for paths in the test CSV")
    parser.add_argument("--output", type=Path, default=Path("reports"))
    args = parser.parse_args()
    if args.test_root and not args.test_csv:
        parser.error("--test-root requires --test-csv")
    if not args.model.is_file():
        parser.error(f"Missing model: {args.model}. Run python train_model.py first.")
    if args.test_csv:
        split = "test"
        rows = read_test_rows(args.test_csv, args.test_root or args.test_csv.parent)
    else:
        split = "validation"
        _, rows = split_tracks(args.data, N, seed=42)

    model = load_logits_model(args.model)
    logits, labels = collect_scores(model, rows, N)
    output = args.output / split
    report = reliability_report(logits, labels, read_temperature(args.model), output)
    write_reports(confusion_counts(logits, labels), output, split, report)


if __name__ == "__main__":
    main()
