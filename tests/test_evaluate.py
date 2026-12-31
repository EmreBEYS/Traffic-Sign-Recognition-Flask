import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np
from PIL import Image

from evaluate import metrics, predict_matrix, read_test_rows, write_reports


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_asymmetric_counts_and_macro_average(self):
        summary, scores = metrics(np.array([[2, 1, 0], [0, 1, 0], [0, 1, 0]]))
        np.testing.assert_allclose(scores, [[1, 2/3, 0.8], [1/3, 1, 0.5], [0, 0, 0]])
        self.assertAlmostEqual(summary["macro_f1"], 1.3 / 3)
        self.assertAlmostEqual(summary["macro_precision"], 4 / 9)
        self.assertAlmostEqual(summary["macro_recall"], 5 / 9)
        self.assertAlmostEqual(summary["accuracy"], 0.6)

    def test_batched_predictions_and_reports(self):
        annotations = self.root / "GT-final_test.csv"
        lines = ["Filename;ClassId"]
        for i in range(43):
            Image.new("RGB", (8, 8)).save(self.root / f"{i}.ppm")
            lines.append(f"{i}.ppm;{i}")
        annotations.write_text("\n".join(lines), encoding="utf-8")
        rows = read_test_rows(annotations, self.root)
        model = Mock()
        scores = np.eye(43)
        scores[0] = scores[1]
        model.predict.side_effect = [scores[:32], scores[32:]]
        matrix = predict_matrix(model, rows, batch_size=32)
        self.assertEqual(matrix[0, 1], 1)
        self.assertEqual(matrix.sum(), 43)
        write_reports(matrix, self.root, "test")
        report = json.loads((self.root / "metrics.json").read_text())
        self.assertAlmostEqual(report["macro_f1"], (41 + 2/3) / 43)
        with (self.root / "classification_report.csv").open(encoding="utf-8-sig") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 43)
        with (self.root / "confusion_matrix.csv").open() as f:
            self.assertEqual(list(csv.reader(f))[1][2], "1")
        with Image.open(self.root / "confusion_matrix.png") as image:
            image.verify()

    def test_path_csv_and_duplicate_detection(self):
        path = self.root / "Test.csv"
        (self.root / "image.png").touch()
        path.write_text("Path,ClassId\nimage.png,3\n")
        self.assertEqual(read_test_rows(path, self.root)[0][1][0], 3)
        path.write_text("Path,ClassId\nimage.png,3\nimage.png,4\n")
        with self.assertRaises(ValueError):
            read_test_rows(path, self.root)

    def test_invalid_predictions(self):
        path = self.root / "image.png"
        Image.new("RGB", (8, 8)).save(path)
        for scores in (np.zeros((1, 42)), np.full((1, 43), np.nan)):
            model = Mock()
            model.predict.return_value = scores
            with self.assertRaises(ValueError):
                predict_matrix(model, [(path, (0, None))])

    def test_missing_classes_and_empty_set(self):
        summary, scores = metrics(np.array([[1, 0], [0, 0]]))
        self.assertEqual(summary["missing_classes"], [1])
        self.assertEqual(summary["macro_f1"], 0.5)
        self.assertTrue(np.isfinite(scores).all())
        with self.assertRaises(ValueError):
            metrics(np.zeros((43, 43)))
