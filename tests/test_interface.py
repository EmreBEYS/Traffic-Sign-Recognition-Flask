import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import app


class InterfaceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        config = patch.dict(app.config, REPORTS_DIR=self.root)
        config.start()
        self.addCleanup(config.stop)
        self.client = app.test_client()

    def test_missing_or_corrupt_reports(self):
        folder = self.root / "training"
        folder.mkdir()
        (folder / "history.csv").write_text("epoch,accuracy\n0,NaN\n")
        (self.root / "test").mkdir()
        (self.root / "test/metrics.json").write_text("{")
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("python train_model.py", response.text)
        self.assertIn("python evaluate.py", response.text)
        self.assertNotIn("<canvas", response.text)

    def test_real_report_fields_only(self):
        (self.root / "training").mkdir()
        (self.root / "training/history.csv").write_text(
            "epoch,accuracy,val_accuracy,loss,val_loss\n0,0.75,0.8,1.25,1.2\n"
        )
        for split in ("validation", "test"):
            (self.root / split).mkdir()
            (self.root / split / "metrics.json").write_text(json.dumps({
                "split": split, "accuracy": 0.87, "macro_precision": 0.83,
                "macro_recall": 0.82, "macro_f1": 0.8125, "private": "not for display"
            }))
        response = self.client.get("/")
        self.assertEqual(response.text.count("<canvas"), 2)
        self.assertEqual(response.text.count("%81,25"), 2)
        self.assertNotIn("not for display", response.text)

    def test_asset_scope(self):
        for name in ("style.css", "app.js"):
            with self.client.get("/ui/" + name) as response:
                self.assertEqual(response.status_code, 200)
                self.assertIn("script-src 'self'", response.headers["Content-Security-Policy"])
        self.assertEqual(self.client.get("/static/uploads/00000.ppm").status_code, 404)
