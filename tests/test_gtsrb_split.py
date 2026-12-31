import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from gtsrb_split import load_images, split_tracks, track_id


class TrackTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for label in range(2):
            folder = self.root / f"{label:05d}"
            folder.mkdir()
            (folder / "GT.csv").touch()
            for track in range(5):
                for frame in range(3):
                    Image.new("RGB", (4, 4), (255 * label, track, frame)).save(
                        folder / f"{track:05d}_{frame:05d}.ppm"
                    )

    def test_disjoint_complete_balanced_and_repeatable(self):
        train, val = split_tracks(self.root, 2)
        self.assertEqual((train, val), split_tracks(self.root, 2))
        self.assertEqual((len(train), len(val)), (24, 6))
        self.assertEqual({p for p, _ in train + val}, set(self.root.rglob("*.ppm")))
        self.assertFalse({g for _, g in train} & {g for _, g in val})
        for rows in (train, val):
            self.assertEqual({g[0] for _, g in rows}, {0, 1})
            for path, group in rows:
                self.assertEqual(group, (int(path.parent.name), int(path.stem[:5])))
        images, labels = load_images(val, 32)
        self.assertEqual(images.shape, (6, 32, 32, 3))
        self.assertEqual(images[:, 0, 0, 0].tolist(), labels.tolist())

    def test_repackaged_names(self):
        self.assertEqual(track_id(Path("00001_00007_00012.png"), 1), (1, 7))
        with self.assertRaises(ValueError):
            track_id(Path("00002_00007_00012.png"), 1)

    def test_unknown_name(self):
        (self.root / "00000" / "photo.jpg").touch()
        with self.assertRaisesRegex(ValueError, "track"):
            split_tracks(self.root, 2)

    def test_missing_class(self):
        with self.assertRaisesRegex(ValueError, "class 2"):
            split_tracks(self.root, 3)

    def test_single_track(self):
        folder = self.root / "2"
        folder.mkdir()
        (folder / "00001_00000.png").touch()
        (folder / "00001_00001.png").touch()
        with self.assertRaisesRegex(ValueError, "two distinct"):
            split_tracks(self.root, 3)
