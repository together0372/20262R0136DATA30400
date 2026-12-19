"""Exercise the real export path using synthetic IDs, without training or course data."""

import hashlib
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import main


class ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ids = [f"Q{i}" for i in range(19858)]
        cls.items = np.array([f"I{i}" for i in range(50000)])
        cls.rows = np.tile(np.arange(10), (len(cls.ids), 1))
        header = "query_id," + ",".join(f"item_id_{i}" for i in range(1, 11))
        suffix = "," + ",".join(cls.items[:10])
        cls.csv = ("\r\n".join([header, *(q + suffix for q in cls.ids)]) + "\r\n").encode()
        cls.counts = [1568, 4467, 1503]

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        self.enterContext(patch.object(main, "EXPECTED", hashlib.sha256(self.csv).hexdigest()))
        self.enterContext(patch.dict(os.environ, STUDENT_ID=""))

    def test_preserves_previous_results_on_count_mismatch(self):
        main.export(self.out, self.ids, self.items, self.rows, self.counts)
        before = (self.out / "validation.json").read_bytes()
        self.assertEqual((self.out / "submission.csv").read_bytes(), self.csv)
        with patch.dict(os.environ, STUDENT_ID="123"), self.assertRaisesRegex(ValueError, "counts"):
            main.export(self.out, self.ids, self.items, self.rows, [0, 0, 0])
        self.assertFalse((self.out / "123_final.csv").exists())
        self.assertEqual((self.out / "validation.json").read_bytes(), before)
        self.assertTrue((self.out / "failed_validation.json").is_file())
        self.assertEqual((self.out / "prediction.tmp").read_bytes(), self.csv)

    def test_changed_ranking_stays_temporary(self):
        with self.assertRaisesRegex(ValueError, "digest"):
            main.export(self.out, self.ids, self.items, self.rows[:, ::-1], self.counts)
        self.assertFalse((self.out / "submission.csv").exists())
        self.assertFalse((self.out / "validation.json").exists())
        self.assertTrue((self.out / "prediction.tmp").exists())

    def test_protects_existing_submission(self):
        target = self.out / "submission.csv"
        target.write_bytes(b"previous submission")
        with self.assertRaises(FileExistsError):
            main.export(self.out, self.ids, self.items, self.rows, self.counts)
        self.assertEqual(target.read_bytes(), b"previous submission")
