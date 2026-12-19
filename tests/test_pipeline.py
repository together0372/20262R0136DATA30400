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
import data
import main
import rebuild
import ranking


class CandidateStorageTests(unittest.TestCase):
    def setUp(self):
        self.ids = np.array([[4, 9, -1], [2, -1, -1]])
        pair = np.ones((2, 3, 185), np.float32)
        pair[:, :, data.EMPTY_COLUMNS] = 0
        dense = np.arange(6, dtype=np.float32).reshape(2, 3)
        history = np.full((2, 3, 69), 3, np.float32)
        self.features = (pair, dense, history)
        for a in self.features:
            a[self.ids < 0] = 0
        self.packed = data.encode(self.ids, *self.features)

    def test_round_trip_preserves_padding_and_empty_features(self):
        result = data.restore(self.ids, self.packed)
        for actual, expected in zip(result, self.features, strict=True):
            np.testing.assert_array_equal(actual, expected, strict=True)

    def test_single_row_cannot_broadcast_across_multiple_candidates(self):
        for key, values in self.packed.items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                data.restore(self.ids, {**self.packed, key: values[:1]})

    def test_rejects_wrong_precision(self):
        self.packed["history"] = self.packed["history"].astype(np.float16)
        with self.assertRaisesRegex(ValueError, "history"):
            data.restore(self.ids, self.packed)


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


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.args = ("example", "revision", ["weights", "tokenizer"])
        (self.path / "weights").write_bytes(b"model")
        self.download = self.enterContext(
            patch("huggingface_hub.snapshot_download", return_value=str(self.path))
        )

    def test_complete_snapshot_stays_offline(self):
        (self.path / "tokenizer").write_bytes(b"tokens")
        self.assertEqual(rebuild.checkpoint(*self.args), self.path)
        self.download.assert_called_once()
        self.assertTrue(self.download.call_args.kwargs["local_files_only"])

    def test_partial_snapshot_retries_at_the_same_revision(self):
        def download(**kwargs):
            self.assertEqual(kwargs["revision"], "revision")
            if not kwargs.get("local_files_only"):
                (self.path / "tokenizer").write_bytes(b"tokens")
            return str(self.path)

        self.download.side_effect = download
        self.assertEqual(rebuild.checkpoint(*self.args), self.path)
        self.assertEqual(self.download.call_count, 2)

    def test_empty_file_fails_before_training(self):
        (self.path / "tokenizer").touch()
        with self.assertRaisesRegex(FileNotFoundError, "tokenizer"):
            rebuild.checkpoint(*self.args)


class ProductPartitionTests(unittest.TestCase):
    def test_every_view_of_a_product_is_held_out_together(self):
        splits = ranking.splits()
        self.assertEqual(len(splits), 6)
        dev, audit = splits[-1]
        self.assertEqual((len(dev), len(audit)), (1500, 500))
        self.assertEqual(set(dev) | set(audit), set(range(2000)))
        rows = []
        for num, (train, held) in enumerate(splits):
            self.assertFalse(set(train) & set(held))
            if num < 5:
                self.assertEqual((len(train), len(held)), (1200, 300))
                self.assertEqual(set(train) | set(held), set(dev))
            rows.extend(np.r_[held, ranking.mixed(held)])
            nested = list(ranking.nested_splits([(train, held)]))
            self.assertEqual(len(nested), 3)
            self.assertCountEqual(np.concatenate([p for _, p in nested]), train)
            for sub, part in nested:
                self.assertFalse(set(sub) & set(part))
                self.assertEqual(set(sub) | set(part), set(train))
        self.assertCountEqual(rows, range(8000))

    def test_padding_is_ignored_and_ties_keep_candidate_order(self):
        p = np.array([[13, -1, 1, 3]])
        scores = np.array([[0.5, 12, 0.5, 1.0]])
        np.testing.assert_array_equal(ranking.apply(p, scores, 3), [[3, 13, 1]])
        known = np.array([[True, False, False, False]])
        np.testing.assert_allclose(ranking.history_fraction(p, known), [[1 / 3]])
