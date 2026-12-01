"""Проверки совместимости эпох и безопасного плана очистки без удаления данных."""

from pathlib import Path
import tempfile
import unittest

from audio_deepfake_detector.src.drive_cleanup import checked_cleanup, feature_cache_plan
from audio_deepfake_detector.src.xlsr_checkpoint_audit import audit_states, epoch_numbers


class CheckpointAuditTest(unittest.TestCase):
    def setUp(self):
        self.history = [
            {"epoch": 1, "validation_source": {"f1": 0.7}},
            {"epoch": 2, "validation_source": {"f1": 0.8}},
            {"epoch": 3, "validation_source": {"f1": 0.9}},
        ]
        self.best = {"epoch": 2, "best_f1": 0.9, "config": {"threshold": 0.5}, "cache_identity": {"a": 1}}
        self.last = {"epoch": 3, "best_f1": 0.9, "config": {"threshold": 0.5}, "cache_identity": {"a": 1}}

    def test_legacy_and_explicit_epoch_conventions(self):
        self.assertEqual(epoch_numbers(self.best, kind="best"), (2, 3))
        self.assertEqual(epoch_numbers(self.last, kind="last"), (2, 3))
        self.assertTrue(audit_states(self.best, self.history, self.last)["ok"])
        explicit = dict(self.best, epoch_index=2, epoch_number=3)
        self.assertTrue(audit_states(explicit, self.history, self.last)["ok"])

    def test_wrong_best_epoch_is_detected(self):
        stale = dict(self.best, epoch=1)
        result = audit_states(stale, self.history, self.last)
        self.assertFalse(result["ok"])
        self.assertIn("эпоха 2", result["problems"][0])
        with self.assertRaises(ValueError):
            epoch_numbers(dict(self.best, epoch_index=1, epoch_number=11), kind="best")

    def test_cache_identity_mismatch_is_detected(self):
        bad = dict(self.last, cache_identity={"a": 2})
        self.assertFalse(audit_states(self.best, self.history, bad)["ok"])

    def test_resume_can_increase_total_epochs(self):
        best = dict(self.best, config={"threshold": 0.5, "epochs": 3})
        last = dict(self.last, config={"threshold": 0.5, "epochs": 15})
        self.assertTrue(audit_states(best, self.history, last)["ok"])


class CleanupSafetyTest(unittest.TestCase):
    def test_allowlist_and_dry_run_do_not_delete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "training_xlsr_v1/feature_cache/xlsr_baseline_v1/train"
            cache.mkdir(parents=True)
            shard = cache / "part-0000.npz"
            shard.write_bytes(b"synthetic cache")
            protected = root / "prepared_v1/train/audio.flac"
            protected.parent.mkdir(parents=True)
            protected.write_bytes(b"private audio placeholder")
            (cache / "best_model.pth").write_bytes(b"protected")
            plan = feature_cache_plan(root)
            self.assertEqual(len(plan), 1)
            self.assertEqual(plan[0]["size"], len(b"synthetic cache"))
            outcome = checked_cleanup(root, plan, audit_ok=False)
            self.assertTrue(outcome["dry_run"])
            self.assertTrue(shard.exists() and protected.exists())
            with self.assertRaises(ValueError):
                checked_cleanup(root, plan, audit_ok=False, dry_run=False,
                                execute_delete=True, confirmation="DELETE VERIFIED XLSR FEATURE CACHE",
                                expected_files=1, expected_bytes=len(b"synthetic cache"),
                                journal_path=root / "journal.jsonl")
            shard.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                checked_cleanup(root, plan, audit_ok=True)
            self.assertTrue(shard.exists() and protected.exists())

    def test_symlinked_cache_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "outside"
            target.mkdir()
            cache = root / "training_xlsr_v1/feature_cache/xlsr_baseline_v1"
            cache.parent.mkdir(parents=True)
            cache.symlink_to(target, target_is_directory=True)
            with self.assertRaises(ValueError):
                feature_cache_plan(root)


if __name__ == "__main__":
    unittest.main()
