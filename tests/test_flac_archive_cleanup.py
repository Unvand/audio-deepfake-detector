"""Synthetic TAR tests: no project audio is deleted or downloaded."""

import csv
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from audio_deepfake_detector.src.flac_archive_cleanup import (
    CONFIRMATION, audit_flac_archives, delete_audited_flac,
    delete_fast_archived_flac, fast_tar_audit, sha256_file,
)


class FlacArchiveAuditTest(unittest.TestCase):
    def make_case(self, root):
        source, archives, local = (root / name for name in ("prepared_v1", "prepared_v1_tar", "local"))
        source.mkdir(); archives.mkdir(); local.mkdir()
        names = ["train/a.flac", "validation/b.flac", "test_unseen/c.flac"]
        with (source / "ruasd_segments_manifest.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["audio_path", "split", "sample_id", "segment_id", "label"])
            writer.writeheader()
            for i, name in enumerate(names):
                writer.writerow({"audio_path": name, "split": name.split("/")[0],
                                 "sample_id": f"s{i}", "segment_id": f"g{i}", "label": "real"})
                path = source / name
                path.parent.mkdir()
                path.write_bytes(b"fLaC" + bytes([i]) * 13)
        version = archives / sha256_file(source / "ruasd_segments_manifest.csv")
        for split, name in (("train", names[0]), ("validation", names[1])):
            folder = version / split
            folder.mkdir(parents=True)
            payload = (source / name).read_bytes()
            tar = folder / "part-0000.tar"
            with tarfile.open(tar, "w") as packed:
                header = tarfile.TarInfo(name)
                header.size = len(payload)
                packed.addfile(header, io.BytesIO(payload))
            (folder / "plan.json").write_text(json.dumps({"shards": [{"members": {name: len(payload)},
                                                                    "bytes": tar.stat().st_size}]}))
            (folder / "part-0000.json").write_text(json.dumps({"sha256": sha256_file(tar),
                "members": {name: hashlib.sha256(payload).hexdigest()}}))
        return source, archives, local

    def test_coverage_bytes_and_dry_run(self):
        with tempfile.TemporaryDirectory() as temp:
            source, archives, local = self.make_case(Path(temp))
            expected = {"train": 1, "validation": 1, "test_unseen": 1}
            plan = audit_flac_archives(source, archives, local, expected_counts=expected, reserve_bytes=0)
            self.assertEqual(plan["archived_files"], 2)
            self.assertEqual(plan["unarchived_test_files"], 1)
            self.assertEqual(plan["reclaimable_bytes"], 34)
            self.assertEqual({row["audio_path"].split("/")[0] for row in plan["candidates"]},
                             {"train", "validation"})
            result = delete_audited_flac(source, archives, local, plan)
            self.assertTrue(result["dry_run"])
            self.assertTrue((source / "train/a.flac").exists())
            self.assertTrue((source / "test_unseen/c.flac").exists())
            with self.assertRaises(ValueError):
                delete_audited_flac(source, archives, local, plan, dry_run=False,
                                    execute_delete=True, confirmation="wrong")
            self.assertTrue((source / "train/a.flac").exists())

    def test_corrupt_tar_or_source_blocks_plan(self):
        with tempfile.TemporaryDirectory() as temp:
            source, archives, local = self.make_case(Path(temp))
            expected = {"train": 1, "validation": 1, "test_unseen": 1}
            (source / "train/a.flac").write_bytes(b"fLaC" + b"x" * 13)
            with self.assertRaisesRegex(ValueError, "не равен архивной"):
                audit_flac_archives(source, archives, local, expected_counts=expected, reserve_bytes=0)
            (source / "train/a.flac").write_bytes(b"fLaC" + b"\0" * 13)
            version = archives / sha256_file(source / "ruasd_segments_manifest.csv")
            tar = version / "train/part-0000.tar"
            with tar.open("ab") as stream:
                stream.write(b"corrupt")
            with self.assertRaises(ValueError):
                audit_flac_archives(source, archives, local, expected_counts=expected, reserve_bytes=0)

    def test_same_size_tar_tampering_is_detected(self):
        with tempfile.TemporaryDirectory() as temp:
            source, archives, local = self.make_case(Path(temp))
            version = archives / sha256_file(source / "ruasd_segments_manifest.csv")
            tar = version / "validation/part-0000.tar"
            payload = bytearray(tar.read_bytes())
            payload[520] ^= 1
            tar.write_bytes(payload)
            with self.assertRaisesRegex(ValueError, "SHA-256 TAR"):
                audit_flac_archives(source, archives, local,
                                    expected_counts={"train": 1, "validation": 1,
                                                     "test_unseen": 1}, reserve_bytes=0)

    def test_fast_audit_never_hashes_source_flac(self):
        with tempfile.TemporaryDirectory() as temp:
            source, archives, local = self.make_case(Path(temp))
            expected = {"train": 1, "validation": 1, "test_unseen": 1}
            original = sha256_file
            seen = []
            def monitored(path):
                seen.append(Path(path))
                return original(path)
            with patch("audio_deepfake_detector.src.flac_archive_cleanup.sha256_file", side_effect=monitored):
                plan = fast_tar_audit(source, archives, local, expected_counts=expected,
                                      reserve_bytes=0)
            self.assertFalse(any(path.suffix == ".flac" for path in seen))
            self.assertFalse(plan["source_flac_verified"])
            self.assertEqual(plan["archived_files"], 2)
            self.assertEqual(plan["unarchived_test_files"], 1)
            self.assertEqual(plan["reclaimable_bytes"], 34)
            # Ограничение режима: изменение FLAC той же длины не обнаруживается.
            (source / "train/a.flac").write_bytes(b"fLaC" + b"x" * 13)
            fast_tar_audit(source, archives, local, expected_counts=expected, reserve_bytes=0)
            with self.assertRaisesRegex(ValueError, "не равен архивной"):
                audit_flac_archives(source, archives, local, expected_counts=expected,
                                    reserve_bytes=0)

    def test_fast_audit_rejects_changed_tar_receipt_or_manifest(self):
        expected = {"train": 1, "validation": 1, "test_unseen": 1}
        with tempfile.TemporaryDirectory() as temp:
            source, archives, local = self.make_case(Path(temp))
            version = archives / sha256_file(source / "ruasd_segments_manifest.csv")
            tar = version / "train/part-0000.tar"
            changed = bytearray(tar.read_bytes())
            changed[520] ^= 1
            tar.write_bytes(changed)
            with self.assertRaisesRegex(ValueError, "SHA-256 TAR"):
                fast_tar_audit(source, archives, local, expected_counts=expected,
                               reserve_bytes=0)
        with tempfile.TemporaryDirectory() as temp:
            source, archives, local = self.make_case(Path(temp))
            version = archives / sha256_file(source / "ruasd_segments_manifest.csv")
            receipt = version / "train/part-0000.json"
            data = json.loads(receipt.read_text())
            data["members"]["train/a.flac"] = "0" * 64
            receipt.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "файла внутри TAR"):
                fast_tar_audit(source, archives, local, expected_counts=expected,
                               reserve_bytes=0)
        with tempfile.TemporaryDirectory() as temp:
            source, archives, local = self.make_case(Path(temp))
            with (source / "ruasd_segments_manifest.csv").open("a") as stream:
                stream.write("train/extra.flac,train,s3,g3,real\n")
            with self.assertRaises(ValueError):
                fast_tar_audit(source, archives, local, expected_counts=expected,
                               reserve_bytes=0)

    def test_fast_delete_resumes_interrupted_batch(self):
        with tempfile.TemporaryDirectory() as temp:
            source, archives, local = self.make_case(Path(temp))
            expected = {"train": 1, "validation": 1, "test_unseen": 1}
            plan = fast_tar_audit(source, archives, local, expected_counts=expected,
                                  reserve_bytes=0)
            journal = Path(temp) / "journal.jsonl"
            common = dict(journal_path=journal, confirmation=CONFIRMATION,
                          expected_files=2, expected_bytes=34, batch_size=2,
                          expected_counts=expected, reserve_bytes=0)
            preview = delete_fast_archived_flac(source, archives, local, plan, **common)
            self.assertTrue(preview["dry_run"])
            self.assertTrue((source / "train/a.flac").exists())
            with self.assertRaises(PermissionError):
                delete_fast_archived_flac(source, archives, local, plan,
                                          dry_run=False, execute_delete=True, **common)
            original_unlink = Path.unlink
            called = 0
            def interrupted(path):
                nonlocal called
                called += 1
                if called == 2:
                    raise OSError("Colab disconnected")
                return original_unlink(path)
            with patch.object(Path, "unlink", interrupted):
                with self.assertRaisesRegex(OSError, "disconnected"):
                    delete_fast_archived_flac(source, archives, local, plan,
                        dry_run=False, execute_delete=True, permission_granted=True,
                        **common)
            self.assertFalse((source / "train/a.flac").exists())
            self.assertTrue((source / "validation/b.flac").exists())
            original = sha256_file
            hashed = []
            def monitored(path):
                hashed.append(Path(path))
                return original(path)
            with patch("audio_deepfake_detector.src.flac_archive_cleanup.sha256_file",
                       side_effect=monitored):
                resumed = delete_fast_archived_flac(source, archives, local, plan,
                    dry_run=False, execute_delete=True, permission_granted=True, **common)
            self.assertFalse(any(path.suffix == ".flac" for path in hashed))
            self.assertEqual(resumed["journal_deleted_files"], 2)
            self.assertEqual(resumed["pending_batches"], 0)
            journal_lines = [json.loads(line) for line in journal.read_text().splitlines()]
            self.assertEqual(journal_lines[-1]["audio_paths"],
                             ["train/a.flac", "validation/b.flac"])
            self.assertFalse((source / "validation/b.flac").exists())
            self.assertTrue((source / "test_unseen/c.flac").exists())
            self.assertTrue((source / "ruasd_segments_manifest.csv").exists())
            self.assertTrue(any(archives.rglob("*.tar")))


if __name__ == "__main__":
    unittest.main()
