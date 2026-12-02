"""Synthetic TAR tests: no project audio is deleted or downloaded."""

import csv
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

from audio_deepfake_detector.src.flac_archive_cleanup import (
    audit_flac_archives, delete_audited_flac, sha256_file,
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


if __name__ == "__main__":
    unittest.main()
