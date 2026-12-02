"""Synthetic test of post-write verification; no model or Drive bytes are used."""

from pathlib import Path
import tempfile
import unittest

from audio_deepfake_detector.src.drive_checkpoint_io import file_sha256, publish_verified


class DriveCheckpointIOTest(unittest.TestCase):
    def test_publish_and_detect_stale_replace(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            work = root / "local"
            target = root / "drive/run/best_model.pth"
            checksum = publish_verified(lambda path: path.write_bytes(b"epoch 11"), target, work)
            self.assertEqual(target.read_bytes(), b"epoch 11")
            self.assertEqual(checksum, file_sha256(target))
            def stale_replace(partial, destination):
                partial.unlink()  # Simulates a mount that leaves the old target in place.
            with self.assertRaisesRegex(ValueError, "не совпадает"):
                publish_verified(lambda path: path.write_bytes(b"epoch 12"),
                                 target, work, replace_fn=stale_replace)
            self.assertEqual(target.read_bytes(), b"epoch 11")


if __name__ == "__main__":
    unittest.main()
