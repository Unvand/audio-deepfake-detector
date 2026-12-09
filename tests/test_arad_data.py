"""Локальные тесты подготовки ArAD; полный корпус не скачивается."""

import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import io
import importlib.util

import numpy as np
import pandas as pd

from audio_deepfake_detector.src.arad_data import (
    SOURCE_LABELS, manifest_sha256, normalize_label, segment_manifest,
    select_pilot, waveform_window, scan_arad, load_parquet_audio,
)


class AradDataTest(unittest.TestCase):
    def metadata(self):
        rows = []
        for split, count in (("train", 12), ("test", 2)):
            for label in ("real", "fake"):
                for index in range(count):
                    sample_id = f"arad:{split}:{label}:{index}"
                    rows.append({"sample_id": sample_id,
                        "audio_path": f"data/{split}-00000.parquet#row={index + (count if label == 'fake' else 0)}",
                        "label": label, "label_id": int(label == "fake"),
                        "speaker_id": "UNKNOWN", "source_dataset": "ArAD",
                        "generator_id": "UNKNOWN",
                        "attack_type": "RVC" if label == "fake" else "bonafide",
                        "language": "ar", "split": split, "duration_sec": 5.5,
                        "sample_rate": 16000, "source_recording_id": "UNKNOWN",
                        "content_sha256": sample_id, "dataset_revision": "test-revision"})
        return pd.DataFrame(rows)

    def test_label_mapping_is_explicit_and_reversed(self):
        self.assertEqual(normalize_label(0, SOURCE_LABELS), ("fake", 1))
        self.assertEqual(normalize_label(1, SOURCE_LABELS), ("real", 0))
        with self.assertRaises(ValueError):
            normalize_label(0, {0: "real", 1: "fake"})

    def test_pilot_excludes_author_test_and_keeps_sources_together(self):
        metadata = self.metadata()
        pilot = select_pilot(metadata, per_class=5, seed=42)
        self.assertEqual(set(pilot.split), {"train", "validation"})
        self.assertEqual(pilot.label.value_counts().to_dict(), {"real": 5, "fake": 5})
        self.assertTrue(set(pilot.sample_id).isdisjoint(set(metadata.loc[metadata.split.eq("test"), "sample_id"])))
        self.assertFalse(pilot.groupby("sample_id").split.nunique().gt(1).any())
        self.assertTrue(pilot.equals(select_pilot(metadata, per_class=5, seed=42)))
        segments = segment_manifest(pilot)
        self.assertEqual(len(segments), 20)
        self.assertEqual(set(segments.valid_duration_sec), {4.0, 1.5})
        self.assertFalse(segments.segment_id.duplicated().any())
        self.assertEqual(manifest_sha256(segments), manifest_sha256(segments))

    def test_duplicate_between_author_splits_is_rejected(self):
        metadata = self.metadata()
        metadata.loc[metadata.split.eq("test"), "content_sha256"] = metadata.iloc[0].content_sha256
        with self.assertRaisesRegex(ValueError, "train/test"):
            select_pilot(metadata)

    def test_waveform_padding_and_valid_mask(self):
        wave = np.ones(24000, dtype=np.float32)
        segment, mask = waveform_window(wave, 16000, 0)
        self.assertEqual(segment.shape, (64000,))
        self.assertEqual(int(mask.sum()), 24000)
        self.assertTrue(np.all(segment[24000:] == 0))
        with self.assertRaises(ValueError):
            waveform_window(wave, 16000, 1)

    @unittest.skipUnless(importlib.util.find_spec("pyarrow") and importlib.util.find_spec("soundfile"),
                         "Для Parquet round-trip нужны pyarrow и soundfile")
    def test_parquet_audio_round_trip_without_exporting_wav(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        import soundfile as sf
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data").mkdir()
            records = []
            for label, amplitude in ((0, 0.1), (1, 0.2), (0, 0.3), (1, 0.4)):
                output = io.BytesIO()
                sf.write(output, np.ones(8000, dtype=np.float32) * amplitude,
                         16000, format="WAV")
                records.append({"audio": {"bytes": output.getvalue(), "path": None},
                                "label": label})
            pq.write_table(pa.Table.from_pylist(records), root / "data/train-00000.parquet",
                           row_group_size=2)
            frame = scan_arad(root, {"revision": "synthetic"}, splits=("train",))
            self.assertEqual(frame.label.value_counts().to_dict(), {"real": 2, "fake": 2})
            self.assertEqual(frame.sample_rate.unique().tolist(), [16000])
            self.assertEqual(frame.channels.unique().tolist(), [1])
            wave, rate, channels = load_parquet_audio(root, frame.iloc[3].audio_path)
            self.assertEqual((len(wave), rate, channels), (8000, 16000, 1))
            self.assertEqual(list(root.rglob("*.wav")), [])


if __name__ == "__main__":
    unittest.main()
