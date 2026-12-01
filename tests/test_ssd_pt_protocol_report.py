"""Проверка разбора официального формата SSD-PT на маленьком ZIP."""

from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from scripts.analyze_ssd_pt_protocol import summarize_protocol


class SSDPTProtocolTest(unittest.TestCase):
    def test_counts_and_rejects_invalid_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "protocol.zip"
            valid = "\n".join((
                "x real_1 x x x x x bonafide bonafide x",
                "x fake_1 x x x x x RVC spoof x",
                "x fake_2 x x x x x Coqui spoof x",
            ))
            with ZipFile(path, "w") as archive:
                for split in ("train", "dev", "eval"):
                    archive.writestr(f"SSD_PT_protocols/SSD_PT.{split}.tsv", valid)
            result = summarize_protocol(path)
            self.assertEqual(result["train"], {"REAL": 1, "RVC": 1, "Coqui": 1})
            with ZipFile(path, "w") as archive:
                for split in ("train", "dev", "eval"):
                    archive.writestr(f"SSD_PT_protocols/SSD_PT.{split}.tsv", "broken line")
            with self.assertRaises(ValueError):
                summarize_protocol(path)


if __name__ == "__main__":
    unittest.main()
