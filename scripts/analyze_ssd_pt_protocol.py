"""Пересчитать официальные SSD-PT train/dev/eval протоколы без аудио.

Скачать только SSD_PT_protocols.zip со страницы DOI 10.57979/UC876E,
затем передать локальный ZIP: python scripts/analyze_ssd_pt_protocol.py FILE.zip
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys
from zipfile import ZipFile


def summarize_protocol(path: Path) -> dict[str, Counter[str]]:
    """Вернуть counts attack/label по split, проверяя 10-польный формат."""
    summary: dict[str, Counter[str]] = {}
    with ZipFile(path) as archive:
        for member in archive.namelist():
            filename = member.lower()
            split = next((name for name in ("train", "dev", "eval") if name in filename and filename.endswith(".tsv")), None)
            if split is None:
                continue
            counts: Counter[str] = Counter()
            for line in archive.read(member).decode("utf-8").splitlines():
                fields = line.split()
                if len(fields) != 10:
                    raise ValueError(f"{member}: ожидались 10 полей, получено {len(fields)}")
                label = fields[8].lower()
                attack = fields[7].lower()
                if label == "bonafide":
                    counts["REAL"] += 1
                elif label == "spoof":
                    if "rvc" in attack:
                        counts["RVC"] += 1
                    elif "coqui" in attack:
                        counts["Coqui"] += 1
                    else:
                        counts[f"OTHER:{attack}"] += 1
                else:
                    raise ValueError(f"{member}: неизвестная метка {label}")
            summary[split] = counts
    if set(summary) != {"train", "dev", "eval"}:
        raise ValueError(f"Не найдены все split: {sorted(summary)}")
    return summary


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    for split, counts in summarize_protocol(Path(sys.argv[1])).items():
        print(split, dict(counts), "total", sum(counts.values()))


if __name__ == "__main__":
    main()
