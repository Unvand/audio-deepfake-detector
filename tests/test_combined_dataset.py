import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from audio_deepfake_detector.src import combined_dataset as cd


def test_assignment():
    d = pd.DataFrame(
        {
            "sample_id": list("abcdefghijk"),
            "split": ["train"] * 10 + ["test"],
            "label": ["real", "fake"] * 5 + ["fake"],
            "label_id": [0, 1] * 5 + [1],
            "raw_label": [1, 0] * 5 + [0],
            "audio_path": range(11),
            "content_sha256": range(11),
            "dataset_revision": cd.REV,
        }
    )
    p = d.iloc[:2].copy()
    p.loc[0, "split"] = "validation"

    def split(x):
        return cd.split_arad(x, p, 42).set_index("sample_id").split.to_dict()

    a = split(d)
    assert a == split(d.iloc[::-1])
    assert a["a"] == "validation" and a["b"] == "train" and a["k"] == "test"
    d.loc[3, "raw_label"] = 1
    with pytest.raises(ValueError):
        split(d)


def test_weights_and_quarantine(tmp_path):
    d = pd.DataFrame(
        {
            "sample_id": list("aabcdefgg"),
            "dataset": ["RuASD"] * 4 + ["ArAD"] * 5,
            "label": [
                "real",
                "real",
                "fake",
                "real",
                "real",
                "fake",
                "real",
                "fake",
                "fake",
            ],
            "split": ["train"] * 3
            + ["validation"]
            + ["train", "train", "test", "train", "train"],
            "audio_path": list("123456789"),
            "duration_sec": 2,
            "valid_duration_sec": 1,
            "subset": "s",
            "attack_type": "a",
            "segment_id": range(9),
        }
    )
    hashes = {x: x for x in d.audio_path}
    hashes["8"] = "7"
    clean, bad = cd.isolate(d, hashes)
    assert bad.sample_id.tolist() == ["g", "g"]
    assert clean.sampling_weight.tolist() == [0.125, 0.125, 0.25, 0, 0.25, 0.25, 0]
    out = cd.export(clean, bad, tmp_path, 42, "abc")
    assert set(pd.read_csv(out / "train.csv.gz").sample_id) == set("abde")
    for name, h in json.loads((out / "complete.json").read_text())["sha256"].items():
        assert cd.digest(out / name) == h
    d.loc[1, "split"] = "test"
    with pytest.raises(ValueError):
        cd.isolate(d, hashes)


def test_resume(tmp_path, monkeypatch):
    sf.write(tmp_path / "x.flac", np.ones(128000) * 0.25, 32000)
    rows = pd.DataFrame({"audio_path": ["x.flac"], "valid_duration_sec": [1.0]})

    def audit():
        return cd.audit_flac(rows, tmp_path, tmp_path / "audit")

    x, mask = cd.flac_window(tmp_path / "x.flac", 1)
    assert mask.sum() == 16000 and not x[16000:].any()
    expected = audit()
    next((tmp_path / "audit").glob("*.json")).write_text("{")
    assert audit() == expected
    monkeypatch.setattr(cd, "flac_window", lambda *_: pytest.fail("повторное чтение"))
    assert audit() == expected


def test_parquet(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    import pyarrow as pa

    folder = tmp_path / "data"
    folder.mkdir()
    f = io.BytesIO()
    sf.write(f, np.zeros(1600), 16000, format="WAV")
    pq.write_table(
        pa.Table.from_pylist([{"audio": {"bytes": f.getvalue()}, "label": 0}]),
        folder / "train-0.parquet",
    )
    rows = cd.ar.scan_arad(tmp_path, {"revision": cd.REV})
    rows["original_split"] = rows.split
    rows["dataset"] = "ArAD"
    assert cd.audit_arad(rows, tmp_path)[rows.audio_path[0]] == cd.pcm_hash(
        cd.load_window(rows.iloc[0], tmp_path, tmp_path)
    )
    rows["raw_label"] = 1
    with pytest.raises(ValueError):
        cd.audit_arad(rows, tmp_path)


def test_cpu_notebook():
    path = (
        Path(__file__).resolve().parents[1]
        / "audio_deepfake_detector/notebooks/24_prepare_combined_dataset.ipynb"
    )
    cells = [
        "".join(c["source"])
        for c in json.loads(path.read_text())["cells"]
        if c["cell_type"] == "code"
    ]
    assert len(cells) == 5
    for cell in cells:
        compile(cell, str(path), "exec")
        assert not any(
            x in cell for x in ("train_cnn", "ipywidgets", "torch.cuda", "mlaad")
        )
