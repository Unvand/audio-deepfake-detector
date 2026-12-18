import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from audio_deepfake_detector.src import combined_xlsr as c


def test_pool():
    x = torch.tensor(
        [[[1.0, 2.0], [3.0, 6.0], [999.0, 999.0]], [[2.0, 1.0], [0.0, 0.0], [0.0, 0.0]]]
    )
    mask = torch.tensor([[True, True, False], [True, False, False]])
    torch.testing.assert_close(
        c.pool(x, mask), torch.tensor([[2.0, 4.0, 1.0, 2.0], [2.0, 1.0, 0.0, 0.0]])
    )
    with pytest.raises(ValueError):
        c.pool(x, ~torch.ones_like(mask))


def fixture():
    return pd.DataFrame(
        [
            {
                "split": split,
                "dataset": name,
                "label_id": y,
                "sample_id": f"{split}{name}{y}",
                "sampling_weight": 0.25,
                "segment_id": str(i) + split + name + str(y),
                "pilot": True,
            }
            for split in ["train", "validation"]
            for name in ["RuASD", "ArAD"]
            for y in [0, 1]
            for i in range(2)
        ]
    )


def test_metrics():
    d = fixture().iloc[8:]
    r = c.metrics(d, np.array([0.1, 0.6, 0.7, 0.8, 0.1, 0.2, 0.1, 0.2]))
    assert r["files"]["all"]["confusion"] == [[2, 0], [1, 1]]
    assert r["criterion"] == 0.5 and r["segments"]["all"]["fpr"] == 0.25


@pytest.mark.parametrize("mode", list("ABC"))
def test_resume(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(c, "WORK", tmp_path / "work")
    d = fixture()
    x = torch.randn(len(d), 2048)

    def run(n, **kw):
        return c.fit(d, x, tmp_path, mode, "cpu", epochs=n, **kw)

    first = run(1)
    second = run(2)
    assert second[:1] == first and len(second) == 2
    assert second == c.fit(d, x, tmp_path / "control", mode, "cpu", epochs=2)
    with pytest.raises(ValueError):
        run(3, seed=99)
    path = tmp_path / mode / "epoch_002.pth"
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA"):
        run(3)


def test_no_download_for_cached_data(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "WORK", tmp_path / "work")
    d = fixture()
    spec = {**c.PROTOCOL, "batch": 4}
    root = tmp_path / "training_combined_v1" / "features" / c.key(spec)
    for _, r in d.groupby(["pilot", "dataset", "split"]):
        ids = r.segment_id.tolist()
        target = root / (c.key([spec, ids]) + ".pt")
        digest = c.save_tensor(
            target, {"x": torch.ones(len(r), 2048), "ids": ids, "spec": spec}
        )
        c.write_json(target.with_suffix(".json"), {"sha256": digest})
    monkeypatch.setattr(
        c, "restore", lambda *_: pytest.fail("Повторный доступ к аудио")
    )
    assert c.features(tmp_path, d, 4, "cpu").eq(1).all()


def test_notebook():
    nb = json.loads(
        (
            Path(c.__file__).parents[1] / "notebooks/25_combined_xlsr_training.ipynb"
        ).read_text()
    )
    cells = ["".join(x["source"]) for x in nb["cells"] if x["cell_type"] == "code"]
    for x in cells:
        compile(x, "25", "exec")
    assert len(cells) == 5 and "PILOT = True" in cells[1]
    assert "RUN_TRAINING = False\nif RUN_TRAINING:" in cells[3]


def test_real_mask_boundary(monkeypatch):
    rows = pd.DataFrame({"samples": [400, 720]})

    def wave(row, data):
        return np.zeros(64000, np.float32)

    monkeypatch.setattr(c, "waveform", wave)

    class Encoder:
        def __call__(self, x, attention_mask):
            assert attention_mask.sum(1).tolist() == [400, 720]
            from types import SimpleNamespace

            return SimpleNamespace(
                last_hidden_state=torch.tensor([[[1.0], [99.0]], [[2.0], [6.0]]])
            )

        def _get_feat_extract_output_lengths(self, n):
            return (n - 400) // 320 + 1

    result = c.encode(Encoder(), rows, {}, 2, "cpu")
    torch.testing.assert_close(result, torch.tensor([[1.0, 0.0], [4.0, 2.0]]))


def test_manifest_isolation(monkeypatch, tmp_path):
    d = fixture().assign(sample_rate=16000, valid_duration_sec=1.0)
    d.loc[d.dataset == "RuASD", "sample_rate"] = 32000
    d["pcm_sha256"] = d.segment_id
    d["label"] = d.label_id.map({0: "real", 1: "fake"})
    d.loc[0, "valid_duration_sec"] = 399 / 16000
    d.loc[1, "valid_duration_sec"] = 400 / 16000
    hashes = {}
    for split, group in d.groupby("split"):
        path = tmp_path / f"{split}.csv.gz"
        group.to_csv(path, index=False)
        hashes[path.name] = c.file_sha256(path)
    path = tmp_path / "complete.json"
    path.write_text(json.dumps({"sha256": hashes}))
    monkeypatch.setattr(c, "COMPLETE", c.file_sha256(path))
    result, short = c.manifests(tmp_path, False)
    assert len(short) == 1 and result.samples.min() == 400
    (tmp_path / "train.csv.gz").write_bytes(b"bad")
    with pytest.raises(ValueError):
        c.manifests(tmp_path, False)
