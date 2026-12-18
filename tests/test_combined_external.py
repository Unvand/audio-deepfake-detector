import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from audio_deepfake_detector.src import combined_external as c


def rows():
    return pd.DataFrame(
        {
            "file_id": list("abcd"),
            "sha256": list("wxyz"),
            "true_label": [0, 1, 0, 1],
            "pair_id": [1, 1, 2, 2],
            "fake_score": [0.5, 0.6, 0.1, 0.1],
        }
    )


def test_pairing():
    d = rows()
    m = c.measure(d)
    assert (m["fp"], m["fn"], m["ties"], m["pair_rank"]) == (1, 1, 1, 0.5)
    np.testing.assert_equal(
        c.align(d, d.iloc[::-1], "fake_score"), d.fake_score.to_numpy()
    )
    with pytest.raises(ValueError):
        c.align(d, d.assign(true_label=1), "fake_score")
    with pytest.raises(ValueError):
        c.measure(d.iloc[:-1])


def test_mask():
    class Encoder(torch.nn.Module):
        def forward(self, x, attention_mask):
            assert attention_mask.sum(1).tolist() == [64000, 400]
            return SimpleNamespace(
                last_hidden_state=torch.tensor([[[1.0], [3.0]], [[1.0], [100.0]]])
            )

        def _get_feat_extract_output_lengths(self, n):
            return torch.tensor([2, 1])

    net = torch.nn.Linear(2, 1, bias=False).eval()
    net.weight.data.fill_(1)
    model = (Encoder().eval(), net)
    out = c.predict(np.ones(64400, np.float32), model, "Baseline")
    np.testing.assert_allclose(
        out["scores"], torch.tensor([3.0, 1.0]).sigmoid().numpy()
    )
    assert out["skipped"] == 0
    with pytest.raises(ValueError):
        c.predict(np.ones(399), model, "Baseline")
    with pytest.raises(ValueError):
        c.predict(np.zeros(8000), model, "A1")


def test_short_tail():
    class Fake(torch.nn.Module):
        def forward(self, x, attention_mask):
            assert x.shape[1] == 64000 and attention_mask.sum(1).min() >= 400
            return SimpleNamespace(last_hidden_state=torch.ones((len(x), 1, 1)))

        def _get_feat_extract_output_lengths(self, n):
            return torch.ones_like(n)

    model = (Fake().eval(), torch.nn.Linear(2, 1).eval())
    x = np.ones(64100, np.float32)
    assert c.predict(x, model, "Baseline", 1)["skipped"] == 1
    assert c.predict(np.pad(x, (8000, 8000)), model, "A1")["left"] > 0


def test_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(c.train, "WORK", tmp_path / "local")
    root = tmp_path / "results"
    d = rows()
    data = [
        {"file_id": k, "scores": [0.4], "left": 0, "right": 64000, "skipped": 0}
        for k in d.file_id
    ]
    monkeypatch.setattr(c, "chunk", lambda *_: data)
    assert c.progress(d, None, "Baseline", root) == data
    monkeypatch.setattr(c, "chunk", lambda *_: pytest.fail("повтор"))
    assert c.progress(d, None, "Baseline", root) == data
    with pytest.raises(ValueError):
        c.progress(d.iloc[::-1], None, "Baseline", root)
    t = c.report(d, {"old": d.fake_score}, {"Baseline": data}, root)
    assert (
        len(t) == 2
        and (root / "scores.png").exists()
        and (root / "confusion.png").exists()
    )
    with pytest.raises(ValueError):
        c.evaluate(root, None, "abc", "test")


def test_checkpoint_guard(tmp_path):
    (tmp_path / "history.json").write_text("[]")
    with pytest.raises(ValueError):
        c.checkpoint(tmp_path)


def test_off():
    path = next((Path(c.__file__).parents[1] / "notebooks").glob("26_*"))
    cells = [
        "".join(x["source"])
        for x in json.loads(path.read_text())["cells"]
        if x["cell_type"] == "code"
    ]
    for cell in cells:
        compile(cell, "nb26", "exec")
    assert len(cells) == 4
    for cell, name in zip(cells[2:], ["PRIVATE", "MLAAD"], strict=True):
        assert cell.startswith(f"RUN_{name} = False\nif RUN_{name}:")
