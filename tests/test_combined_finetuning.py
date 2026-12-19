from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from audio_deepfake_detector.src import combined_finetuning as f

CPU = torch.device("cpu")
CFG = f.Config(epochs=2, workers=0, batch=2, accumulation=2, save_steps=1)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_extractor = nn.Linear(1, 8)
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList([nn.Linear(8, 8) for _ in range(6)])

    def _get_feat_extract_output_lengths(self, n):
        return (n - 400) // 320 + 1

    def forward(self, x, attention_mask):
        assert not self.training
        h = self.feature_extractor(
            (x * attention_mask).unfold(1, 400, 320).mean(-1, keepdim=True)
        )
        for layer in self.encoder.layers:
            h = h + layer(h).tanh()
        return SimpleNamespace(last_hidden_state=h)


def tiny(cfg=CFG):
    torch.manual_seed(42)
    return f.Detector(
        Tiny(),
        nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Dropout(0.2), nn.Linear(16, 1)),
        cfg,
    )


@pytest.mark.parametrize("n", [0, 2, 4, 6])
def test_layers(n):
    model = tiny(replace(CFG, layers=n))
    assert [
        next(layer.parameters()).requires_grad for layer in model.encoder.encoder.layers
    ] == [False] * (6 - n) + [True] * n
    assert not next(model.encoder.feature_extractor.parameters()).requires_grad
    batch = (torch.randn(2, 960), torch.tensor([400, 720]), torch.tensor([0.0, 1.0]))
    assert f.smoke(model, batch, CPU) > 0
    assert f.counts(model).set_index("layers").loc[n, "trainable"] == sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )


def test_aug():
    x = np.sin(np.arange(64000) / 5).astype("float32")
    x[2000:4000] = 0
    opt = replace(CFG, noise=1, gain=1, codec=1, resample=1, pauses=1)
    a = f.augment(x, opt, np.random.default_rng(5))
    assert len(a) == 63680 and np.isfinite(a).all()
    np.testing.assert_array_equal(a, f.augment(x, opt, np.random.default_rng(5)))
    np.testing.assert_array_equal(x, f.augment(x, CFG, np.random.default_rng(1)))


def test_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(f.c, "WORK", tmp_path / "local")
    d = pd.DataFrame(
        [
            {
                "dataset": name,
                "split": split,
                "label_id": y,
                "sample_id": f"{split}{name}{y}{i}",
                "segment_id": f"{split}{name}{y}{i}",
                "samples": 400 + 320 * i,
                "sampling_weight": 0.125,
            }
            for split in ("train", "validation")
            for name in ("ArAD", "RuASD")
            for y in range(2)
            for i in range(2)
        ]
    )
    monkeypatch.setattr(
        f.c,
        "waveform",
        lambda r, data: np.pad(
            np.random.default_rng(r.label_id).normal(size=r.samples).astype("float32"),
            (0, 960 - r.samples),
        ),
    )
    root = tmp_path / "runs"
    full = tiny()
    f.run(full, d, {}, CFG, tmp_path / "control", "test", CPU)
    fn = f.publish

    def interrupt(*args):
        fn(*args)
        raise InterruptedError()

    monkeypatch.setattr(f, "publish", interrupt)
    with pytest.raises(InterruptedError):
        f.run(tiny(), d, {}, CFG, root, "test", CPU)
    monkeypatch.setattr(f, "publish", fn)
    restored = tiny()
    hist = f.run(restored, d, {}, CFG, root, "test", CPU)
    assert len(hist) == 2
    for a, b in zip(full.parameters(), restored.parameters(), strict=True):
        assert torch.equal(a, b)
    state = f.read(root, "best")
    assert not any("feature_extractor" in k for k in state["weights"])
    monkeypatch.setattr(f, "initialize", lambda base, cfg: tiny(cfg))
    loaded = f.best_model(None, root)
    assert all(
        torch.equal(loaded.state_dict()[k], v) for k, v in state["weights"].items()
    )
    with pytest.raises(ValueError):
        f.run(tiny(), d, {}, replace(CFG, seed=3), root, "test", CPU)
    (root / "best.pth").write_bytes(b"bad")
    with pytest.raises(ValueError):
        f.read(root, "best")


def test_notebook_and_no_closed_split():
    import json
    from pathlib import Path

    path = next((Path(f.__file__).parents[1] / "notebooks").glob("27_*"))
    cells = [
        "".join(c["source"])
        for c in json.loads(path.read_text())["cells"]
        if c["cell_type"] == "code"
    ]
    assert len(cells) == 5
    for code in cells:
        compile(code, "27", "exec")
    assert "PILOT = True" in cells[1] and "UNFREEZE_LAST = 2" in cells[1]
    assert cells[3].startswith("RUN_TRAINING = False")
    assert "ft.c.features(" not in "".join(cells)
    with pytest.raises(ValueError):
        f.Audio(pd.DataFrame({"split": ["test"]}), {}, CFG)


def test_pool_matches_frozen():
    model = tiny().eval()
    x = torch.randn(2, 960)
    n = torch.tensor([400, 720])
    mask = torch.arange(960)[None, :] < n[:, None]
    h = model.encoder(x, mask.long()).last_hidden_state
    expected = model.head(f.c.pool(h, torch.tensor([[True, False], [True, True]])))
    torch.testing.assert_close(model(x, n), expected.flatten())


def test_frozen_per_corpus_control():
    baseline = {
        "criterion": 0.9661848692935812,
        "files": {
            "RuASD": {"confusion": [[928, 44], [30, 1151]]},
            "ArAD": {"confusion": [[345, 63], [133, 2588]]},
        },
    }
    f.verify_frozen(baseline)
    baseline["files"]["RuASD"]["confusion"][0] = [929, 43]
    with pytest.raises(ValueError, match="Исходная C"):
        f.verify_frozen(baseline)
