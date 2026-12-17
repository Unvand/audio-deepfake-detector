import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from audio_deepfake_detector.src import mlaad_silence_duration_analysis as m


def test_edges():
    x = np.r_[
        np.zeros(8000), np.ones(8000), np.zeros(16000), np.ones(8000), np.zeros(8000)
    ]
    a, b = m.activity(x)
    assert 6000 < a < 6500 and 41500 < b < 42000
    assert not x[a:b][16000:20000].any()
    assert m.activity(np.zeros(48000)) is None


def test_valid_prefix():
    x = np.ones(32000, dtype=np.float32)
    for mode, ms, y in m.variants(x, 42):
        v, mask = m.windows(y)[0]
        assert len(v) == len(mask) == 64000 and mask.sum() == 32000 + ms * 16
        np.testing.assert_array_equal(v[:32000], x)
        if mode == "B":
            assert not v[32000:].any()
    assert m.windows(np.ones(64200))[-1][1].sum() == 200
    for n, k in [(32000, 99), (64000, 199)]:
        assert m.hidden_length(n, [10, 3, 3, 3, 3, 2, 2], [5, 2, 2, 2, 2, 2, 2]) == k


def test_cache(tmp_path):
    f = pd.DataFrame(
        {
            "file_id": range(33),
            "sha256": list(map(str, range(33))),
            "audio_path": range(33),
            "true_label": 0,
            "pair_id": 0,
            "fake_score": 0.1,
        }
    )

    def fail(i):
        if i == 32:
            raise InterruptedError()
        return {"i": i}

    with pytest.raises(InterruptedError):
        m.prev.cached(f, tmp_path, fail)
    calls = []
    m.prev.cached(f, tmp_path, lambda i: calls.append(i) or {"i": i})
    assert calls == [32]


def test_guard(tmp_path):
    with pytest.raises(ValueError):
        m.baseline(pd.DataFrame({"fake_score": [0.5], "repeat": [0.499999]}), tmp_path)


def test_notebook():
    nb = json.loads(
        next(Path("audio_deepfake_detector/notebooks").glob("22_*.ipynb")).read_text()
    )
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code) == 9
    for cell in code:
        compile(cell, "22", "exec")
    env = {}
    for node in ast.parse(code[1]).body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            env[node.targets[0].id] = node.value.value
    assert env["PAIR_LIMIT"] == 10 and env["SEED"] == 42


def test_pipeline(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    from audio_deepfake_detector.src import arad_external as a

    torch.set_num_threads(1)
    torch.manual_seed(42)
    cfg = hf.Wav2Vec2Config(
        hidden_size=8,
        num_attention_heads=2,
        num_hidden_layers=1,
        intermediate_size=16,
        conv_dim=(4,) * 7,
        feat_extract_norm="layer",
        num_conv_pos_embedding_groups=2,
    )
    model = a.Detector(hf.Wav2Vec2Model(cfg), 8, a.XLSRConfig()).eval()
    model.requires_grad_(False)
    model.encoder_sha256 = a.arad.encoder_digest(model.encoder)
    ck = tmp_path / "best_model.pth"
    ck.write_bytes(b"test")
    monkeypatch.setattr(m.r, "BEST_SHA", m.r.sha(ck))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "cpu")
    f = []
    for i in range(4):
        path = tmp_path / f"{i}.wav"
        x = np.pad(np.sin(np.arange(64000) * (0.1 + i)) * 0.2, 5000)
        sf.write(path, x, m.SR)
        f.append(
            {
                "file_id": f"f{i}",
                "pair_id": f"p{i // 2}",
                "true_label": i % 2,
                "sha256": m.r.sha(path),
                "audio_path": path,
                "fake_score": m.score(model, m.prev.waveform(path)[2]),
                "n_segments": 2,
                "speaker_id": "s",
                "duration_group": "4–16 с",
                "duration_seconds": len(x) / m.SR,
                "book": "b",
                "silence": 0.1,
            }
        )
    prepared = (
        tmp_path,
        pd.DataFrame(f),
        {"encoder_sha256": model.encoder_sha256, "checkpoint": {}, "preprocessing": {}},
    )
    study = m.Study(
        prepared, None, 42, dict.fromkeys(["check", *m.NAMES], True), "unit"
    )
    study.verify(model)
    for mode in m.NAMES:
        study.experiment(mode)
    study.finish()
    audit = m.r.read(study.out / "masking_audit.json")
    assert (
        audit["padding"]["4"]["valid_frames"] == 99
        and audit["tail_200"]["valid_frames"] == 1
    )
    data = pd.read_csv(study.out / "file_predictions.csv")
    assert data.groupby("mode").size().eq(4).all()
    assert data.query("mode=='D1'").delta.eq(0).all()
    assert (
        data.query("mode=='C2'").after.tolist()
        == data.query("mode=='D0'").after.tolist()
    )
    with pytest.raises(ValueError):
        m.compare(data.iloc[5:])
    assert ck.read_bytes() == b"test"


def test_exclusion_and_selection(tmp_path):
    paths = []
    for i in range(6):
        x = (
            np.zeros(80000)
            if i == 0
            else np.ones([0, 80000, 48000, 80000, 80000, 80000][i]) * 0.3
        )
        path = tmp_path / f"{i}.wav"
        sf.write(path, x, 16000)
        paths.append(path)
    f = pd.DataFrame(
        {
            "file_id": range(6),
            "true_label": [0, 1] * 3,
            "pair_id": [0, 0, 1, 1, 2, 2],
            "audio_path": paths,
            "sha256": [m.r.sha(x) for x in paths],
            "speaker_id": ["s", "s", "t", "t", "s", "s"],
            "duration_group": "4–16 с",
            "fake_score": 0.2,
            "n_segments": 2,
        }
    )
    assert (
        m.select(f, 2, 42).file_id.tolist()
        == m.select(f.assign(fake_score=0.8), 2, 42).file_id.tolist()
    )
    out = tmp_path / "report"
    out.mkdir()
    selected = m.plan(f, out, set("ABCD"))
    assert selected.A.tolist() == [False, False, True, True, True, True]
    assert selected.C.tolist() == [False] * 4 + [True] * 2
    assert selected.B.equals(selected.D)
    assert len(pd.read_csv(out / "excluded_files.csv")) == 10


def test_pair_metrics():
    d = pd.DataFrame(
        {
            "mode": "A1",
            "file_id": ["a", "b"],
            "true_label": [0, 1],
            "pair_id": "p",
            "before": [0.6, 0.4],
            "after": [0.4, 0.7],
            "book": "b",
            "speaker_id": "s",
            "duration_group": "short",
        }
    )
    stats, pairs, _ = m.compare(d)
    assert stats.loc["A1", "corrected"] == 2 and stats.loc["A1", "base_ranking"] == 0
    assert pairs.delta_score.iloc[0] == pytest.approx(0.3)
