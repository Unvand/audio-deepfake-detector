import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from audio_deepfake_detector.src import mlaad_preprocessing_evaluation as v


def test_valid():
    x = np.r_[np.ones(v.W), np.linspace(0.1, 0.3, 237)].astype("float32")
    (a, _), (b, mask) = v.standard_windows(x)
    assert not a.any() and mask.sum() == 237 and not b[237:].any()
    u = x[-237:]
    np.testing.assert_array_equal(b[:237], (u - u.mean()) / np.sqrt(u.var() + 1e-7))


def test_tail(tmp_path):
    d = pd.DataFrame(
        {
            "file_id": ["a", "b"],
            "true_label": [0, 1],
            "original": [[0.4, 0.8], [0.7]],
            "samples": [v.W + 399, 200],
            "fake_score": [0.6, 0.7],
            "n_segments": [2, 1],
        }
    )
    result = v.tails(d, tmp_path)
    assert result["short_windows"] == 2 and result["flips"] == 1


def test_report(tmp_path):
    f = pd.DataFrame(
        {
            "file_id": list("abcd"),
            "pair_id": ["p", "p", "q", "q"],
            "true_label": [0, 1, 0, 1],
            "speaker_id": "s",
            "book": "b",
            "duration_group": "short",
            "n_segments": 1,
            "silence": 0.1,
            "Baseline": [0.7, 0.8, 0.3, 0.4],
            "A1": [0.3, 0.7, 0.7, 0.9],
            "D4": [0.3, 0.4, 0.3, 0.4],
            "A1_D4": [0.4, 0.6, 0.4, 0.6],
        }
    )
    v.report(f, ["Baseline", "A1", "D4", "A1_D4"], tmp_path, "pilot")
    stats = pd.read_csv(tmp_path / "comparison_metrics.csv", index_col=0)
    assert stats.loc["A1", "corrected_fp"] == stats.loc["A1", "new_fp"] == 1
    assert stats.loc["D4", "new_fn"] == 1
    assert stats.loc["A1_D4", "ranking"] == 1
    assert v.curves(f, "A1_D4")[2]["tpr_at_fpr_1"] == 1
    assert {p.stem for p in tmp_path.glob("*.png")} == {
        "metrics",
        "scores_confusion",
        "pairs_duration_errors",
        "curves",
    }


def test_notebook():
    cells = json.loads(
        next(Path("audio_deepfake_detector/notebooks").glob("23_*")).read_text()
    )["cells"]
    code = ["".join(x["source"]) for x in cells if x["cell_type"] == "code"]
    assert len(code) == 8 and "PAIR_LIMIT = 10" in code[1]
    for s in code:
        compile(s, "23", "exec")


def test_reuse(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from audio_deepfake_detector.src import arad_training

    model = torch.nn.Linear(1, 1).requires_grad_(False)
    model.encoder = torch.nn.Linear(1, 1).requires_grad_(False)
    ck = tmp_path / "best_model.pth"
    ck.write_bytes(b"test")
    monkeypatch.setattr(v.r, "BEST_SHA", v.r.sha(ck))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test")
    f = pd.DataFrame(
        {
            "file_id": ["a", "b"],
            "pair_id": "p",
            "true_label": [0, 1],
            "speaker_id": "s",
            "book": "b",
            "duration_group": "short",
            "n_segments": 1,
            "silence": 0.1,
            "samples": 5000,
            "left": [0, 5],
            "right": 5000,
            "sha256": ["1", "2"],
            "audio_path": ["a", "b"],
            "original": [[0.3], [0.8]],
            "fake_score": [0.3, 0.8],
            "a1": [0.3, 0.75],
        }
    )
    cfg = {
        "checkpoint": {},
        "model_revision": "test",
        "encoder_sha256": arad_training.encoder_digest(model.encoder),
        "preprocessing": {},
    }
    calls = []

    def fake(model, z, mode):
        calls.append(mode)
        return [z.fake_score]

    monkeypatch.setattr(v, "predict", fake)
    for i in range(2):
        study = v.Evaluation(
            (tmp_path, f, cfg),
            1,
            42,
            dict.fromkeys(["D4", "A1_D4", "reuse", "trim", "tail", "check"], True),
            "test",
        )
        study.verify(model)
        study.infer("D4")
        study.infer("A1_D4")
        if i:
            study.finish()
    assert calls.count("D4") == 2 and calls.count("A1_D4") == 1 and "A1" not in calls
    assert len(pd.read_csv(study.out / "segment_predictions.csv")) == 6
