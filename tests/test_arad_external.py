"""Оценка №18 без сети, реальных голосов и обучения."""
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch

from audio_deepfake_detector.src import arad_external as a


class Encoder(torch.nn.Module):
    config = SimpleNamespace(hidden_size=1)

    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.ones(1))

    def forward(self, x, attention_mask):
        assert not self.training and not torch.is_grad_enabled()
        self.lengths = attention_mask.sum(1).tolist()
        return SimpleNamespace(last_hidden_state=x[:, ::400, None] * self.scale)

    def _get_feat_extract_output_lengths(self, n):
        return n // 400


def write(path, obj):
    path.write_text(json.dumps(obj))


@pytest.fixture
def setup(tmp_path, monkeypatch):
    cfg = a.XLSRConfig()
    encoder = Encoder()
    identity = dict(model_revision=a.arad.MODEL_REV, encoder_sha256=a.arad.encoder_digest(encoder))
    head = {"1.weight": torch.ones(1, 1), "1.bias": torch.zeros(1)}
    path = tmp_path / "best_model.pth"
    torch.save(dict(epoch=13, best_epoch=13, best_f1=.75, head=head,
                    identity=identity, config=asdict(cfg)), path)
    receipt = dict(epoch=13, bytes=path.stat().st_size, sha256=a.external.sha256_file(path))
    monkeypatch.setattr(a, "BEST", receipt)
    write(tmp_path / "checkpoint_metadata.json", {"best_model": receipt})
    write(tmp_path / "training_config.json", asdict(cfg))
    write(tmp_path / "manifest_identity.json", identity)
    write(tmp_path / "training_history.json", [{"epoch": 13, "f1": .75}, {"epoch": 15, "f1": .65}])
    return encoder


def test_checkpoint(tmp_path, setup):
    state, cfg = a.checkpoint(tmp_path)
    model = a.restore(setup, state, cfg, "cpu")
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    setup.scale.zero_()
    with pytest.raises(ValueError, match="энкодера"):
        a.restore(setup, state, cfg, "cpu")
    path = tmp_path / "best_model.pth"
    path.write_bytes(bytes(path.stat().st_size))
    with pytest.raises(ValueError, match="SHA-256"):
        a.checkpoint(tmp_path)
    path.rename(tmp_path / "last_checkpoint.pth")
    with pytest.raises(FileNotFoundError):
        a.checkpoint(tmp_path)


def test_diagnostic(tmp_path, setup, monkeypatch):
    torch.set_num_threads(1)
    state, cfg = a.checkpoint(tmp_path)
    model = a.restore(setup, state, cfg, "cpu")
    root = tmp_path / "external_test_v1"
    for i in range(4):
        for label, sign in [("REAL", -1), ("FAKE", 1)]:
            path = root / "input" / label / f"private{i}" / "audio.wav"
            path.parent.mkdir(parents=True)
            wave = np.full((80 if i == 0 else 36000, 2), sign * (i + 1) / 10)
            wave[32000:] *= -1
            sf.write(path, wave, 8000)
    with pytest.raises(ValueError, match="SHA"):
        a.scan(root)
    raw, _ = a.external.scan_external_files(root)
    monkeypatch.setattr(a, "INPUT_ID", a.input_id(a.external.anonymize_files(raw)))
    rows = a.scan(root)
    parts = a.external.audio_segments(path, cfg)
    assert [(len(x), mask.sum()) for x, mask in parts] == [(64000, 64000), (64000, 8000)]
    a.external.infer_file(model, path, cfg, "cpu")
    assert setup.lengths == [64000, 8000]
    a.external.infer_file(model, path.parents[1] / "private0/audio.wav", cfg, "cpu")
    assert setup.lengths == [400]
    for name, (folder, digest) in a.PREVIOUS.items():
        cnn = name == "CNN RuASD"
        parent = root / "results" if cnn else tmp_path / "training_xlsr_v1/evaluations/xlsr_baseline_v1/external_rvc"
        target = parent / folder
        target.mkdir(parents=True)
        write(target / "evaluation_config.json", dict(
            checkpoint_sha256=digest, threshold=.5, preprocessing=a.AUDIO,
            aggregation="mean sigmoid FAKE-score per source_file_id" if cnn else "mean segment sigmoid score per file",
            input_sha256=dict(zip(rows.relative_path, rows.sha256))))
        old_csv = target / "file_predictions.csv"
        table = rows.assign(fake_score=rows.true_label, predicted_label=rows.true_label)
        table.to_csv(old_csv, index=False)
    old = a.previous(tmp_path, root, rows)
    assert all(m["tp"] == m["tn"] == 4 for m in old.values())
    table.loc[0, "sha256"] = "changed"
    table.to_csv(old_csv, index=False)
    with pytest.raises(ValueError, match="прогнозы"):
        a.previous(tmp_path, root, rows)
    monkeypatch.setattr(a, "version", lambda name: "fixture")
    out = a.evaluate(tmp_path, rows, old, model, torch.device("cpu"), "test")
    files = pd.read_csv(out / "file_predictions.csv").set_index("file_id")
    segments = pd.read_csv(out / "segment_predictions.csv")
    assert len(files) == 8 and len(segments) == 14
    np.testing.assert_allclose(files.fake_score.sort_index(), segments.groupby("file_id").fake_score.mean())
    metrics = a.read_json(out / "metrics.json")
    for level, n in [("file", 8), ("segment", 14)]:
        m = metrics[level]
        assert m["accuracy"] == (m["tn"] + m["tp"]) / n
        assert m["f1"] == pytest.approx(2*m["tp"] / (2*m["tp"] + m["fp"] + m["fn"]))
        assert 0 <= m["eer"] <= 1 and 0 <= m["roc_auc"] <= 1
    assert len(pd.read_csv(out / "comparison.csv")) == 4
    assert len(list(out.glob("*.png"))) >= 5
    checks = a.read_json(out / "checksums.json")
    assert all(b"private" not in (out / name).read_bytes() for name in checks)
    assert a.evaluate(tmp_path, rows, old, model, torch.device("cpu"), "test") != out
    assert all(a.external.sha256_file(out / key) == val for key, val in checks.items())
    assert a.external.sha256_file(tmp_path / "best_model.pth") == a.BEST["sha256"]


def test_notebook():
    path = Path("audio_deepfake_detector/notebooks/18_arad_xlsr_external_evaluation.ipynb")
    cells = ["".join(c["source"]) for c in a.read_json(path)["cells"] if c["cell_type"] == "code"]
    assert len(cells) == 15
    for code in cells:
        compile(code, str(path), "exec")
        assert not any(word in code for word in ("ipywidgets", "on_click", ".train(", "backward(", "last_checkpoint"))
    assert "/content/drive/MyDrive/VKR_RuASD" in cells[3] and a.RUN in cells[3]
    assert "external_test_v1" in cells[7]
    scope = {}
    exec(cells[9], scope)
    assert not scope["RUN_EXTERNAL_TEST"] and scope["out"] is None


def test_report():
    docx = pytest.importorskip("docx")
    report = docx.Document("docs/VKR_EXPERIMENT_RESULTS.docx")
    text = "\n".join(p.text for p in report.paragraphs)
    assert "Обучение XLS-R на ArAD" in text and a.BEST["sha256"] in text
    assert len(report.tables) >= 8 and len(report.inline_shapes) >= 10
    assert "0,846343" in report.tables[-1].rows[5].cells[1].text


def test_evidence():
    history = pd.read_csv("docs/evidence/arad_training_history.csv")
    assert history.epoch.tolist() == list(range(1, 16))
    assert history.loc[history.f1.idxmax(), "epoch"] == 13
    assert history.loc[history.roc_auc.idxmax(), "epoch"] == 15
    runs = a.read_json(Path("docs/evidence/arad_evaluations.json"))
    for split, n in (("validation", 763), ("test", 3913)):
        assert runs[split]["config"]["checkpoint"] == a.BEST
        m = runs[split]["metrics"]
        assert sum(m[k] for k in ("tn", "fp", "fn", "tp")) == n
        assert m["accuracy"] == pytest.approx((m["tn"] + m["tp"]) / n)
        assert m["f1"] == pytest.approx(2*m["tp"] / (2*m["tp"] + m["fp"] + m["fn"]))


def test_moved_input(tmp_path):
    relocated = tmp_path / "archive/input"
    relocated.mkdir(parents=True)
    assert a.locate(tmp_path, "input") == relocated
    (tmp_path / "second/input").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="input"):
        a.locate(tmp_path, "input")
