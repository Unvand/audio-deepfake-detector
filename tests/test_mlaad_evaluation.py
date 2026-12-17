import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from audio_deepfake_detector.src import mlaad_evaluation as e


def test_resume(tmp_path):
    rows = pd.DataFrame(dict(file_id=["a", "b"], sha256=["1", "2"], true_label=[0, 1]))
    calls = []

    def predict(batch):
        x = batch.iloc[0]
        calls.append(x.file_id)
        if len(calls) == 2:
            raise InterruptedError()
        return batch.assign(n_segments=1), batch.assign(segment_index=0)

    cfg = {"git_commit": "one"}
    with pytest.raises(InterruptedError):
        e.resume(rows, cfg, tmp_path, predict)
    f, s = e.resume(rows, cfg, tmp_path, predict)
    assert calls == ["a", "b", "b"] and len(f) == len(s) == 2
    e.resume(rows, {"git_commit": "two"}, tmp_path, predict)
    assert calls[-2:] == ["a", "b"]
    file = tmp_path / "progress" / cfg["experiment_id"] / "a.json"
    file.write_text(file.read_text().replace('"n_segments": 1', '"n_segments": 2'))
    with pytest.raises(ValueError):
        e.resume(rows, cfg, tmp_path, predict)


def test_restore(tmp_path, monkeypatch):
    root = tmp_path / "external_test_v2"
    folder = tmp_path / "external_datasets/mlaad_ru_rvc" / e.AUDIT
    ready = folder / e.READY
    ready.mkdir(parents=True)
    real = "ru_RU/by_book/male/r/b/wavs/a.wav"
    fake = "fake/ru/RVC/a.wav"
    pair = e.m.digest(real.encode())[:20]
    plan = pd.DataFrame([dict(real=real, fake=fake, bytes=44144)])
    plan.to_csv(folder / "plan.csv", index=False)
    exclusions = [dict(fake=str(i), real=str(i), reason="RuASD") for i in range(79)]
    pd.concat([plan.assign(reason=""), pd.DataFrame(exclusions)]).to_csv(
        folder / "overlap_report.csv", index=False
    )
    e.m.dump(
        folder / "metadata_audit.json", dict(repo=e.m.REPO, revision=e.m.REV, errors=[])
    )
    e.m.dump(folder / "selection_rules.json", e.m.RULES)
    monkeypatch.setattr(e, "PINS", {p: e.r.sha(folder / p) for p in e.PINS})
    monkeypatch.setattr(e, "PAIRS", 1)
    rows = []
    for label, rate in [("REAL", 16000), ("FAKE", 22050)]:
        fid = label + "_" + pair
        path = root / "audio" / label / (fid + ".wav")
        path.parent.mkdir(parents=True)
        sf.write(path, np.sin(np.arange(rate) * 0.1), rate)
        rows.append(
            dict(
                file_id=fid,
                pair_id=pair,
                label=label,
                relative_path=str(path.relative_to(root)),
                attack_type="RVC" if label == "FAKE" else "",
                **e.m.quality(path),
            )
        )
    files = pd.DataFrame(rows)
    source = ready / "selected_manifest.csv"
    files.to_csv(source, index=False)
    monkeypatch.setattr(e, "MANIFEST", e.r.sha(source))
    summary = dict(audit=e.AUDIT, status=[], errors=[], manifest_sha256=e.MANIFEST)
    e.m.dump(ready / "dataset_summary.json", summary)
    with pytest.raises(ValueError):
        e.verified_plan(tmp_path)
    summary["status"] = ["DATASET_READY"]
    e.m.dump(ready / "dataset_summary.json", summary)
    old = pd.DataFrame({"sha256": []})
    (root / "manifest.csv").write_bytes(source.read_bytes())
    assert len(e.restore(tmp_path, root, old, None)) == 2
    path = root / rows[1]["relative_path"]
    payload = path.read_bytes()
    path.write_bytes(b"broken")
    with pytest.raises(ValueError):
        e.restore(tmp_path, root, old, None, False)
    import io

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(hf_hub_url=lambda *a, **kw: "fake"),
    )
    monkeypatch.setattr(e.m, "space", lambda *a: 10**10)

    class Reply:
        raw = io.BytesIO(payload)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def raise_for_status(self):
            pass

    monkeypatch.setattr(
        e.m.requests, "head", lambda *a, **k: pytest.fail("REAL повторно")
    )
    monkeypatch.setattr(e.m.requests, "get", lambda *a, **k: Reply())
    assert (
        len(e.restore(tmp_path, root, old, "fixture")) == 2
        and path.read_bytes() == payload
    )
    with pytest.raises(ValueError):
        e.check_pairs(
            plan,
            pd.read_csv(folder / "overlap_report.csv", keep_default_na=False),
            files.assign(file_id="bad"),
        )
    with pytest.raises(ValueError):
        e.check_pairs(
            plan.assign(fake="1"),
            pd.read_csv(folder / "overlap_report.csv", keep_default_na=False),
            files,
        )
    with pytest.raises(ValueError):
        e.check_pairs(
            plan,
            pd.read_csv(folder / "overlap_report.csv", keep_default_na=False),
            files.iloc[:1],
        )
    source.write_bytes(b"broken")
    with pytest.raises(ValueError):
        e.verified_plan(tmp_path)


def test_evaluation_wiring(tmp_path, monkeypatch):
    """Двойник энкодера проверяет порядок загрузки и повторное чтение без GPU."""
    import audio_deepfake_detector.src as package

    run = tmp_path / "training_arad_xlsr_v1/runs/xlsr_arad_frozen_v1"
    run.mkdir(parents=True)
    root = tmp_path / "data"
    root.mkdir()
    (root / "manifest.csv").write_text("fixture")
    reference = pd.DataFrame(
        dict(
            reader=["r", "r"],
            pair_id=["one", "one"],
            file_id=["REAL_one", "FAKE_one"],
            book=["book", "book"],
            source_dataset=["M-AILABS", "MLAAD"],
            attack_type=["", "RVC"],
        )
    )
    rows = pd.DataFrame(
        dict(
            audio_path=["x", "y"],
            source_file_id=["x", "y"],
            sha256=["a", "b"],
            true_label=[0, 1],
            true_class=["REAL", "FAKE"],
            sample_rate=[16000, 22050],
            duration_seconds=[1, 1],
        )
    )
    monkeypatch.setattr(e, "verified_plan", lambda base: (None, None, reference))
    monkeypatch.setattr(e, "validate_local", lambda *args: rows.copy())
    calls = []

    def checkpoint(folder):
        assert folder == run
        calls.append("check")
        return {
            "identity": dict(model_revision="rev", encoder_sha256="enc")
        }, SimpleNamespace(model_id="test")

    def predict(frame, model, cfg, device):
        assert not model.training
        calls.append("predict")
        f = frame[
            ["file_id", "speaker_id", "true_label", "true_class", "sha256"]
        ].copy()
        f["fake_score"] = f.true_label * 0.6 + 0.2
        f["n_segments"] = 1
        return f, f.assign(segment_index=0)

    fake = SimpleNamespace(
        checkpoint=checkpoint,
        restore=lambda *args: SimpleNamespace(training=False, encoder_sha256="enc"),
        BEST={"epoch": 13, "sha256": e.r.BEST_SHA},
        AUDIO={},
        RUN=run.name,
        arad=SimpleNamespace(MODEL_REV="rev", encoder_digest=lambda encoder: "enc"),
        external=SimpleNamespace(
            evaluate_files=predict, sha256_file=lambda path: e.r.BEST_SHA
        ),
    )
    fake.restore = lambda *args: SimpleNamespace(
        training=False, encoder_sha256="enc", encoder="fixture"
    )
    monkeypatch.setattr(package, "arad_external", fake, raising=False)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False), device=lambda x: SimpleNamespace(type=x)
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            Wav2Vec2Model=SimpleNamespace(from_pretrained=lambda *a, **k: "fixture")
        ),
    )
    monkeypatch.setattr(e.r, "version", lambda k: "fixture")
    monkeypatch.setattr(e.r, "intervals", lambda f: {})
    old = rows.assign(fake_score=[0.4, 0.6])
    for _ in range(2):
        out = e.r.evaluate_new(
            root, run, old, tmp_path / "output", "commit", mlaad=True
        )
        assert len(e.r.load_result(out)[0]) == 2
        assert (out / "book_metrics.csv").exists()
    assert calls == ["check", "predict", "predict", "check"]
