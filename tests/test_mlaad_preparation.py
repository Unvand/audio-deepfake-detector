"""Локальные фикстуры без реальных голосов и сетевых запросов."""

import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
import pytest
import numpy as np
import soundfile as sf

from audio_deepfake_detector.src import mlaad_preparation as m

REAL = "ru_RU/by_book/male/reader/book/wavs/book_s001.wav"
FAKE = m.PREFIX + "book_s001.wav"


@pytest.mark.parametrize(
    "enc,sep", [("utf-8-sig", "|"), ("cp1251", ";"), ("utf-16", ",")]
)
def test_csv(enc, sep):
    text = f"path|original_file|language|architecture|transcript\n{FAKE}|{REAL}|ru|RVC|голос"
    f, _, found = m.parse(text.replace("|", sep).encode(enc))
    assert found == sep and f.transcript[0] == "голос"
    assert m.inventory(f, {FAKE}, {}).real[0] == REAL
    assert m.inventory(f, {FAKE}, {"book_s001": "train"}).reason[0] == "RuASD"
    assert m.inventory(f.assign(architecture="TTS"), {FAKE}, {}).reason[0]
    assert m.inventory(f.assign(original_file="book_s001.wav"), {FAKE}, {}).reason[0]
    with pytest.raises(ValueError):
        m.inventory(pd.concat([f, f]), {FAKE}, {})
    with pytest.raises(ValueError):
        m.parse(b"one,two\nx,y")


def packed(key, data, kind=tarfile.REGTYPE):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        info = tarfile.TarInfo(key)
        info.size = len(data)
        info.type = kind
        tar.addfile(info, io.BytesIO(data))
    buf.seek(0)
    return buf


def test_tar_and_retry(monkeypatch):
    for key, kind in [
        ("../escape", tarfile.REGTYPE),
        ("/x", tarfile.REGTYPE),
        (REAL, tarfile.SYMTYPE),
    ]:
        with pytest.raises(ValueError):
            m.unpack(packed(key, b"X", kind), {key}, lambda *a: pytest.fail())
    monkeypatch.setattr(m.time, "sleep", lambda _: None)
    attempts = []

    def fail():
        attempts.append(1)
        raise m.requests.Timeout()

    with pytest.raises(m.requests.Timeout):
        m.retry(fail)
    assert len(attempts) == 3


def wav(freq):
    buf = io.BytesIO()
    sf.write(buf, np.sin(np.arange(16000) * freq), 16000, format="WAV")
    return buf.getvalue()


def test_full_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(
        m.shutil, "disk_usage", lambda path: SimpleNamespace(free=8 * 2**30)
    )
    import sys

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(hf_hub_url=lambda *a, **kw: "fake"),
    )
    local = tmp_path / "local"
    v1 = Path("docs/evidence/rvc18_file_predictions.csv")
    pd.DataFrame(
        [dict(subset="M-AILABS", sample_id="raw_real_M-AILABS_other", split="train")]
    ).to_csv(tmp_path / "ruasd_final_manifest.csv", index=False)
    folder = tmp_path / "audit"
    folder.mkdir()
    (folder / "meta.csv").write_text("fixture")
    plan = pd.DataFrame(
        [
            dict(
                real=REAL.replace("reader", str(i)).replace("001", str(i)),
                reader=str(i),
                book="book",
                fake=FAKE.replace("001", str(i)),
                bytes=len(wav(0.1)),
                reason="",
            )
            for i in [1, 2]
        ]
    )
    plan.to_csv(folder / "plan.csv", index=False)
    plan.to_csv(folder / "overlap_report.csv", index=False)
    assert m.select(plan).equals(m.select(plan))
    m.dump(
        folder / "metadata_audit.json",
        dict(
            errors=[],
            revision=m.REV,
            history=m.history(tmp_path, v1)[2],
            plan_sha256=m.sha(folder / "plan.csv"),
            meta_sha256=m.sha(folder / "meta.csv"),
        ),
    )
    m.dump(folder / "selection_rules.json", m.RULES)

    class Response:
        headers = {"Content-Length": "3867126697"}

        def __init__(self, data):
            self.raw = io.BytesIO(data)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def raise_for_status(self):
            pass

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as archive:
        for i, key in enumerate(plan.real):
            payload = wav(0.1 + i)
            info = tarfile.TarInfo(key)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    monkeypatch.setattr(m.requests, "head", lambda *a, **k: Response(b""))
    counter = iter([0.3, 0.4])
    monkeypatch.setattr(
        m.requests,
        "get",
        lambda url, **k: Response(
            buf.getvalue() if url == m.ARCHIVE else wav(next(counter))
        ),
    )
    out = m.prepare(tmp_path, folder, "", v1, local)
    assert (
        json.loads((out / "dataset_summary.json").read_text())["status"][-1]
        == "DATASET_READY"
    )
    monkeypatch.setattr(
        m.requests, "get", lambda *a, **k: pytest.fail("повторная загрузка")
    )
    out2 = m.prepare(tmp_path, folder, "", v1, local)
    assert out2 != out and m.sha(out / "selected_manifest.csv") == m.sha(
        out2 / "selected_manifest.csv"
    )
    assert len(m.validate_manifest(local / "external_test_v2", set())) == 4


def test_notebook_and_report():
    from docx import Document

    cells = json.loads(
        next(Path("audio_deepfake_detector/notebooks").glob("20_*.ipynb")).read_text()
    )["cells"]
    for c in cells:
        if c["cell_type"] == "code":
            compile("".join(c["source"]), "20", "exec")
    assert "RUN_AUDIO_DOWNLOAD = False" in "".join(cells[3]["source"])
    d = Document("docs/VKR_EXPERIMENT_RESULTS.docx")
    assert len(d.tables) >= 12 and len(d.inline_shapes) >= 15
    assert "0,846343" in d.tables[7].rows[5].cells[1].text
    assert any("9cdcbea646c74747ad600518c3dfc065" in p.text for p in d.paragraphs)


def test_low_disk(monkeypatch, tmp_path):
    monkeypatch.setattr(m.shutil, "disk_usage", lambda p: SimpleNamespace(free=2**30))
    with pytest.raises(OSError):
        m.space(tmp_path, 1)


def test_metadata_only(tmp_path, monkeypatch):
    import sys

    keys = ["train", "validation", "test_unseen"]
    pd.DataFrame(
        [
            dict(
                sample_id="raw_real_M-AILABS_book_s" + str(i),
                subset="M-AILABS",
                split=k,
            )
            for i, k in enumerate(keys)
        ]
    ).to_csv(tmp_path / "ruasd_final_manifest.csv", index=False)
    entries = []
    records = []
    for i in range(1000):
        name = f"book_s{i}.wav"
        entries.append(
            SimpleNamespace(path=m.PREFIX + name, size=412197 + (308 if not i else 0))
        )
        records.append(
            dict(
                path=name,
                language="ru",
                architecture="RVC",
                original_file=f"ru_RU/by_book/male/r{i % 5}/book/wavs/{name}",
            )
        )
    meta = tmp_path / "fixture.csv"
    pd.DataFrame(records).to_csv(meta, sep="|", index=False)

    def download(repo, path, **kw):
        assert path == m.PREFIX + "meta.csv" and kw["revision"] == m.REV
        return meta

    api = SimpleNamespace(
        dataset_info=lambda *a, **k: SimpleNamespace(sha=m.REV),
        list_repo_tree=lambda *a, **k: entries,
    )
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(
            HfApi=lambda **k: api, hf_hub_download=download, __version__="fixture"
        ),
    )
    folder = m.audit(
        tmp_path, "secret-fixture", Path("docs/evidence/rvc18_file_predictions.csv")
    )
    info = json.loads((folder / "metadata_audit.json").read_text())
    assert not info["errors"] and info["pairs"] == 997
    assert info["status"] == ["METADATA_AUDITED"]
    assert all("secret-fixture" not in p.read_text() for p in folder.iterdir())
