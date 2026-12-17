import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from audio_deepfake_detector.src import mlaad_error_analysis as m


@pytest.fixture
def frame():
    return pd.DataFrame(
        dict(
            file_id=list("abcdefgh"),
            pair_id=list("11223344"),
            true_label=[0, 1] * 4,
            true_class=["REAL", "FAKE"] * 4,
            speaker_id=list("AAAABBBB"),
            book=list("aabbcccc"),
            duration_group=["x"] * 8,
            duration_seconds=[None] + [2] * 7,
            fake_score=[0.1, 0.9, 0.5, 0.4, 0.6, 0.8, 0.3, 0.2],
        )
    )


def test_stats(frame):
    t = m.tables(frame)
    assert t["cases"].group.tolist() == ["TN", "TP", "FP", "FN", "FP", "TP", "TN", "FN"]
    assert t["score_statistics"].loc["REAL", "mean"] == pytest.approx(0.375)
    np.testing.assert_allclose(t["pair_analysis"].delta_score, [0.8, -0.1, 0.2, -0.1])
    assert t["speaker_analysis"].pairs.tolist() == [2, 2]
    assert t["book_analysis"].real.tolist() == [1, 1, 2]
    assert t["threshold_analysis"].loc[50, "fpr"] == 0.5
    assert t["cases"].near.sum() == 1


def test_bad(frame):
    with pytest.raises(ValueError):
        m.tables(frame.iloc[:-1])
    frame.loc[1, "fake_score"] = np.nan
    with pytest.raises(ValueError):
        m.tables(frame)


def test_output(frame, tmp_path):
    p = tmp_path / "best_model.pth"
    p.write_bytes(b"unchanged")
    dirs = [
        m.analyze(frame, frame, {"checkpoint": {}}, tmp_path, "test") for _ in range(2)
    ]
    assert dirs[0] != dirs[1] and p.read_bytes() == b"unchanged"
    m.seal(dirs[1])
    for name, digest in m.r.read(dirs[1] / "checksums.json").items():
        assert m.r.sha(dirs[1] / name) == digest
    assert len(list(dirs[0].glob("*.png"))) == 6


def test_audio(frame, tmp_path):
    x = np.sin(2 * np.pi * 440 * np.arange(16000) / 16000) * 0.2
    p = tmp_path / "a.wav"
    sf.write(p, x, 16000)
    frame["audio_path"] = p
    frame["sha256"] = m.r.sha(p)
    out = tmp_path / "run"
    out.mkdir()
    m.acoustics(frame, out, "test")
    assert m.features(p)["centroid"] == pytest.approx(440, abs=1)
    assert (
        len(m.cached(frame, tmp_path / "_cache/test/audio", lambda _: pytest.fail()))
        == 8
    )
    assert np.mean(m.transform(x, "C") ** 2) == pytest.approx(0.05**2)
    assert np.std(m.transform((-1.0) ** np.arange(16000), "A")[500:-500]) < 0.01


def test_notebook():
    cells = json.loads(
        next(Path("audio_deepfake_detector/notebooks").glob("21_*.ipynb")).read_text()
    )["cells"]
    for c in cells:
        if c["cell_type"] == "code":
            compile("".join(c["source"]), "21", "exec")
    env = {}
    exec("".join(cells[3]["source"]), env)
    assert (
        env["RUN_SAVED_RESULTS_ANALYSIS"]
        and not env["RUN_AUDIO_FEATURE_ANALYSIS"]
        and not env["RUN_CONTROLLED_INFERENCE"]
    )


def test_wrong_source(tmp_path):
    (tmp_path / "checksums.json").write_text("{}")
    with pytest.raises(ValueError):
        m.load(tmp_path)
