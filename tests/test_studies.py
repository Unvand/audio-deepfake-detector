import json
from pathlib import Path

import numpy as np
import torch

from audio_deepfake_detector.src import studies as s


def test_studies():
    for n in range(28, 37):
        cells = json.loads(
            next(Path("audio_deepfake_detector/notebooks").glob(f"{n}_*")).read_text()
        )["cells"]
        for cell in cells:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "study", "exec")
        assert cells[-1]["source"][0].strip() == "RUN=False"
    assert s.aggregate([0.2, 0.6])["mean"] == 0.4
    for kind in ("room", "band", "phone", "gain", "noise", "codec"):
        assert len(s.alter(np.ones(1600, dtype="f") * 0.1, kind)) == 1600


def test_pool_padding():
    from types import SimpleNamespace

    class Encoder(torch.nn.Module):
        def forward(self, x, **kw):
            return SimpleNamespace(last_hidden_state=x[:, :, None].expand(-1, -1, 1024))

        def _get_feat_extract_output_lengths(self, n):
            return n

    for mode in ["mean", "attention", "stats", "asp"]:
        probe = s.Probe(
            SimpleNamespace(encoder=Encoder(), head=s.c.head("C", 0.2)), mode
        ).eval()
        out = probe(
            torch.tensor([[1.0, 2.0, 0.0], [1.0, 2.0, 10.0]]), torch.tensor([2, 2])
        )
        torch.testing.assert_close(out[0], out[1])


def test_desktop_segment_alignment(monkeypatch, tmp_path):
    import soundfile as sf

    from audio_deepfake_detector.src import desktop_c

    path = tmp_path / "x.wav"
    sf.write(path, np.zeros(256399), 16000)
    seen = []

    def mock(x, model, mode):
        seen.append(len(x))
        return {"scores": [0.5] * 4}

    monkeypatch.setattr(desktop_c.e, "predict", mock)
    result = desktop_c.analyze(path, None, preview=True)
    assert result["mel"].shape[0] == 64
    assert seen == [256000] and result["label"] == "FAKE"
