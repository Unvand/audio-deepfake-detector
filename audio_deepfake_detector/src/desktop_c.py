"""Локальная C/15. Аудио не передаётся на сервер."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import combined_external as e


def load(folder, device="auto", status=print):
    from transformers import Wav2Vec2Model

    device = (
        ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    )
    status("Проверка C/15")
    head, _ = e.checkpoint(Path(folder))
    status("XLS-R 300M · загрузка или чтение из кэша Hugging Face")
    enc = Wav2Vec2Model.from_pretrained(e.train.MODEL_ID, revision=e.train.REV)
    status("Проверка SHA-256 энкодера")
    e.check(e.encoder_digest(enc) == e.ENCODER, "Другие веса XLS-R")
    return enc.eval().requires_grad_(False).to(device), head.to(device)


def analyze(path, model, cancel=lambda: False, status=lambda x: None, preview=False):
    start = time.perf_counter()
    x, sr = e.decode_audio(Path(path))
    y = e.resample_mono(x, sr, 16000)
    scores = []
    for i in range(0, len(y) - 399, 256000):
        if cancel():
            raise InterruptedError
        status(f"{Path(path).name} · {i / 16000:.0f} / {len(y) / 16000:.1f} с")
        scores.extend(e.predict(y[i : i + 256000], model, "Baseline")["scores"])
    e.check(bool(scores), "Короче 25 мс")
    s = float(np.mean(scores))
    result = {
        "file": Path(path).name,
        "model": "C/15",
        "sha256": e.HEAD,
        "rate": sr,
        "seconds": len(y) / 16000,
        "score": s,
        "label": "FAKE" if s >= 0.5 else "REAL",
        "segments": scores,
        "rtf": (time.perf_counter() - start) / (len(y) / 16000),
    }
    if preview:
        import librosa

        power = librosa.feature.melspectrogram(
            y=y[:64000], sr=16000, n_fft=400, hop_length=160, n_mels=64
        )
        result["mel"] = librosa.power_to_db(power, ref=np.max)
    return result


if __name__ == "__main__":
    import soundfile as sf

    path = Path(sys.argv[2])
    x, sr = sf.read(path, always_2d=True)
    x = x.mean(1)
    print(
        json.dumps(
            {
                "rate": sr,
                "seconds": len(x) / sr,
                "wave": x[:: max(1, len(x) // 800)].tolist(),
                "spectrum": np.abs(np.fft.rfft(x[:2048])).tolist()[:256],
            }
        ),
        flush=True,
    )
    model = load(sys.argv[1], status=lambda m: print(m, file=sys.stderr))
    print(json.dumps(analyze(path, model)))
