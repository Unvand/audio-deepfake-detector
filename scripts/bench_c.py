"""python -m scripts.bench_c C каталог_частей_validation [путь.wav]"""

import io
import resource
import sys
import time
from pathlib import Path

import torch
from torch.ao.quantization import quantize_dynamic

from audio_deepfake_detector.src import desktop_c as app


@torch.inference_mode()
def bench(folder, cache, *paths):
    start = time.perf_counter()
    net, _ = app.e.checkpoint(folder)
    print("load", time.perf_counter() - start, torch.__version__)
    x = torch.cat(
        [
            app.e.train.checked(p, app.e.r.read(p.with_suffix(".json"))["sha256"])["x"]
            for p in sorted(cache.glob("*.pt"))
        ]
    )
    ref = net(x).sigmoid()
    for model in (net, quantize_dynamic(net, {torch.nn.Linear}, dtype=torch.qint8)):
        buf = io.BytesIO()
        torch.save(model.state_dict(), buf)
        score = model(x).sigmoid()
        start = time.perf_counter()
        for _ in range(5):
            model(x)
        print(
            len(x),
            len(buf.getvalue()),
            (time.perf_counter() - start) / 5,
            (score - ref).abs().max().item(),
            ((score >= 0.5) != (ref >= 0.5)).sum().item(),
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
    if paths:
        start = time.perf_counter()
        encoder, _ = app.load(folder, "cpu")
        print("encoder", time.perf_counter() - start)
        for p in paths:
            for head in (net, model):
                result = app.analyze(p, (encoder, head))
                print(
                    result["rtf"] * result["seconds"],
                    result["rtf"],
                    result["score"],
                    result["label"],
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                )


if __name__ == "__main__":
    bench(*map(Path, sys.argv[1:]))
