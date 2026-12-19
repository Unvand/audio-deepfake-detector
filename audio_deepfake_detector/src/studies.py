"""Опытные протоколы после №27. Все входы оценки отделены от оптимизации."""

import json
import shutil
import subprocess

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import combined_external as ext
from . import combined_finetuning as ft
from . import combined_xlsr as c
from .combined_dataset import check

FT = "training_combined_ft_v1/runs/combined_ft2_safe_v2/full/FT2"


def inspect(base):
    root = base / FT
    last = ft.latest(root)
    best = ft.read(root, "best")
    initial = json.loads((root / "initial.json").read_text())
    h = last["history"]
    ident = last["identity"]
    cfg = ident["settings"]
    check(
        ident == best["identity"] == initial["identity"]
        and ident["head"] == ext.HEAD
        and ident["encoder"] == ext.ENCODER
        and cfg["layers"] == 2,
        "Версия",
    )
    ft.verify_frozen(initial["baseline"])
    check(
        h == json.loads((root / "history.json").read_text())
        and best["epoch"]
        == last["best"]
        == 1 + np.argmax([v["validation"]["criterion"] for v in h])
        and best["metrics"] == h[last["best"] - 1]["validation"],
        "История",
    )
    steps = (38541 + cfg["batch"] * cfg["accumulation"] - 1) // (
        cfg["batch"] * cfg["accumulation"]
    )
    count = len(h) * steps + last["step"]
    check(
        last["scheduler"]["last_epoch"] == count
        and last["scaler"]["scale"] > 0
        and len(last["optimizer"]["state"]) == len(last["weights"])
        and all(int(v["step"]) == count for v in last["optimizer"]["state"].values()),
        "AdamW/AMP",
    )
    check(
        all(
            torch.isfinite(t).all()
            for state in (last, best)
            for t in state["weights"].values()
        ),
        "Веса",
    )
    done = not last["step"] and (
        len(h) >= cfg["epochs"] or len(h) - last["best"] >= cfg["patience"]
    )
    print("Эпоха, шаг, закончено", last["epoch"], last["step"], done)
    return done, best["metrics"]


def aggregate(x):
    x = np.sort(x)
    k = len(x) // 10
    return {
        "mean": x.mean(),
        "median": np.median(x),
        "maximum": x.max(),
        "q90": np.quantile(x, 0.9),
        "trim": x[k : len(x) - k].mean(),
        "top3": x[-3:].mean(),
    }


def calibrate(d, out):
    import matplotlib.pyplot as plt
    from scipy.optimize import minimize_scalar
    from scipy.special import expit, logit
    from sklearn.metrics import (
        brier_score_loss,
        det_curve,
        precision_recall_curve,
        roc_curve,
    )

    f = d.groupby(["dataset", "sample_id", "label_id"], as_index=False).score.mean()
    # Детерминированные непересекающиеся половины по файлам
    fit = f.sample_id.map(lambda x: int(c.key(x), 16) % 2 == 0)
    z = logit(f.score.clip(1e-7, 1 - 1e-7).to_numpy())
    y = f.label_id.to_numpy()
    t = minimize_scalar(
        lambda t: np.mean(np.logaddexp(0, z[fit] / t) - y[fit] * z[fit] / t),
        bounds=(0.05, 20),
        method="bounded",
    ).x
    x, _r, th = roc_curve(y[fit], expit(z[fit] / t), drop_intermediate=False)
    threshold = th[np.where(x <= 0.05)[0][-1]]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    result = {
        "T": t,
        "threshold": float(threshold) if np.isfinite(threshold) else "reject_all",
    }
    a = y[~fit]
    for name, s in [("C", f.score.to_numpy()[~fit]), ("T", expit(z[~fit] / t))]:
        bins = np.minimum((s * 10).astype(int), 9)
        ece = sum(abs((a - s)[bins == j].sum()) for j in range(10)) / len(s)
        for ax, fn, title in zip(
            axes,
            [roc_curve, det_curve, precision_recall_curve],
            ["ROC", "DET", "Precision–Recall"],
        ):
            u, v, _ = fn(a, s)
            ax.plot(v, u, label=name) if title.startswith("P") else ax.plot(
                u, v, label=name
            )
            ax.set_title(title)
            ax.legend()
        result[name] = {
            "brier": brier_score_loss(a, s),
            "ece": ece,
            "eer": ext.r.equal_error_rate(a, s),
            "uncertain": int((abs(s - 0.5) < 0.1).sum()),
            "fpr": float((s[a == 0] >= threshold).mean()),
        }
    fig.savefig(out / "curves.png")
    print(result)
    c.write_json(out / "calibration.json", result)


def alter(x, kind):
    if kind in ("mp3", "opus"):

        def call(data, args):
            return subprocess.run(
                ["ffmpeg", "-loglevel", "error", *args, "pipe:1"],
                input=data,
                capture_output=True,
                check=True,
            ).stdout

        raw = ["-f", "f32le", "-ar", "16000", "-ac", "1"]
        buf = call(
            x.astype("<f4").tobytes(),
            raw
            + [
                "-i",
                "pipe:0",
                "-c:a",
                "lib" + ("mp3lame" if kind == "mp3" else "opus"),
                "-b:a",
                "48k",
                "-f",
                "mp3" if kind == "mp3" else "ogg",
            ],
        )
        return np.frombuffer(call(buf, ["-i", "pipe:0"] + raw), "<f4")[: len(x)]
    if kind == "phone":
        return ft.resample_poly(ft.resample_poly(x, 1, 2), 2, 1)[: len(x)]
    return (
        ft.augment(x, ft.Config(**{kind: 1}), np.random.default_rng(42))
        if kind != "clean"
        else x
    )


class Probe(nn.Module):
    """Замороженные кадры, общая схема головы и обучаемая смесь слоёв."""

    def __init__(self, model, mode):
        super().__init__()
        self.encoder = model.encoder.requires_grad_(False)
        self.mode = mode
        self.head = model.head.requires_grad_(True)
        if mode in ("mean", "attention"):
            self.head[0] = nn.Linear(1024, 256)
        if mode in ("asp", "attention"):
            self.att = nn.Sequential(
                nn.Linear(1024, 128), nn.Tanh(), nn.Linear(128, 1, bias=False)
            )
            nn.init.zeros_(self.att[-1].weight)
        if mode == "mix":
            self.alpha = nn.Parameter(torch.zeros(4))

    def forward(self, x, n):
        mask = torch.arange(x.size(1), device=x.device)[None, :] < n[:, None]
        self.encoder.eval()
        state = self.encoder(
            x,
            attention_mask=mask.long(),
            output_hidden_states=self.mode in ("mix", "8", "16"),
        )
        h = state.last_hidden_state
        if self.mode == "mix":
            h = sum(
                w * state.hidden_states[i]
                for w, i in zip(self.alpha.softmax(0), (6, 12, 18, 24))
            )
        if self.mode in ("8", "16"):
            h = state.hidden_states[int(self.mode)]
        h = h.float()
        valid = (
            torch.arange(h.size(1), device=x.device)[None, :]
            < self.encoder._get_feat_extract_output_lengths(n)[:, None]
        )
        logits = (
            self.att(h).squeeze(-1)
            if hasattr(self, "att")
            else torch.zeros_like(h[:, :, 0])
        )
        w = logits.masked_fill(~valid, -torch.inf).softmax(1).unsqueeze(-1)
        mean = (w * h).sum(1)
        std = ((h - mean[:, None]).square() * w).sum(1).clamp_min(1e-12).sqrt()
        return self.head(
            mean if self.mode in ("mean", "attention") else torch.cat([mean, std], 1)
        ).flatten()


def trial(model, d, data, root, mode, pilot):
    # Для LoRA обучаем только q/v верхних блоков и MLP.
    if mode == "lora":
        from peft import LoraConfig, get_peft_model

        model.encoder = get_peft_model(
            model.encoder,
            LoraConfig(
                r=8,
                lora_alpha=16,
                target_modules=["q_proj", "v_proj"],
                layers_to_transform=[22, 23],
                layers_pattern="layers",
            ),
        )
        model.head.requires_grad_(True)
    else:
        model = Probe(model, mode)
        model.head = c.head("C", 0.2)
        if mode in ("mean", "attention"):
            model.head[0] = nn.Linear(1024, 256)
    model.cuda()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    cfg = ft.Config(workers=0)
    tr = d[d.split == "train"]
    for epoch in range(1, 2 if pilot else 6):
        path = root / f"{epoch}.pth"
        receipt = path.with_suffix(".json")
        if receipt.exists():
            obj = c.checked(path, json.loads(receipt.read_text())["sha256"])
            ft.apply_delta(model, obj["weights"])
            opt.load_state_dict(obj["opt"])
            continue
        torch.manual_seed(42 + epoch)
        sampled = tr.sample(
            n=len(tr), replace=True, weights="sampling_weight", random_state=42 + epoch
        )
        model.train()
        model.encoder.eval()
        for batch in ft.loader(sampled, data, cfg, epoch):
            opt.zero_grad()
            _, loss = ft.forward(model, batch, torch.device("cuda"), False)
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
        metrics = ft.validate(
            model, d[d.split == "validation"], data, cfg, torch.device("cuda")
        )
        print(epoch, metrics["criterion"])
        ft.publish(
            root,
            str(epoch),
            {
                "weights": ft.delta(model),
                "opt": opt.state_dict(),
                "epoch": epoch,
                "step": 0,
                "metrics": metrics,
            },
        )


def closed(base):
    folder = base / "combined_dataset_v1/runs" / c.RUN
    path = folder / "test.csv.gz"
    check(
        c.file_sha256(folder / "complete.json") == c.COMPLETE
        and c.file_sha256(path)
        == json.loads((folder / "complete.json").read_text())["sha256"][path.name],
        "№24",
    )
    d = pd.read_csv(path, low_memory=False)
    check(
        len(d) == 9062
        and d.split.eq("test").all()
        and d.label.map(c.ar.PROJECT_LABELS).eq(d.label_id).all(),
        "test",
    )
    c.ar.download_arad(c.ARAD, c.ar.official_snapshot(c.cd.REV), include_test=True)
    n = np.rint(d.valid_duration_sec * d.sample_rate).astype(int)
    d["samples"] = np.where(d.dataset == "RuASD", (n + 1) // 2, n)
    print("Исключены короткие окна", sum(d.samples < 400))
    return d[d.samples >= 400].copy(), {}


def wave(row, base, data):
    if row.split != "test":
        return c.waveform(row, data)
    if row.dataset == "RuASD":
        window = c.cd.flac_window(
            base / "prepared_v1" / row.audio_path, row.valid_duration_sec
        )
    else:
        x, sr, _ = c.ar.load_parquet_audio(c.ARAD, row.audio_path)
        window = c.ar.waveform_window(x, sr, 0)
    check(c.cd.pcm_hash(window) == row.pcm_sha256, "test PCM")
    return window[0]


@torch.inference_mode()
def predict(d, base, data, model, out, kind):
    scores = []
    for start in range(0, len(d), 128):
        group = d.iloc[start : start + 128]
        path = out / f"{start}.json"
        ids = c.key(group.segment_id.tolist())
        if not path.exists():
            values = []
            for row in group.itertuples():
                x = wave(row, base, data)[: row.samples]
                values.append(
                    ext.predict(
                        alter(x, kind), (model.encoder, model.head), "Baseline"
                    )["scores"][0]
                )
            c.write_json(path, {"ids": ids, "values": values, "sha": c.key(values)})
        obj = json.loads(path.read_text())
        check(
            obj["ids"] == ids
            and obj["sha"] == c.key(obj["values"])
            and len(obj["values"]) == len(group),
            "Часть",
        )
        scores.extend(obj["values"])
        print(len(scores), len(d))
    d = d.assign(score=scores)
    metrics = c.metrics(d, d.score.to_numpy())
    c.write_json(out / "metrics.json", metrics)
    print(metrics["files"])
    return d


def long_audio(d, out):
    records = []
    for (dataset, sid), g in d.sort_values("segment_index").groupby(
        ["dataset", "sample_id"]
    ):
        records.append(
            dict(
                dataset=dataset,
                id=sid,
                label=int(g.label_id.iloc[0]),
                seconds=g.samples.sum() / 16000,
                **aggregate(g.score),
            )
        )
    pd.DataFrame(records).to_csv(out / "files.csv", index=False)
    # Составные последовательности без смешивания разных классов внутри окна
    rows = []
    for ds, g in d[d.samples == 64000].groupby("dataset"):
        for n in (4, 15, 45):
            for k in (0, 1, n // 2, n):
                for seed in range(50):
                    z = np.concatenate(
                        [
                            g[g.label_id == y]
                            .score.sample(m, replace=True, random_state=seed)
                            .values
                            for y, m in [(0, n - k), (1, k)]
                        ]
                    )
                    rows.append(
                        dict(
                            dataset=ds,
                            seconds=n * 4,
                            fake_windows=k,
                            seed=seed,
                            **aggregate(z),
                        )
                    )
    pd.DataFrame(rows).to_csv(out / "mixed.csv", index=False)


def experiment(base, num, mode, pilot, commit, external=False, seal=""):
    check(
        torch.cuda.is_available() and shutil.disk_usage("/content").free > 10 * 2**30,
        "Нужны GPU и свободное место",
    )
    torch.manual_seed(42)
    if num == 28:
        check(seal == "FINAL_C_015" and not pilot, "Закрытый протокол")
    if num == 29:
        check(inspect(base)[0] and not pilot, "Сначала завершите №27")
    spec = {
        "num": num,
        "mode": mode,
        "pilot": pilot,
        "commit": commit,
        "head": ext.HEAD,
        "seed": 42,
        "protocol": c.PROTOCOL,
        "external": external,
    }
    if num == 29:
        spec["ft"] = c.file_sha256(base / FT / "best.pth")
    out = base / "studies_v1" / str(num) / c.key(spec)
    print(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "complete.json").exists():
        return print("Уже завершено")
    c.write_json(out / "settings.json", spec)
    dev = torch.device("cuda")
    d, data = closed(base) if num == 28 else ft.prepare(base, pilot)[::2]
    if num in (30, 34) and mode != "lora":
        kwargs = {mode: 0.5} if num == 30 and mode != "clean" else {}
        cfg = ft.Config(
            layers=int(mode) if num == 34 else 2, epochs=1 if pilot else 5, **kwargs
        )
        ft.run(ft.initialize(base, cfg).cuda(), d, data, cfg, out, commit, dev)
    elif num in (32, 33, 34):
        trial(ft.initialize(base, ft.Config(layers=0)), d, data, out, mode, pilot)
    else:
        model = ft.initialize(base, ft.Config(layers=0)).cuda().eval()
        valid = d if num == 28 else d[d.split == "validation"]
        if num == 29:
            frozen = ft.validate(model, valid, data, ft.Config(), dev)
            ft.verify_frozen(frozen)
            del model
            model = ft.best_model(base, base / FT).cuda()
            actual = ft.validate(model, valid, data, ft.Config(), dev)
            expected = ft.read(base / FT, "best")["metrics"]
            for k in ["ArAD", "RuASD"]:
                check(
                    expected["files"][k]["confusion"]
                    == actual["files"][k]["confusion"],
                    "FT2 validation",
                )
            c.write_json(out / "validation.json", {"C": frozen, "FT2": actual})
            if external:
                for name in ("private", "mlaad"):
                    rows, _ = (
                        ext.private_inputs(base)
                        if name == "private"
                        else ext.mlaad_inputs(base, None)
                    )
                    for label, net in [
                        ("FT2", model),
                        (
                            "Frozen",
                            ft.initialize(base, ft.Config(layers=0)).cuda().eval(),
                        ),
                    ]:
                        root = out / name / label / c.key(rows.sha256.tolist())
                        pred = ext.progress(
                            rows, (net.encoder, net.head), "Baseline", root
                        )
                        result = ext.measure(
                            rows.assign(fake_score=[np.mean(p["scores"]) for p in pred])
                        )
                        print(name, label, result)
                        c.write_json(root / "metrics.json", result)
        else:
            f = predict(valid, base, data, model, out, mode)
            if num == 35:
                calibrate(f, out)
            if num == 36:
                long_audio(f, out)
    c.write_json(out / "complete.json", spec)
