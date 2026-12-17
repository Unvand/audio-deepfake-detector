"""№22. Парная диагностика замороженного XLS-R. Веса только для чтения."""

import hashlib
import json
from pathlib import Path
from uuid import uuid4

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import mlaad_error_analysis as prev
from . import rvc_analysis as r
from .ruasd_preparation import segment_with_padding

SR = 16000
WINDOW = 4 * SR
TOL = 1e-5
LEVELS = (0, 250, 500, 1000, 2000)
NAMES = {
    "A": "silence_trim",
    "B": "silence_insertion",
    "C": "duration",
    "D": "padding_mask",
}
PINS = {
    "be7ed862b9f842d598e4e41553d3dd84": (
        "56288552f71a1b9c61cac72ed1ede37535de28a89e34ebf842b6b4bfeb3abc0f",
        "audio_features",
    ),
    "b6e544f3c3314ebcac7764e46df5aec8": (
        "44e4b72fafe1664e52add7b3179a8fa102e85b880e5141e86104f00a4c0fe2f5",
        "controlled_inference_results",
    ),
}
PARAMS = {
    "rate": SR,
    "window": WINDOW,
    "frame": 320,
    "hop": 160,
    "db": -40,
    "guard": 1600,
    "levels_ms": LEVELS,
    "noise_rms": 1e-4,
    "threshold": 0.5,
    "tolerance": TOL,
    "batch": 2,
}


def sources(folder):
    f, _, c = prev.load(folder / "external_rvc_v2" / prev.SOURCE)
    for name, (digest, table) in PINS.items():
        path = folder / "mlaad_error_analysis" / name
        if r.sha(path / "checksums.json") != digest:
            raise ValueError("Другой реестр №21")
        for file, h in r.read(path / "checksums.json").items():
            if r.sha(path / file) != h:
                raise ValueError("Повреждён " + file)
        cfg = r.read(path / "analysis_config.json")
        if cfg["source"] != prev.SOURCE or any(
            cfg[k] != c[k] for k in ("checkpoint", "threshold", "preprocessing")
        ):
            raise ValueError("Несовместимый запуск")
        data = pd.read_csv(path / (table + ".csv"))
        cols = ["true_label", "pair_id", "fake_score"]
        pd.testing.assert_frame_equal(
            f.set_index("file_id")[cols].sort_index(),
            data.set_index("file_id")[cols].sort_index(),
            atol=1e-14,
            rtol=0,
        )
        if table == "audio_features":
            f = f.merge(data[["file_id", "silence"]], validate="one_to_one")
        elif data.delta_repeat.abs().max() > TOL or cfg["limit"] is not None:
            raise ValueError("Проверьте Repeat №21")
    return f, c


def prepare(base, token, restore):
    from . import mlaad_evaluation as me

    run = base / "training_arad_xlsr_v1/runs/xlsr_arad_frozen_v1"
    f, c = sources(run / "evaluations")
    old, _, _ = r.load_result(
        run / "evaluations/external_rvc/d68e073455f4481290acea1b12ea65f9"
    )
    rows = me.restore(
        base, Path("/content/datasets/external_test_v2"), old, token, enabled=restore
    )
    f = f.merge(rows[["sha256", "audio_path"]], on="sha256", validate="one_to_one")
    if len(f) != 1842:
        raise ValueError("Состав WAV отличается от №19")
    return run, f, c


def select(f, limit, seed):
    real = f[f.true_label == 0].sort_values("pair_id").sample(frac=1, random_state=seed)
    if limit is not None and not 1 <= limit <= len(real):
        raise ValueError("PAIR_LIMIT")
    rank = real.groupby(["speaker_id", "duration_group"]).cumcount()
    ids = (
        real.assign(rank_id=rank)
        .sort_values("rank_id", kind="stable")
        .pair_id.tolist()[:limit]
    )
    result = f[f.pair_id.isin(ids)].sort_values(["pair_id", "true_label"]).copy()
    if (
        len(result) != 2 * len(ids)
        or result.duplicated(["pair_id", "true_label"]).any()
    ):
        raise ValueError("Неполные пары")
    return result


def activity(x):
    """Энергия каждые 10 мс, защита 100 мс. Индексы в отсчётах."""
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Некорректное аудио")
    padded = np.pad(x, (0, 320))
    energy = np.mean(
        np.lib.stride_tricks.sliding_window_view(padded, 320)[::160] ** 2, axis=1
    )
    active = np.flatnonzero(energy > energy.max() * 1e-4)
    if not len(active):
        return None
    return max(0, int(active[0]) * 160 - 1600), min(
        len(x), int(active[-1]) * 160 + 1920
    )


def start(x, n):
    """Самое энергичное окно заданной длины с шагом 10 мс."""
    if len(x) < n:
        return None
    power = np.r_[0, np.cumsum(x.astype(float) ** 2)]
    return int(np.argmax((power[n:] - power[:-n])[::160])) * 160


def inspect(path):
    x = prev.waveform(path)[2]
    edges = activity(x)
    j = start(x, WINDOW)
    i = j + SR if j is not None else start(x, 2 * SR)
    return {
        "samples": len(x),
        "edges": edges,
        "start4": j,
        "start2": i,
        "active2": bool(i is not None and activity(x[i : i + 2 * SR]) is not None),
        "active4": bool(
            j is not None and activity(x[j + 3 * SR // 2 : j + 5 * SR // 2]) is not None
        ),
    }


def variants(x, seed):
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 1e-4, 2 * SR).astype("float32")
    for ms in LEVELS:
        n = ms * 16
        yield "B", ms, np.pad(x, (0, n))
        if n:
            yield "N", ms, np.r_[x, noise[:n]]


def windows(x, length=WINDOW):
    return [
        (v, np.arange(length) < round(sec * SR))
        for v, sec in segment_with_padding(x, SR, length / SR)
    ]


def hidden_length(n, kernels, strides):
    for k, s in zip(kernels, strides):
        n = (n - k) // s + 1
    return n


def load_model(run, c):
    import torch
    from transformers import Wav2Vec2Model

    from . import arad_external as a

    if not torch.cuda.is_available():
        raise RuntimeError("Выберите GPU T4")
    state, cfg = a.checkpoint(run)
    if (
        state["identity"]["model_revision"] != c["model_revision"]
        or state["identity"]["encoder_sha256"] != c["encoder_sha256"]
    ):
        raise ValueError("Версия XLS-R")
    encoder = Wav2Vec2Model.from_pretrained(cfg.model_id, revision=c["model_revision"])
    return a.restore(encoder, state, cfg, torch.device("cuda")).eval()


def forward(model, parts, audit=False):
    """Штатный forward. При аудите проверяем реальные входы энкодера и головы."""
    import torch

    device = next(model.parameters()).device
    x, mask = [torch.from_numpy(np.stack(v)).to(device) for v in zip(*parts)]
    capture = {}
    handles = []
    if audit:

        def read_encoder(module, args, kwargs, result):
            capture.update(
                hidden=result.last_hidden_state,
                attention=kwargs["attention_mask"],
                wave=args[0],
            )

        def read_head(module, args):
            capture.update(pooled=args[0])

        handles = [
            model.encoder.register_forward_hook(read_encoder, with_kwargs=True),
            model.head.register_forward_pre_hook(read_head),
        ]
    with torch.inference_mode():
        try:
            logits = model(x, mask).reshape(-1)
        finally:
            for h in handles:
                h.remove()
        scores = torch.sigmoid(logits).tolist()
        if not audit:
            return scores
        enc = model.encoder
        cfg = enc.config
        h = capture["hidden"]
        lengths = [
            max(1, hidden_length(n, cfg.conv_kernel, cfg.conv_stride))
            for n in mask.sum(1).tolist()
        ]
        expected = mask.clone()
        expected[:, :400] = True
        valid = (
            torch.arange(h.size(1), device=device)[None, :]
            < torch.tensor(lengths, device=device)[:, None]
        )
        actual = enc._get_feature_vector_attention_mask(h.size(1), expected.long())
        manual = torch.stack([row[:n].mean(0) for row, n in zip(h, lengths)])
        if (
            hidden_length(x.size(1), cfg.conv_kernel, cfg.conv_stride) != h.size(1)
            or not torch.equal(expected, capture["attention"].bool())
            or not torch.equal(x, capture["wave"])
            or not torch.equal(actual, valid)
            or not torch.allclose(manual, capture["pooled"], atol=1e-5, rtol=1e-5)
        ):
            raise ValueError("Расхождение маски или pooling")
        negative = model.head(h.mean(1)).reshape(-1)
        return [
            {
                "score": s,
                "logit": z,
                "frames": h.size(1),
                "valid_frames": n,
                "negative": d,
                "negative_logit": l,
            }
            for s, z, n, d, l in zip(
                scores,
                logits.tolist(),
                lengths,
                negative.sigmoid().tolist(),
                negative.tolist(),
            )
        ]


def score(model, x):
    parts = windows(x)
    return float(
        np.mean(
            [
                v
                for i in range(0, len(parts), 2)
                for v in forward(model, parts[i : i + 2])
            ]
        )
    )


def audit(model, x, out, neighbor):
    """Сравнение одной записи отдельно и с длинным соседом при той же ширине."""
    cfg = model.encoder.config
    tests = {}
    for seconds in (2, 3, 4, 6):
        part = windows(x, seconds * SR)[0]
        tests[str(seconds)] = forward(model, [part], True)[0]
    other = windows(neighbor)[0]
    part = windows(x)[0]
    batch = forward(model, [part, other], True)[0]
    tail = forward(model, [windows(np.r_[other[0], x[:200]])[-1]], True)[0]
    ref = tests["4"]
    for case in [*tests.values(), batch]:
        case.update(
            delta=case["score"] - ref["score"],
            delta_logit=case["logit"] - ref["logit"],
            flip=(case["score"] >= 0.5) != (ref["score"] >= 0.5),
        )
    info = {
        "padding": tests,
        "batch": batch,
        "tail_200": tail,
        "kernels": list(cfg.conv_kernel),
        "strides": list(cfg.conv_stride),
        "norm": cfg.feat_extract_norm,
        "input_valid": len(x),
        "padding_samples": WINDOW - len(x),
        "D1": "D0: проверено на двухсекундном фрагменте",
        "A2": "Несовместима с префиксной маской",
        "pool_checked": True,
    }
    prev.dump(out / "masking_audit.json", info)
    fig, axes = plt.subplots(3, 1, figsize=(9, 5), sharex=True)
    axes[0].plot(np.arange(WINDOW) / SR, part[0], lw=0.5)
    axes[0].set_ylabel("Амплитуда")
    axes[1].plot(np.arange(WINDOW) / SR, part[1].astype(int))
    axes[1].set_ylabel("Маска входа")
    axes[2].step(
        np.arange(ref["frames"]) * np.prod(cfg.conv_stride) / SR,
        (np.arange(ref["frames"]) < ref["valid_frames"]).astype(int),
        where="post",
    )
    axes[2].set(xlabel="Время, с", ylabel="Кадры pooling")
    for ax in axes:
        ax.axvspan(2, 4, color="orange", alpha=0.2)
    axes[0].set_title("Первые 2 с валидны, справа — техническое дополнение")
    prev.savefig(fig, out / "mask.png")
    return info


def plan(f, out, enabled):
    meta = prev.cached(
        f, out.parent / "_cache" / r.sha(Path(__file__)) / "inspect", inspect
    )
    rows = f.merge(
        meta,
        on=["file_id", "true_label", "pair_id", "fake_score"],
        validate="one_to_one",
    )
    excluded = []
    estimates = {}
    for mode in sorted(enabled):
        ok = (
            rows.edges.notna()
            if mode == "A"
            else rows.active4
            if mode == "C"
            else rows.active2
        )
        rows[mode] = ok.groupby(rows.pair_id).transform("all")
        for z in rows[~rows[mode]].itertuples():
            reason = (
                "нет активности"
                if z.edges is None
                else "недостаточно длины или активности в центре"
            )
            excluded.append(
                [
                    mode,
                    z.file_id,
                    reason if not ok[z.Index] else "исключён второй файл пары",
                ]
            )
        estimates[mode] = int(rows[mode].sum() // 2)
    rows.drop(columns="audio_path").to_csv(out / "selected_manifest.csv", index=False)
    pd.DataFrame(excluded, columns=["experiment", "file_id", "reason"]).to_csv(
        out / "excluded_files.csv", index=False
    )
    n = int(rows.n_segments.sum())
    cost = n + sum(
        2 * estimates[k] * {"B": 8, "C": 3, "D": 4, "A": 0}[k] for k in enabled
    )
    if "A" in enabled:
        cost += n
    if enabled - {"A"}:
        cost += 2 * max(estimates[k] for k in enabled - {"A"})
    print(
        "Файлы",
        len(rows),
        "пар по экспериментам",
        estimates,
        "режимов с контролями",
        sum({"A": 1, "B": 10, "C": 4, "D": 7}[k] for k in enabled),
        "оценка числа окон без кэша",
        cost,
        "+ аудит. GPU T4, batch ≤ 2, WAV на /content.",
    )
    return rows


def baseline(data, out):
    delta = (data.repeat - data.fake_score).abs()
    flips = int(((data.repeat >= 0.5) != (data.fake_score >= 0.5)).sum())
    report = {
        "files": len(data),
        "max_abs": float(delta.max()),
        "mean_abs": float(delta.mean()),
        "flips": flips,
        "tolerance": TOL,
    }
    prev.dump(out / "baseline_check.json", report)
    print(report)
    if not np.isfinite(delta).all() or delta.max() > TOL or flips:
        raise ValueError(
            "Baseline не воспроизведён. Остановите опыт и проверьте окружение."
        )
    return report


class Study:
    def __init__(self, prepared, limit, seed, flags, commit):
        import torch

        self.run, f, self.c = prepared
        self.ready = False
        self.enabled = {k for k in NAMES if flags[k]}
        self.check = flags["check"]
        self.seed = seed
        self.scope = "full" if limit is None else "pilot"
        out = (
            self.run
            / "evaluations/mlaad_silence_duration_analysis"
            / self.scope
            / uuid4().hex
        )
        out.mkdir(parents=True)
        self.out = out
        print(out)
        identity = {
            "params": PARAMS,
            "checkpoint": self.c["checkpoint"],
            "encoder": self.c["encoder_sha256"],
            "preprocessing": self.c["preprocessing"],
            "seed": seed,
            "code": r.sha(Path(__file__)),
            "commit": commit,
            "versions": {
                k: r.version(k)
                for k in ["torch", "transformers", "numpy", "scipy", "soundfile"]
            },
            "device": torch.cuda.get_device_name(),
            "cuda": torch.version.cuda,
        }
        self.cache = (
            out.parent
            / "_cache"
            / hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        )
        prev.dump(
            out / "experiment_config.json",
            dict(
                **identity,
                limit=limit,
                flags=flags,
                source=prev.SOURCE,
                previous=PINS,
                scope=self.scope,
            ),
        )
        self.rows = plan(select(f, limit, seed), out, self.enabled)
        self.done = set()

    def cached(self, rows, name, fn):
        lookup = {str(row.audio_path): row for row in rows.itertuples()}

        def compute(path):
            z = lookup[str(path)]
            if r.sha(Path(path)) != z.sha256:
                raise ValueError("Изменён WAV")
            return fn(z, None if name == "baseline" else prev.waveform(path)[2])

        return prev.cached(rows, self.cache / name, compute)

    def verify(self, model):
        from . import arad_external as a

        self.ready = False
        if (
            r.sha(self.run / "best_model.pth") != r.BEST_SHA
            or model.encoder_sha256 != self.c["encoder_sha256"]
        ):
            raise ValueError("Сменился checkpoint")
        if any(p.requires_grad for p in model.parameters()):
            raise ValueError("Ожидается полностью замороженная модель")
        self.model = model.eval()
        if self.check:

            def repeat(z, x):
                scores = a.external.infer_file(
                    model,
                    Path(z.audio_path),
                    model.config,
                    next(model.parameters()).device,
                )
                return {"repeat": float(np.mean(scores))}

            data = self.cached(self.rows, "baseline", repeat)
        else:
            # Разрешаем только уже проверенные пакеты того же окружения.
            def missing(*args):
                raise ValueError("Сначала включите RUN_BASELINE_CHECK")

            data = self.cached(self.rows, "baseline", missing)
        baseline(data, self.out)
        data.to_csv(self.out / "baseline.csv", index=False)
        self.shared = {}
        if self.enabled - {"A"}:
            rows = self.rows[self.rows[list(self.enabled - {"A"})].any(axis=1)]
            if not rows.empty:
                if "D" in self.enabled:
                    z = rows.iloc[0]
                    neighbor = (
                        self.rows[self.rows.file_id != z.file_id]
                        .nlargest(1, "samples")
                        .iloc[0]
                    )
                    j = int(z.start2)
                    info = audit(
                        model,
                        prev.waveform(z.audio_path)[2][j : j + 2 * SR],
                        self.out,
                        prev.waveform(neighbor.audio_path)[2],
                    )
                    info.update(
                        neighbor_id=neighbor.file_id,
                        neighbor_valid=min(WINDOW, int(neighbor.samples)),
                        file_id=z.file_id,
                        start=j,
                        config_norm="Нет нормализации waveform до encoder",
                        batch_exceeds_tolerance=abs(info["batch"]["delta"]) > TOL,
                    )
                    prev.dump(self.out / "masking_audit.json", info)
                    print(info)

                def common(z, x):
                    j = int(z.start2)
                    return forward(model, windows(x[j : j + 2 * SR]), True)[0]

                shared = self.cached(rows, "two_seconds", common)
                self.shared = shared.set_index("file_id").to_dict("index")
        if not (self.out / "masking_audit.json").exists():
            prev.dump(
                self.out / "masking_audit.json",
                {"status": "D выключен или нет подходящих пар"},
            )
        self.ready = True

    def process(self, mode, z, x):
        if mode == "A":
            i, j = z.edges
            after = score(self.model, x[i:j]) if (i, j) != (0, len(x)) else z.fake_score
            return {
                "records": [
                    {
                        "mode": "A1",
                        "before": z.fake_score,
                        "after": after,
                        "seconds_before": len(x) / SR,
                        "seconds_after": (j - i) / SR,
                        "removed_seconds": (len(x) - j + i) / SR,
                        "removed_fraction": 1 - (j - i) / len(x),
                        "left": i,
                        "right": j,
                    }
                ]
            }
        j = int(z.start2)
        fragment = x[j : j + 2 * SR]
        shared = self.shared[z.file_id]
        ref = shared["score"]
        records = []
        if mode == "B":
            seed = self.seed + int(z.sha256[:8], 16)
            for label, ms, y in variants(fragment, seed):
                records.append(
                    {
                        "mode": label + str(ms),
                        "before": ref,
                        "after": score(self.model, y) if ms else ref,
                        "ms": ms,
                        "valid": len(y),
                        "padding": WINDOW - len(y),
                        "start": j,
                    }
                )
            records.insert(1, dict(records[0], mode="N0"))
        elif mode == "C":
            j = int(z.start4)
            ref4 = score(self.model, x[j : j + WINDOW])
            for n in range(1, 5):
                i = j + (4 - n) * SR // 2
                value = (
                    ref4
                    if n == 4
                    else ref
                    if n == 2
                    else score(self.model, x[i : i + n * SR])
                )
                records.append(
                    {
                        "mode": "C" + str(n),
                        "before": ref4,
                        "after": value,
                        "seconds": n,
                        "start": i,
                    }
                )
        elif mode == "D":
            normalized = (fragment - fragment.mean()) / np.sqrt(fragment.var() + 1e-7)
            for label, width in [
                ("D0", 4),
                ("D1", 4),
                ("D2", 2),
                ("D2_3", 3),
                ("D2_6", 6),
                ("D3", 4),
                ("D4", 4),
            ]:
                item = shared
                if width != 4 or label == "D4":
                    item = forward(
                        self.model,
                        windows(normalized if label == "D4" else fragment, width * SR),
                        True,
                    )[0]
                value, logit = (
                    (item["negative"], item["negative_logit"])
                    if label == "D3"
                    else (item["score"], item["logit"])
                )
                records.append(
                    {
                        "mode": label,
                        "before": ref,
                        "after": value,
                        "logit": logit,
                        "delta_logit": logit - shared["logit"],
                        "physical_seconds": width,
                        "valid": 2 * SR,
                        "padding": (width - 2) * SR,
                        "start": j,
                    }
                )
        return {"records": records}

    def experiment(self, mode):
        if mode not in self.enabled:
            return
        if not self.ready:
            raise ValueError("Сначала проверьте baseline")
        rows = self.rows[self.rows[mode]]
        if rows.empty:
            print(mode, "нет пригодных пар, см. excluded_files.csv")
            return
        data = self.cached(rows, mode, lambda z, x: self.process(mode, z, x))
        flat = data.explode("records").reset_index(drop=True)
        result = pd.concat(
            [flat.drop(columns="records"), pd.DataFrame(flat.records.tolist())], axis=1
        )
        result = result.merge(
            rows[
                [
                    "file_id",
                    "speaker_id",
                    "book",
                    "duration_group",
                    "duration_seconds",
                    "silence",
                ]
            ],
            on="file_id",
            validate="many_to_one",
        )
        result["delta"] = result.after - result.before
        result["flip"] = (result.after >= 0.5) != (result.before >= 0.5)
        result.to_csv(self.out / (NAMES[mode] + "_results.csv"), index=False)
        self.done.add(mode)
        print(mode, len(rows) // 2, "пар")

    def finish(self):
        from .arad_training import encoder_digest

        if not self.ready or any(
            self.rows[k].any() and k not in self.done for k in self.enabled
        ):
            raise ValueError("Завершите выбранные разделы")
        if (
            r.sha(self.run / "best_model.pth") != r.BEST_SHA
            or encoder_digest(self.model.encoder) != self.model.encoder_sha256
        ):
            raise ValueError("Веса изменились")
        if self.done:
            frames = [
                pd.read_csv(
                    self.out / (NAMES[k] + "_results.csv"),
                    converters={k: float for k in ["before", "after", "delta"]},
                )
                for k in sorted(self.done)
            ]
            summarize(pd.concat(frames, ignore_index=True), self.out, self.scope)
        else:
            (self.out / "summary.md").write_text(
                "Нет подходящих вариантов. См. baseline_check.json и excluded_files.csv.",
                encoding="utf8",
            )
        prev.seal(self.out)
        print(self.out)


def changes(d):
    before = d.before >= 0.5
    after = d.after >= 0.5
    y = d.true_label.astype(bool)
    delta = d.after - d.before
    return dict(
        files=len(d),
        mean_before=d.before.mean(),
        mean_after=d.after.mean(),
        mean_change=delta.mean(),
        median_change=delta.median(),
        mae=delta.abs().mean(),
        increased=(delta > 0).mean(),
        to_fake=int((~before & after).sum()),
        to_real=int((before & ~after).sum()),
        corrected=int(((y != before) & (y == after)).sum()),
        new_errors=int(((y == before) & (y != after)).sum()),
        **r.metrics(d.assign(fake_score=d.after)),
        **{"base_" + k: v for k, v in r.metrics(d.assign(fake_score=d.before)).items()},
    )


def compare(data):
    stats = []
    pairs = []
    groups = []
    if data.duplicated(["mode", "file_id"]).any():
        raise ValueError("Повтор прогноза")
    for _, family in data.groupby(data["mode"].str[0]):
        if (
            family.groupby("file_id")["mode"].nunique().min()
            != family["mode"].nunique()
            or family.groupby("file_id")[["before", "pair_id", "true_label"]]
            .nunique()
            .max()
            .max()
            != 1
        ):
            raise ValueError("Разный состав или baseline")
    for mode, d in data.groupby("mode", sort=False):
        if (
            d.duplicated(["pair_id", "true_label"]).any()
            or not d.groupby("pair_id").size().eq(2).all()
        ):
            raise ValueError("Неполная пара")
        p = d.pivot(index="pair_id", columns="true_label", values=["before", "after"])
        one = pd.DataFrame(
            {
                "mode": mode,
                "baseline_delta": p["before"][1] - p["before"][0],
                "delta_score": p["after"][1] - p["after"][0],
            }
        )
        pairs.append(one.reset_index())
        stats.append(
            dict(
                mode=mode,
                ranking=(one.delta_score > 0).mean(),
                base_ranking=(one.baseline_delta > 0).mean(),
                **changes(d),
            )
        )
        for key in ["true_label", "duration_group", "speaker_id", "book"]:
            for value, part in d.groupby(key):
                groups.append(dict(mode=mode, group=key, value=value, **changes(part)))
    return pd.DataFrame(stats).set_index("mode"), pd.concat(pairs), pd.DataFrame(groups)


def charts(data, stats, out):
    for family, d in data.groupby(data["mode"].str[0]):
        modes = d["mode"].unique()
        fig, (a, b) = plt.subplots(2, 1, figsize=(10, 7))
        for i, label in enumerate(["REAL", "RVC"]):
            sub = d[d.true_label == i]
            means = sub.groupby("mode").after.mean().reindex(modes)
            if family == "A":
                a.scatter(sub.before, sub.after, label=label, alpha=0.45, s=10)
                a.set(xlabel="Исходный FAKE-score", ylabel="После обрезки")
            else:
                a.plot(modes, means, "o-", label=label)
                a.set(
                    ylabel="Средний FAKE-score",
                    xlabel={
                        "B": "Добавлено нулей, мс",
                        "N": "Добавлено шума, мс",
                        "C": "Длительность, с",
                        "D": "Режим маскирования",
                    }[family],
                )
            b.boxplot(
                [sub.loc[sub["mode"] == mode, "delta"] for mode in modes],
                positions=np.arange(len(modes)) + 0.32 * (i - 0.5),
                widths=0.27,
                patch_artist=True,
                boxprops={"facecolor": f"C{i}"},
                medianprops={"color": "white"},
                showfliers=False,
            )
        if family in ("B", "N", "C"):
            a.set_xticks(range(len(modes)), [v[1:] for v in modes])
        if family == "A":
            a.axline((0, 0), slope=1, ls="--", color="gray")
        a.legend()
        b.set_xticks(range(len(modes)), modes)
        b.axhline(0, color="gray", ls="--")
        b.set_ylabel("Изменение FAKE-score")
        b.set_title("Медиана и квартили по классам, крайние точки скрыты")
        prev.savefig(fig, out / (family + "_scores.png"))
        if family == "C":
            fig, (a, b) = plt.subplots(2, 1, figsize=(8, 7))
            stats.loc[modes, ["fpr", "roc_auc"]].rename(
                columns={"fpr": "Ложные тревоги", "roc_auc": "ROC-AUC"}
            ).plot(ax=a, marker="o")
            a.set(xlabel="Длительность, с", ylabel="Доля", ylim=(0, 1))
            b.boxplot([d.loc[d["mode"] == mode, "after"] for mode in modes])
            b.set(xlabel="Длительность, с", ylabel="FAKE-score")
            prev.savefig(fig, out / "duration.png")
    fig, a = plt.subplots(figsize=(12, 5))
    stats[["base_ranking", "ranking"]].rename(
        columns={"base_ranking": "До", "ranking": "После"}
    ).plot.bar(ax=a)
    a.set(ylabel="Доля пар с оценкой RVC выше REAL", xlabel="Режим", ylim=(0, 1.1))
    prev.savefig(fig, out / "ranking.png")
    fig, axes = plt.subplots(
        (len(stats) + 3) // 4,
        4,
        figsize=(13, 3 * ((len(stats) + 3) // 4)),
        squeeze=False,
    )
    for ax in axes.flat:
        ax.axis("off")
    for ax, (mode, z) in zip(axes.flat, stats.iterrows()):
        ax.axis("on")
        matrix = np.array([[z.tn, z.fp], [z.fn, z.tp]])
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max() * 2)
        for pos in np.ndindex(2, 2):
            ax.text(*pos[::-1], int(matrix[pos]), ha="center")
        ax.set_xticks([0, 1], ["REAL", "RVC"])
        ax.set_yticks([0, 1], ["REAL", "RVC"])
        ax.set(title=mode, xlabel="Прогноз", ylabel="Факт")
    prev.savefig(fig, out / "confusion.png")


def summarize(data, out, scope):
    stats, pairs, groups = compare(data)
    data.to_csv(out / "file_predictions.csv", index=False)
    stats.to_csv(out / "comparison_metrics.csv")
    pairs.to_csv(out / "pair_analysis.csv", index=False)
    groups.to_csv(out / "groups.csv", index=False)
    charts(data, stats, out)
    lines = [
        "# №22 · "
        + (
            "Техническая подвыборка, не итог MLAAD"
            if scope == "pilot"
            else "Полный отбор, состав зависит от режима"
        ),
        "Порог 0,5 фиксирован. Сравнение с теми же файлами или фрагментами. Положительный класс RVC.",
        "|Режим|Пар|Δ REAL|Δ RVC|FPR до → после|ROC-AUC до → после|Ранжирование до → после|",
        "|---|---:|---:|---:|---|---|---|",
    ]
    for mode, z in stats.iterrows():
        means = data[data["mode"] == mode].groupby("true_label").delta.mean()
        lines.append(
            f"|{mode}|{int(z.files / 2)}|{means[0]:+.5f}|{means[1]:+.5f}|{z.base_fpr:.3f} → {z.fpr:.3f}|{z.base_roc_auc:.3f} → {z.roc_auc:.3f}|{z.base_ranking:.3f} → {z.ranking:.3f}|"
        )
    if "A1" in stats.index:
        a = data[(data["mode"] == "A1") & (data.true_label == 0)]
        short = a[a.duration_seconds < 4]
        lines.append(
            f"\nПосле A1 доля снижений среди REAL {(a.delta < 0).mean():.2%}. Изменилось {int(a.flip.sum())} решений REAL из {len(a)}."
        )
        if len(short):
            lines.append(
                f"На {len(short)} коротких REAL среднее Δ {short.delta.mean():+.5f}."
            )
    if "C1" in stats.index:
        lines.append(
            f"\nПри сокращении фрагмента с 4 до 1 с изменение FPR {stats.loc['C1', 'fpr'] - stats.loc['C4', 'fpr']:+.4f}, ROC-AUC {stats.loc['C1', 'roc_auc'] - stats.loc['C4', 'roc_auc']:+.4f}."
        )
    if "B0" in stats.index:
        for label, sub in data[data["mode"].str.startswith("B")].groupby("true_label"):
            wide = sub.pivot(index="file_id", columns="ms", values="after").sort_index(
                axis=1
            )
            diff = np.diff(wide.mean())
            trend = (
                "не убывает"
                if min(diff) >= 0
                else "не возрастает"
                if max(diff) <= 0
                else "немонотонно"
            )
            lines.append(
                f"\n{prev.LABELS[label]} · среднее по уровням тишины {trend}. Доля файлов с неубывающим score {np.all(np.diff(wide, axis=1) >= 0, axis=1).mean():.2%}."
            )
    if "D0" in stats.index:
        info = r.read(out / "masking_audit.json")
        ds = stats.loc[["D2", "D2_3", "D2_6"]]
        lines.append(
            f"\nПо всем пригодным фрагментам максимальное среднее |Δ| при смене ширины {ds.mae.max():.5g}. Число переходов в обоих направлениях по ширинам 2, 3 и 6 с: {(ds.to_fake + ds.to_real).astype(int).tolist()}."
        )
        lines.append(
            f"\nДля контрольного фрагмента маска и pooling сверены. Максимальный |Δ| при смене ширины {max(abs(v['delta']) for v in info['padding'].values()):.3g}, при смене соседа в batch {abs(info['batch']['delta']):.3g}. Допуск {TOL}. D1 совпадает с D0. D3 намеренно включает padding."
        )
    lines.append(
        "\nA1 меняет и границы окон. B меняет длину валидного префикса. C меняет содержание и padding. D сохраняет речь. Три чтеца, зависимые пары и разные исходные частоты ограничивают выводы. Изменение FPR не доказывает причину ошибок. Перед изменениями обучения проверьте наблюдения на других чтецах и независимой выборке разработки."
    )
    (out / "summary.md").write_text("\n".join(lines), encoding="utf8")
