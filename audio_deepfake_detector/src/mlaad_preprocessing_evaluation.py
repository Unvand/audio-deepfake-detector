"""№23. Диагностическое сравнение на одних и тех же файлах MLAAD."""

import hashlib
import json
from pathlib import Path
from uuid import uuid4

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve

from . import mlaad_silence_duration_analysis as m
from . import rvc_analysis as r

FULL = "b83f1c1eee7f4fa6bf65ca55221d157e"
INDEX = "4ac44a8fd49ef458c8ed08f17c5d1ee4be3ea644a1a978510a95ae61d6d1db03"
W = m.WINDOW
BASE = "Baseline"


def saved(folder, f, c):
    path = folder / "mlaad_silence_duration_analysis/full" / FULL
    if r.sha(path / "checksums.json") != INDEX:
        raise ValueError("Требуется полный №22")
    for name, h in r.read(path / "checksums.json").items():
        if r.sha(path / name) != h:
            raise ValueError("Ошибка SHA-256 " + name)
    cfg = r.read(path / "experiment_config.json")
    if (
        cfg["source"] != m.prev.SOURCE
        or cfg["scope"] != "full"
        or cfg["checkpoint"] != c["checkpoint"]
        or cfg["encoder"] != c["encoder_sha256"]
        or cfg["preprocessing"] != c["preprocessing"]
        or cfg["code"] != r.sha(Path(m.__file__))
    ):
        raise ValueError("Изменились настройки №22")
    manifest = pd.read_csv(path / "selected_manifest.csv")
    trim = pd.read_csv(path / "silence_trim_results.csv")
    for d, cols in [
        (manifest, ["sha256", "pair_id", "true_label", "fake_score", "n_segments"]),
        (trim, ["pair_id", "true_label", "fake_score"]),
    ]:
        pd.testing.assert_frame_equal(
            d.set_index("file_id")[cols].sort_index(),
            f.set_index("file_id")[cols].sort_index(),
            rtol=0,
            atol=1e-14,
        )
    f = f.merge(manifest[["file_id", "samples"]], validate="one_to_one").merge(
        trim[["file_id", "left", "right", "after"]].rename(columns={"after": "a1"}),
        validate="one_to_one",
    )
    if not (
        (f.left >= 0)
        & (f.right <= f.samples)
        & (f.left < f.right)
        & (f.n_segments == (f.samples + W - 1) // W)
    ).all():
        raise ValueError("Длины №22")
    seg = pd.read_csv(
        folder / "external_rvc_v2" / m.prev.SOURCE / "segment_predictions.csv"
    ).sort_values("segment_index")
    f["original"] = f.file_id.map(seg.groupby("file_id").fake_score.agg(list))
    return f


def prepare(base, token, restore):
    run, f, c = m.prepare(base, token, restore)
    return run, saved(run / "evaluations", f, c), c


def standard_windows(x):
    """D4 из №22 по каждому валидному интервалу, затем дополнение."""
    parts = []
    for i in range(0, len(x), W):
        valid = x[i : i + W]
        y = (valid - valid.mean()) / np.sqrt(valid.var() + 1e-7)
        parts.append((np.pad(y, (0, W - len(y))), np.arange(W) < len(y)))
    return parts


def predict(model, z, mode):
    path = Path(z.audio_path)
    if r.sha(path) != z.sha256:
        raise ValueError("Аудио изменилось")
    x = m.prev.waveform(path)[2]
    if len(x) != z.samples or m.activity(x) != (z.left, z.right):
        raise ValueError("Границы расходятся с №22")
    if "A1" in mode:
        x = x[z.left : z.right]
    parts = standard_windows(x) if "D4" in mode else m.windows(x)
    return [
        v for i in range(0, len(parts), 2) for v in m.forward(model, parts[i : i + 2])
    ]


def tails(rows, out):
    records = []
    for z in rows.itertuples():
        last = (z.samples - 1) % W + 1
        scores = z.original
        if len(scores) != z.n_segments or not np.isclose(
            np.mean(scores), z.fake_score, atol=1e-14, rtol=0
        ):
            raise ValueError("Окна №19")
        drop = last < 400 and len(scores) > 1
        after = float(np.mean(scores[:-1])) if drop else z.fake_score
        records.append(
            [
                z.file_id,
                z.true_label,
                len(scores),
                last,
                last < 400,
                drop,
                z.fake_score,
                after,
                after - z.fake_score,
                (after >= 0.5) != (z.fake_score >= 0.5),
            ]
        )
    t = pd.DataFrame(
        records,
        columns=[
            "file_id",
            "true_label",
            "segments",
            "last_valid",
            "short",
            "removed",
            "before",
            "after",
            "delta",
            "flip",
        ],
    )
    t.to_csv(out / "short_tail_analysis.csv", index=False)
    info = {
        "files": int(t.short.sum()),
        "short_windows": int(t.short.sum()),
        "segments": int(t.segments.sum()),
        "fraction": float(t.short.sum() / t.segments.sum()),
        "by_class": t.groupby("true_label").short.sum().astype(int).to_dict(),
        "flips": int(t.flip.sum()),
        "max_change": float(t.delta.abs().max()),
    }
    m.prev.dump(out / "short_tail_summary.json", info)
    return info


class Evaluation:
    def __init__(self, prepared, limit, seed, flags, commit):
        import torch

        self.run, f, self.c = prepared
        self.rows = m.select(f, limit, seed).reset_index(drop=True)
        self.flags = flags
        self.scope = "pilot" if limit is not None else "full"
        self.out = (
            self.run
            / "evaluations/mlaad_preprocessing_evaluation"
            / self.scope
            / uuid4().hex
        )
        self.out.mkdir(parents=True)
        self.modes = [BASE, "A1"] + [k for k in ("D4", "A1_D4") if flags[k]]
        self.saved = {BASE: flags["reuse"], "A1": flags["trim"]}
        self.results = {}
        self.ready = False
        key = {
            "commit": commit,
            "code": r.sha(Path(__file__)),
            "checkpoint": self.c["checkpoint"],
            "revision": self.c["model_revision"],
            "encoder": self.c["encoder_sha256"],
            "params": m.PARAMS,
            "preprocessing": self.c["preprocessing"],
            "epsilon": 1e-7,
            "device": torch.cuda.get_device_name(),
            "cuda": torch.version.cuda,
            "versions": {
                k: r.version(k)
                for k in ("torch", "transformers", "scipy", "numpy", "soundfile")
            },
            "source": INDEX,
        }
        self.cache = (
            self.out.parent
            / "_cache"
            / hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
        )
        m.prev.dump(
            self.out / "experiment_config.json",
            dict(**key, seed=seed, limit=limit, flags=flags, scope=self.scope),
        )
        m.prev.dump(
            self.out / "source_checksums.json",
            {
                m.prev.SOURCE: m.prev.INDEX,
                FULL: INDEX,
                **{k: v[0] for k, v in m.PINS.items()},
            },
        )
        self.rows.drop(columns=["audio_path", "original"]).to_csv(
            self.out / "selected_manifest.csv", index=False
        )
        pd.DataFrame(columns=["file_id", "reason"]).to_csv(
            self.out / "excluded_files.csv", index=False
        )
        self.check = m.select(self.rows, min(10, len(self.rows) // 2), seed)
        counts = {}
        for mode in self.modes:
            size = self.lengths(mode)
            if mode == "A1_D4" and flags["D4"]:
                size = size[size != self.rows.samples]
            if not self.saved.get(mode):
                counts[mode] = [
                    int(((size + W - 1) // W).sum()),
                    int(((size + 2 * W - 1) // (2 * W)).sum()),
                ]
        print(
            self.out,
            len(self.rows),
            "файлов, пар",
            len(self.rows) // 2,
            "исходных окон",
            self.rows.n_segments.sum(),
            "готовые",
            self.saved,
            "новых режимов",
            len(counts),
            "[окна, вызовы до кэша]",
            counts,
            "контрольных файлов",
            len(self.check) if flags["check"] else 0,
            "окон контроля",
            int(self.check.n_segments.sum()) if flags["check"] else 0,
        )

    def lengths(self, mode):
        return self.rows.right - self.rows.left if "A1" in mode else self.rows.samples

    def verify(self, model):
        from .arad_training import encoder_digest

        self.ready = False
        if (
            r.sha(self.run / "best_model.pth") != r.BEST_SHA
            or encoder_digest(model.encoder) != self.c["encoder_sha256"]
            or any(p.requires_grad for p in model.parameters())
        ):
            raise ValueError("Проверьте веса")
        self.model = model.eval()
        self.probe = {}
        if self.flags["check"]:
            self.probe = {
                z.file_id: predict(model, z, BASE) for z in self.check.itertuples()
            }
            m.baseline(
                self.check.assign(
                    repeat=[np.mean(self.probe[k]) for k in self.check.file_id]
                ),
                self.out,
            )
        else:
            m.prev.dump(
                self.out / "baseline_check.json", {"status": "отключено пользователем"}
            )
        self.ready = True
        for mode in (BASE, "A1"):
            self.infer(mode)

    def infer(self, mode):
        if mode not in self.modes:
            return
        if not self.ready:
            raise ValueError("Сначала раздел 4")
        if self.saved.get(mode):
            self.results[mode] = self.rows.original.tolist() if mode == BASE else None
            return
        by_path = {str(z.audio_path): z for z in self.rows.itertuples()}

        def compute(path):
            z = by_path[str(path)]
            if mode == BASE and z.file_id in self.probe:
                values = self.probe[z.file_id]
            elif (
                mode == "A1_D4"
                and "D4" in self.results
                and z.samples == z.right - z.left
            ):
                values = self.results["D4"][z.Index]
            else:
                values = predict(self.model, z, mode)
            return {"values": values}

        cached = m.prev.cached(self.rows, self.cache / mode, compute)
        self.results[mode] = cached["values"].tolist()

    def tail(self):
        if self.flags["tail"]:
            print(tails(self.rows, self.out))

    def finish(self):
        from .arad_training import encoder_digest

        if not self.ready or set(self.modes) != set(self.results):
            raise ValueError("Выполните включённые разделы")
        if self.flags["tail"] and not (self.out / "short_tail_summary.json").exists():
            self.tail()
        if (
            r.sha(self.run / "best_model.pth") != r.BEST_SHA
            or encoder_digest(self.model.encoder) != self.c["encoder_sha256"]
        ):
            raise ValueError("Изменились веса")
        f = self.rows.copy()
        segments = []
        for mode, values in self.results.items():
            n = self.lengths(mode)
            f[mode + "_segments"] = (n + W - 1) // W
            if values is None:
                f[mode] = f.a1
                continue
            if not np.array_equal(list(map(len, values)), f[mode + "_segments"]):
                raise ValueError("Неполные сегменты")
            f[mode] = (
                f.fake_score
                if mode == BASE and self.saved[BASE]
                else [np.mean(v) for v in values]
            )
            for z, v, length in zip(f.itertuples(), values, n):
                for i, score in enumerate(v):
                    segments.append(
                        [
                            z.file_id,
                            z.pair_id,
                            z.true_label,
                            mode,
                            i,
                            min(W, length - i * W),
                            score,
                        ]
                    )
        pd.DataFrame(
            segments,
            columns=[
                "file_id",
                "pair_id",
                "true_label",
                "mode",
                "segment_index",
                "valid_samples",
                "fake_score",
            ],
        ).to_csv(self.out / "segment_predictions.csv", index=False)
        report(
            f.drop(columns=["audio_path", "original"]), self.modes, self.out, self.scope
        )
        m.prev.seal(self.out)
        print(self.out)


def metrics(d, mode):
    x = d[mode]
    y = d.true_label
    old = d[BASE] >= 0.5
    new = x >= 0.5
    z = r.metrics(d.assign(fake_score=x))
    return dict(
        mode=mode,
        files=len(d),
        **z,
        specificity=None if z["fpr"] is None else 1 - z["fpr"],
        corrected_fp=int(((y == 0) & old & ~new).sum()),
        new_fp=int(((y == 0) & ~old & new).sum()),
        corrected_fn=int(((y == 1) & ~old & new).sum()),
        new_fn=int(((y == 1) & old & ~new).sum()),
        mean_shift=x.mean() - d[BASE].mean(),
        median_shift=x.median() - d[BASE].median(),
        median_delta=(x - d[BASE]).median(),
    )


def curves(f, mode):
    y = f.true_label
    x = f[mode]
    fp, tp, _ = roc_curve(y, x, drop_intermediate=False)
    precision, recall, _ = precision_recall_curve(y, x)
    fixed = {f"tpr_at_fpr_{i}": tp[fp <= i / 100].max() for i in [1, 5, 10, 20]}
    fixed.update({f"fpr_at_tpr_{i}": fp[tp >= i / 100].min() for i in [80, 90, 95]})
    return (
        pd.DataFrame({"mode": mode, "fpr": fp, "tpr": tp}),
        pd.DataFrame({"mode": mode, "precision": precision, "recall": recall}),
        fixed,
    )


def plot(f, stats, roc, pr, durations, out):
    def save(fig, name):
        m.prev.savefig(fig, out / (name + ".png"))

    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    for ax, cols in zip(
        axes,
        [
            {
                "accuracy": "Точность (Accuracy)",
                "precision": "Точность FAKE",
                "recall": "Полнота",
                "f1": "F1",
            },
            {"fpr": "Ложные тревоги", "fnr": "Пропуски"},
        ],
    ):
        stats[list(cols)].rename(columns=cols).plot.bar(ax=ax, rot=0)
        ax.set(xlabel="", ylabel="Доля", ylim=(0, 1.18))
        ax.legend(ncol=4, fontsize=9)
    save(fig, "metrics")
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5))
    for mode in stats.index:
        x = roc[roc["mode"] == mode]
        y = pr[pr["mode"] == mode]
        a.step(x.fpr, x.tpr, label=mode, where="post")
        b.step(y.recall, y.precision, label=mode, where="pre")
    a.set(xlabel="Доля ложных тревог", ylabel="Полнота", title="ROC")
    b.set(xlabel="Полнота", ylabel="Точность FAKE", title="Precision–Recall")
    for ax in a, b:
        ax.legend()
    save(fig, "curves")
    fig, axes = plt.subplots(len(stats), 3, figsize=(13, 3 * len(stats)), squeeze=False)
    for (mode, z), (a, b, c) in zip(stats.iterrows(), axes):
        for label, g in f.groupby("true_label"):
            name = ["REAL", "RVC"][label]
            a.hist(g[mode], bins=np.linspace(0, 1, 51), label=name, alpha=0.6)
            if mode != BASE:
                b.hist(
                    g[mode] - g[BASE],
                    bins=np.linspace(-1, 1, 101),
                    label=name,
                    alpha=0.6,
                )
        a.axvline(0.5, ls="--", color="k")
        a.set(xlabel="FAKE-score", ylabel="Файлы", title=mode)
        a.legend()
        if mode == BASE:
            b.axis("off")
        else:
            b.set(xlabel="Изменение к исходному режиму", ylabel="Файлы", title=mode)
        matrix = np.array([[z.tn, z.fp], [z.fn, z.tp]])
        c.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max() * 2)
        for pos in np.ndindex(2, 2):
            c.text(*pos[::-1], int(matrix[pos]), ha="center")
        c.set_xticks([0, 1], ["REAL", "RVC"])
        c.set_yticks([0, 1], ["REAL", "RVC"])
        c.set(title=mode, xlabel="Прогноз", ylabel="Факт")
    save(fig, "scores_confusion")
    fig, axes = plt.subplots(3, 1, figsize=(10, 11))
    stats.ranking.plot.bar(ax=axes[0], rot=0, ylabel="Доля пар RVC > REAL", ylim=(0, 1))
    durations.pivot(index="mode", columns="original_duration", values="fpr").reindex(
        stats.index
    ).plot.bar(ax=axes[1], rot=0, ylabel="Доля ложных тревог")
    axes[1].legend(title="Длительность оригинала", ncol=3)
    stats[["corrected_fp", "new_fp", "corrected_fn", "new_fn"]].rename(
        columns={
            "corrected_fp": "Исправлено FP",
            "new_fp": "Новые FP",
            "corrected_fn": "Исправлено FN",
            "new_fn": "Новые FN",
        }
    ).plot.bar(ax=axes[2], rot=0, ylabel="Файлы")
    for ax in axes:
        ax.set_xlabel("")
    save(fig, "pairs_duration_errors")


def report(f, modes, out, scope):
    if (
        f.file_id.duplicated().any()
        or f.duplicated(["pair_id", "true_label"]).any()
        or not f.groupby("pair_id").size().eq(2).all()
    ):
        raise ValueError("Состав пар")
    f["original_duration"] = f.pair_id.map(
        f[f.true_label == 0].set_index("pair_id").duration_group
    )
    f["silence_bin"] = pd.cut(f.silence, [-1, 0.01, 0.05, 0.1, 0.2, 0.5, 1])
    f["score_bin"] = pd.cut(f[BASE], [-1, 0.25, 0.45, 0.5, 0.55, 0.75, 1])
    stats = []
    pair = []
    roc = []
    pr = []
    points = []
    y = f.true_label
    for mode in modes:
        z = metrics(f, mode)
        f[mode + "_score"] = f[mode]
        f[mode + "_prediction"] = (f[mode] >= 0.5).astype(int)
        error = f[mode + "_prediction"] != y
        f[mode + "_error"] = error
        f[mode + "_delta"] = f[mode] - f[BASE]
        f[mode + "_fixed"] = f.Baseline_error & ~error
        f[mode + "_new_fp"] = ~f.Baseline_error & error & (y == 0)
        f[mode + "_new_fn"] = ~f.Baseline_error & error & (y == 1)
        p = f.pivot(index="pair_id", columns="true_label", values=mode)
        diff = p[1] - p[0]
        both = (p[0] < 0.5) & (p[1] >= 0.5)
        pair.append(
            pd.DataFrame(
                {"mode": mode, "delta_score": diff, "both_correct": both}
            ).reset_index()
        )
        z.update(
            ranking=(diff > 0).mean(),
            negative=(diff < 0).mean(),
            ties=int((diff == 0).sum()),
            pair_mean=diff.mean(),
            pair_median=diff.median(),
            both_correct=int(both.sum()),
            pr_auc_ap=average_precision_score(y, f[mode]),
        )
        stats.append(z)
        a, b, pt = curves(f, mode)
        roc.append(a)
        pr.append(b)
        points.append(dict(mode=mode, **pt))
    if "D4" in modes:
        f["both_fixed"] = f.A1_fixed & f.D4_fixed
        f["only_trim"] = f.A1_fixed & ~f.D4_fixed
        f["only_standard"] = ~f.A1_fixed & f.D4_fixed
    stats = pd.DataFrame(stats).set_index("mode")
    roc = pd.concat(roc)
    pr = pd.concat(pr)
    stats.to_csv(out / "comparison_metrics.csv")
    f.to_csv(out / "file_predictions.csv", index=False)
    f[
        ["file_id", "pair_id", "true_label"]
        + [
            k
            for k in f
            if k.endswith(("_error", "_fixed", "_new_fp", "_new_fn"))
            or k.startswith("only_")
        ]
    ].to_csv(out / "error_transitions.csv", index=False)
    pd.concat(pair).to_csv(out / "pair_analysis.csv", index=False)
    roc.to_csv(out / "roc_analysis.csv", index=False)
    pr.to_csv(out / "pr_analysis.csv", index=False)
    pd.DataFrame(points).to_csv(out / "fixed_operating_points.csv", index=False)
    f.groupby("true_label")[modes].describe().to_csv(out / "score_statistics.csv")
    groups = {}
    for key, name in zip(
        [
            "original_duration",
            "speaker_id",
            "book",
            "silence_bin",
            "n_segments",
            "score_bin",
        ],
        ["duration", "speaker", "book", "silence", "segment_count", "baseline_score"],
    ):
        table = pd.DataFrame(
            [
                {key: k, **metrics(d, mode)}
                for k, d in f.groupby(key, observed=True)
                for mode in modes
            ]
        )
        table.to_csv(out / (name + "_analysis.csv"), index=False)
        groups[name] = table
    plot(f, stats, roc, pr, groups["duration"], out)
    lines = [
        "# №23 · "
        + (
            "Пилот, не итоговая оценка"
            if scope == "pilot"
            else "Полные файлы MLAAD, диагностический запуск"
        ),
        "Порог 0,5. PR-AUC рассчитана как Average Precision. Точки ROC эмпирические, без интерполяции. Парное ранжирование и Accuracy различаются.",
    ]
    for mode, z in stats.iterrows():
        lines.append(
            f"**{mode}**. FPR {z.fpr:.2%}, полнота {z.recall:.2%}, F1 {z.f1:.4f}, Accuracy {z.accuracy:.4f}, ROC-AUC {z.roc_auc:.4f}, EER {z.eer:.4f}, парное ранжирование {z.ranking:.2%}, средний сдвиг {z.mean_shift:+.5f}."
        )
        if mode != BASE:
            for other in (
                [BASE, "A1", "D4"] if mode == "A1_D4" and "D4" in modes else [BASE]
            ):
                b = stats.loc[other]
                lines.append(
                    f"К {other} изменение FP {z.fp - b.fp:+.0f}, FN {z.fn - b.fn:+.0f}, AUC {z.roc_auc - b.roc_auc:+.4f}, F1 {z.f1 - b.f1:+.4f}."
                )
                if z.fpr < b.fpr and z.recall < b.recall:
                    lines.append(
                        "Снижение ложных тревог сопровождается потерей полноты."
                    )
            for key in ["duration", "speaker"]:
                t = groups[key]
                wide = t.pivot(index=t.columns[0], columns="mode", values="fpr")
                lines.append(
                    f"FPR ниже исходной в {(wide[mode] < wide[BASE]).sum()} из {len(wide)} групп ({key})."
                )
    if "D4" in modes:
        lines.append(
            f"Вместе A1 и D4 по отдельности исправили одни и те же {int(f.both_fixed.sum())} ошибок. Только A1 — {int(f.only_trim.sum())}, только D4 — {int(f.only_standard.sum())}."
        )
        if "A1_D4" in modes:
            lines.append(
                f"Последовательная обработка исправила {int(f.A1_D4_fixed.sum())} исходных ошибок."
            )
    tail = out / "short_tail_summary.json"
    if tail.exists():
        v = r.read(tail)
        lines.append(
            f"Коротких окон {v['short_windows']} из {v['segments']}. Смен решений при исключении {v['flips']}, максимум |Δ| {v['max_change']:.6f}."
        )
    lines.append(
        "Сдвиг score сравнивайте с ROC-AUC и парным порядком. На отдельной выборке разработки проверьте устойчивость компромисса FP и FN. Три чтеца, связанные пары и многократное использование MLAAD исключают вывод о независимом улучшении."
    )
    (out / "summary.md").write_text("\n\n".join(lines), encoding="utf8")
