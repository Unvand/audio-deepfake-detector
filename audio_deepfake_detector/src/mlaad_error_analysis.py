"""Диагностика фиксированной оценки №19. Импорты модели только в controls."""

import json
from pathlib import Path
from uuid import uuid4

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from tqdm.auto import tqdm
from . import rvc_analysis as r

SOURCE = "c27ca3ac8412434bba53aea45e91a6f3"
INDEX = "527627ea2a9f5d09cc469fc549b1d34c53cff2351b0d7b9864595fc7a37a9f70"
WARNING = "Порог не подбирался на независимой калибровочной выборке. Результаты изменения порога на MLAAD являются диагностическими и не могут рассматриваться как оценка обобщающей способности после настройки."
LABELS = ["REAL", "FAKE RVC"]


def load(folder):
    if r.sha(folder / "checksums.json") != INDEX:
        raise ValueError("Ожидался реестр №19 " + SOURCE)
    f, s, c = r.load_result(folder)
    if len(f) != 1842 or dict(zip(f.file_id, f.sha256)) != c["input_sha256"]:
        raise ValueError("Изменён состав MLAAD")
    return f, s, c


def tables(f):
    f = f.copy()
    keys = ["speaker_id", "book"]
    if (
        f[["file_id", "pair_id", "true_label", "fake_score", *keys]].isna().any().any()
        or f.file_id.duplicated().any()
    ):
        raise ValueError("Неполные данные или повтор файла")
    r.metrics(f)
    g = f.groupby("pair_id")
    if not (
        g.size().eq(2).all()
        and g.true_label.nunique().eq(2).all()
        and g[keys].nunique().eq(1).all().all()
    ):
        raise ValueError("Нарушено соответствие REAL/RVC")
    f["group"] = np.array(["TN", "FP", "FN", "TP"])[
        2 * f.true_label.astype(int) + (f.fake_score >= 0.5).astype(int)
    ]
    f["near"] = f.fake_score.between(0.45, 0.55)
    p = (
        f.pivot(index="pair_id", columns="true_label", values="fake_score")
        .rename(columns={0: "real", 1: "rvc"})
        .join(g[keys].first())
    )
    p["delta_score"] = p.rvc - p.real
    p["outcome"] = pd.Series(
        np.where(p.real >= 0.5, "FP", "TN"), index=p.index
    ) + pd.Series(np.where(p.rvc >= 0.5, "+TP", "+FN"), index=p.index)
    e = (
        f.groupby("group")
        .agg(
            count=("file_id", "size"),
            mean=("fake_score", "mean"),
            median=("fake_score", "median"),
            near=("near", "sum"),
        )
        .join(f.groupby("group").duration_seconds.describe().add_prefix("duration_"))
    )
    e["percent"] = 100 * e["count"] / len(f)
    t = dict(
        score_statistics=f.groupby("true_class").fake_score.describe(
            percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]
        ),
        error_analysis=e,
        pair_analysis=p,
        cases=f[
            [
                "file_id",
                "pair_id",
                "true_label",
                "fake_score",
                "group",
                "near",
                "duration_seconds",
                *keys,
            ]
        ],
        threshold_analysis=pd.DataFrame(
            [dict(threshold=x, **r.metrics(f, x)) for x in np.linspace(0, 1, 101)]
        ),
    )
    t["examples"] = pd.concat(
        [
            t["cases"].query("group=='FP'").nlargest(10, "fake_score"),
            t["cases"].query("group=='FN'").nsmallest(10, "fake_score"),
        ]
    )
    for key, name in zip(keys + ["duration_group"], ["speaker", "book", "duration"]):
        t[name + "_analysis"] = pd.DataFrame(
            [
                {
                    key: k,
                    "files": len(d),
                    "pairs": d.pair_id.nunique(),
                    "real": sum(d.true_label == 0),
                    "rvc": sum(d.true_label == 1),
                    **r.metrics(d),
                }
                for k, d in f.groupby(key, dropna=False)
            ]
        )
    t["book_reader"] = pd.crosstab(f.book, f.speaker_id)
    t["duration_by_book"] = (
        f[f.true_label == 0]
        .groupby(["book", "duration_group"])
        .fake_score.agg(files="size", fpr=lambda x: (x >= 0.5).mean())
        .reset_index()
    )
    return t


def savefig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=145, bbox_inches="tight")
    plt.close(fig)


def plots(f, t, out):
    fig, axes = plt.subplots(3, 2, figsize=(11, 10))
    h, k, b, v, c, e = axes.flat
    x = np.linspace(0, 1, 201)
    for i, label in enumerate(LABELS):
        a = f.loc[f.true_label == i, "fake_score"].to_numpy()
        h.hist(a, bins=x[::8], alpha=0.55, label=label)
        if np.ptp(a) > 0:
            k.plot(x, gaussian_kde(a)(x), label=label)
            v.violinplot(a, [i], orientation="horizontal")
        b.boxplot(a, positions=[i], orientation="horizontal")
        c.step(np.sort(a), np.arange(1, len(a) + 1) / len(a), label=label)
        e.hist(a[(a >= 0.5) != i], bins=x[::8], alpha=0.65, label=label)
    for ax, title in zip(
        axes.flat,
        [
            "Файлы",
            "Плотность KDE",
            "Квартили",
            "Форма распределения",
            "Накопленная доля",
            "Ошибки по истинному классу",
        ],
    ):
        ax.axvline(0.5, color="black", ls="--", label="Порог 0,5")
        ax.set(title=title, xlim=(0, 1), xlabel="FAKE-score")
        if ax in (b, v):
            ax.set_yticks([0, 1], LABELS)
        else:
            ax.legend(fontsize=8)
    savefig(fig, out / "scores.png")
    for key in ["speaker_id", "book", "duration_group"]:
        groups = list(f.groupby(key, dropna=False))
        fig, axes = plt.subplots(
            len(groups),
            2,
            squeeze=False,
            figsize=(10, 2.45 * len(groups)),
            width_ratios=[3, 1],
        )
        for (name, d), (a, m) in zip(groups, axes):
            for i, label in enumerate(LABELS):
                a.hist(
                    d.loc[d.true_label == i, "fake_score"],
                    bins=x[::10],
                    alpha=0.55,
                    label=label,
                )
            a.axvline(0.5, ls="--", color="black")
            a.set(title=str(name), xlabel="FAKE-score", ylabel="Файлы")
            a.legend(fontsize=8)
            z = r.metrics(d)
            matrix = np.array([[z["tn"], z["fp"]], [z["fn"], z["tp"]]])
            m.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max() * 1.8)
            for pos in np.ndindex(2, 2):
                m.text(*pos[::-1], matrix[pos], ha="center")
            m.set_xticks([0, 1], LABELS)
            m.set_yticks([0, 1], LABELS)
            m.set(xlabel="Прогноз", ylabel="Факт")
        savefig(fig, out / (key + ".png"))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    a, b, c, d = axes.flat
    p = t["pair_analysis"]
    a.scatter(p.real, p.rvc, s=6, alpha=0.5)
    a.plot([0, 1], [0, 1], "k--")
    a.axhline(0.5)
    a.axvline(0.5)
    a.set(xlabel="REAL score", ylabel="RVC score")
    b.hist(p.delta_score, 30)
    b.axvline(0, color="k")
    b.set(xlabel="Разность RVC − REAL", ylabel="Пары")
    for ax, key in [(c, "speaker_id"), (d, "book")]:
        groups = p.groupby(key).delta_score
        ax.boxplot([v for _, v in groups], orientation="horizontal")
        ax.set_yticks(range(1, len(groups) + 1), [str(k) for k, _ in groups])
        ax.axvline(0, color="k")
        ax.set_xlabel("Разность RVC − REAL")
    savefig(fig, out / "pairs.png")
    fig, ax = plt.subplots(figsize=(9, 4))
    t["threshold_analysis"].plot(
        x="threshold", y=["accuracy", "precision", "recall", "f1", "fpr", "fnr"], ax=ax
    )
    ax.axvline(0.5, color="black", ls="--", label="Порог 0,5")
    ax.set(xlabel="Диагностический порог", ylabel="Доля")
    ax.legend()
    savefig(fig, out / "threshold.png")


def dump(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )


def analyze(f, s, c, parent, commit, audio=False, controlled=False, limit=10):
    t = tables(f)
    out = parent / uuid4().hex
    out.mkdir(parents=True)
    for name, data in t.items():
        data.to_csv(
            out / (name + ".csv"), index=not isinstance(data.index, pd.RangeIndex)
        )
    dump(
        out / "analysis_config.json",
        dict(
            commit=commit,
            source=SOURCE,
            checksums=INDEX,
            checkpoint=c["checkpoint"],
            preprocessing=c.get("preprocessing"),
            source_commit=c.get("git_commit"),
            controls_config=dict(lowpass_hz=6500, order=8, rms=0.05, rate=16000),
            versions={
                name: r.version(name)
                for name in ("numpy", "pandas", "matplotlib", "scipy", "scikit-learn")
            },
            threshold=0.5,
            audio=audio,
            controlled=controlled,
            limit=limit,
            files=r.metrics(f),
            segments=r.metrics(s),
        ),
    )
    plots(f, t, out)
    p = t["pair_analysis"]
    d = p.delta_score
    z = r.metrics(f)
    a = t["speaker_analysis"]
    b = t["book_analysis"]
    text = f"""# MLAAD · №19 / {SOURCE}

При 0,5 на {len(f)} файлах FPR {z["fpr"]:.2%}, полнота RVC {z["recall"]:.2%}, F1 {z["f1"]:.4f}. В зоне 0,45–0,55 находятся {t["cases"].near.sum()} файлов, включая {sum(t["cases"].near & t["cases"].group.eq("FP"))} FP. Сегменты зависимы.

Из {len(p)} пар RVC выше в {(d > 0).sum()} ({(d > 0).mean():.2%}), ниже в {(d < 0).sum()}, равенство в {(d == 0).sum()}. Средняя разность {d.mean():.4f}, медиана {d.median():.4f}. Исходы при фиксированном пороге {p.outcome.value_counts().to_dict()}. Ранжирование не гарантирует двух правильных решений.

FPR по чтецам от {a.fpr.min():.2%} до {a.fpr.max():.2%}. Максимум по книгам у {b.loc[b.fpr.idxmax(), "book"]} ({b.fpr.max():.2%}). Каждая книга связана с одним чтецом, разделить эффекты нельзя. Трёх чтецов недостаточно для вывода о новых голосах. Независимость дикторов не подтверждена.

{WARNING}

Частота источника совпадает с классом. Проверить чувствительность к полосе и уровню, затем повторить на новых чтецах с одинаковым трактом записи и отдельной калибровкой. Изменения score не доказывают причину ошибок."""
    (out / "analysis_summary.md").write_text(text, encoding="utf8")
    return out


def seal(out):
    dump(
        out / "checksums.json",
        {
            p.name: r.sha(p)
            for p in out.iterdir()
            if p.is_file() and p.name != "checksums.json"
        },
    )


def local_audio(base, run, f, token):
    from . import mlaad_evaluation as me

    old, _, _ = r.load_result(
        run / "evaluations/external_rvc/d68e073455f4481290acea1b12ea65f9"
    )
    rows = me.restore(base, Path("/content/datasets/external_test_v2"), old, token)
    if rows.sha256.duplicated().any() or set(rows.sha256) != set(f.sha256):
        raise ValueError("Не совпали WAV и прогнозы")
    return f.merge(rows[["sha256", "audio_path"]], on="sha256", validate="one_to_one")


def waveform(path):
    import soundfile as sf
    from .ruasd_preparation import resample_mono

    x, sr = sf.read(path, dtype="float32")
    return x, sr, resample_mono(x, sr, 16000)


def features(path):
    from scipy.signal import welch

    raw, sr, x = waveform(path)
    hz, p = welch(x.astype(float), 16000, nperseg=512, noverlap=256, detrend=False)
    p = p / max(p.sum(), 1e-30)
    return dict(
        rate=sr,
        seconds=len(raw) / sr,
        rms=float(np.sqrt(np.mean(raw**2))),
        silence=float(np.mean(abs(raw) < 0.001)),
        peak=float(max(abs(raw))),
        clipping=float(np.mean(abs(raw) >= 0.999)),
        centroid=float(hz @ p),
        rolloff=float(hz[min(np.searchsorted(p.cumsum(), 0.85), len(hz) - 1)])
        if p.any()
        else 0.0,
        flatness=float(np.exp(np.log(p + 1e-20).mean()) / (p.mean() + 1e-20))
        if p.any()
        else 0.0,
        **{
            f"band_{i}k": float(
                p[(hz >= i * 1000) & (hz < (i + 2) * 1000 + (i == 6))].sum()
            )
            for i in range(0, 8, 2)
        },
    )


def cached(rows, folder, compute):
    """Завершённые пакеты адресуются по SHA, включая состав входов."""
    import hashlib

    folder.mkdir(exist_ok=True, parents=True)
    records = []
    for i in tqdm(range(0, len(rows), 32)):
        chunk = rows.iloc[i : i + 32]
        key = hashlib.sha256("".join(chunk.sha256).encode()).hexdigest()
        data = None
        for path in folder.glob(key + "-*.json"):
            if r.sha(path) == path.stem.split("-")[1]:
                data = r.read(path)
                break
        if data is None:
            data = [
                dict(file_id=x.file_id, **compute(x.audio_path))
                for x in chunk.itertuples()
            ]
            tmp = folder / (uuid4().hex + ".part")
            dump(tmp, data)
            tmp.rename(folder / (key + "-" + r.sha(tmp) + ".json"))
        if [x["file_id"] for x in data] != chunk.file_id.tolist():
            raise ValueError("Повреждён кэш")
        records.extend(data)
    return rows[["file_id", "true_label", "pair_id", "fake_score"]].merge(
        pd.DataFrame(records), validate="one_to_one"
    )


def acoustics(rows, out, commit):
    data = cached(rows, out.parent / "_cache" / commit / "audio", features)
    data.to_csv(out / "audio_features.csv", index=False)
    fig, axes = plt.subplots(5, 3, figsize=(13, 14))
    axes.flat[-1].remove()
    axes.flat[-2].remove()
    for ax, key in zip(axes.flat, data.columns[4:]):
        ax.boxplot([data.loc[data.true_label == i, key] for i in range(2)])
        ax.set_xticks([1, 2], LABELS)
        ax.set_title(key)
    savefig(fig, out / "audio.png")
    stats = data.groupby("true_label")[list(data.columns[4:]) + ["fake_score"]].corr(
        method="spearman"
    )[["fake_score"]]
    stats.to_csv(out / "audio_correlations.csv")
    return stats


def transform(x, mode):
    from scipy.signal import butter, sosfiltfilt

    if mode in ("A", "C"):
        x = sosfiltfilt(butter(8, 6500, fs=16000, output="sos"), x)
    if mode in ("B", "C"):
        x = x * (0.05 / max(float(np.sqrt(np.mean(x**2))), 1e-9))
    return x.astype("float32")


def controls(rows, run, out, limit, commit):
    import torch
    import soundfile as sf
    from tempfile import TemporaryDirectory
    from transformers import Wav2Vec2Model
    from . import arad_external as a

    if not torch.cuda.is_available():
        raise RuntimeError("Выберите GPU")
    ids = sorted(rows.pair_id.unique())
    if limit is not None and not 1 <= limit <= len(ids):
        raise ValueError("Неверное число пар")
    subset = rows[rows.pair_id.isin(ids[:limit])].sort_values("file_id")
    state, cfg = a.checkpoint(run)
    device = torch.device("cuda")
    encoder = Wav2Vec2Model.from_pretrained(
        cfg.model_id, revision=state["identity"]["model_revision"]
    )
    model = a.restore(encoder, state, cfg, device).eval()
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "control.wav"

        def compute(src):
            _, _, x = waveform(src)
            scores = {}
            for mode in ["repeat", "A", "B", "C"]:
                sf.write(path, transform(x, mode), 16000, subtype="FLOAT")
                scores[mode] = float(
                    np.mean(a.external.infer_file(model, path, cfg, device))
                )
            return scores

        data = cached(subset, out.parent / "_cache" / commit / r.BEST_SHA, compute)
    if (
        r.sha(run / "best_model.pth") != r.BEST_SHA
        or a.arad.encoder_digest(model.encoder) != model.encoder_sha256
    ):
        raise ValueError("Изменились веса")
    stats = []
    for k in ["fake_score", "repeat", "A", "B", "C"]:
        data["delta_" + k] = data[k] - data.fake_score
        stats.append(
            dict(
                mode=k,
                pairs=len(data) // 2,
                scope="полный" if len(data) == len(rows) else "подвыборка",
                **r.metrics(data.assign(fake_score=data[k])),
            )
        )
    data.to_csv(out / "controlled_inference_results.csv", index=False)
    table = pd.DataFrame(stats)
    table.to_csv(out / "control_metrics.csv", index=False)
    print("Максимальное расхождение повтора и №19", data.delta_repeat.abs().max())
    return table
