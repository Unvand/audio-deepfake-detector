"""Проверка двух каталогов отчётов №26 без аудио и повторного инференса."""

import hashlib
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

DOCS = Path(__file__).resolve().parents[1] / "docs"
ROOTS = {
    "mlaad": "cf2bfc11208fc3d9580986ed547bcb4467087dae78ae1e262c320f3f7cb7580f",
    "private": "361967bbfe56b8837c1a73c554958d83fb47a16408236dcdb1d1686349ccb8c5",
}


REGISTERS = {
    "mlaad": "2aef69234b6d9825bb7300585556f983a562faa8d1d5b30bb99c2fc770ef533e",
    "private": "1d8a1b17a6c15514bcf11b69a1b51e7b56e8d29b96541ad3cb3770b2cfe2f7ba",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def key(obj):
    return digest(json.dumps(obj, sort_keys=True).encode())


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def measure(f, name):
    y = f.true_label
    s = f[name]
    require(s.between(0, 1).all(), name)
    tn, fp, fn, tp = confusion_matrix(y, s >= 0.5, labels=[0, 1]).ravel()
    x, t, _ = roc_curve(y, s)
    i = np.argmin(abs(x - (1 - t)))
    p = f.pivot(index="pair_id", columns="true_label", values=name)
    require(not p.isna().any().any() and len(p) * 2 == len(f), "Пары")
    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": (tp + tn) / len(f),
        "balanced_accuracy": (tp / (tp + fn) + tn / (tn + fp)) / 2,
        "precision": tp / (tp + fp) if tp + fp else np.nan,
        "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "fpr": fp / (fp + tn),
        "fnr": fn / (fn + tp),
        "roc_auc": roc_auc_score(y, s),
        "eer": (x[i] + 1 - t[i]) / 2,
        "pairs": len(p),
        "pair_rank": (p[1] > p[0]).mean(),
        "ties": (p[1] == p[0]).sum(),
    }


def audit(root, source):
    register = (root / "checksums.json").read_bytes()
    require(digest(register) == REGISTERS[source], "Изменён реестр SHA-256")
    checks = json.loads(register)
    require(
        set(checks)
        == {
            "summary.md",
            "config.json",
            "scores.png",
            "confusion.png",
            "errors.csv",
            "comparison.csv",
            "segment_predictions.csv",
            "file_predictions.csv",
        },
        "Состав",
    )
    for n, h in checks.items():
        require(digest((root / n).read_bytes()) == h, n)
    cfg = json.loads((root / "config.json").read_bytes())
    require(
        key({k: v for k, v in cfg.items() if k not in ("modes", "references")})
        == ROOTS[source]
        and cfg["modes"] == ["Baseline", "A1"],
        "Конфигурация",
    )

    def read(n):
        return pd.read_csv(
            root / (n + ".csv"),
            float_precision="round_trip",
            dtype={"pair_id": str, "file_id": str},
        )

    f = read("file_predictions")
    s = read("segment_predictions")
    require(
        key(f.iloc[:, :4].values.tolist()) == cfg["inputs"]
        and f.sha256.is_unique
        and f.file_id.is_unique
        and len(f) == (1842 if source == "mlaad" else 8),
        "Входы",
    )
    require(
        set(s["mode"]) == set(cfg["modes"]) and s.fake_score.between(0, 1).all(),
        "Сегменты",
    )
    errors = []
    for mode in cfg["modes"]:
        a = s[s["mode"] == mode]
        g = a.groupby("file_id")
        require(
            set(a.file_id) == set(f.file_id)
            and a.segment.eq(g.cumcount()).all()
            and g[["left", "right", "short_tail"]].nunique().eq(1).all().all(),
            "Нумерация",
        )
        b = g.first().loc[f.file_id]
        n = b.right - b.left
        require(
            (n >= 400).all()
            and (b.left >= 0).all()
            and b.short_tail.eq((n % 64000).between(1, 399)).all()
            and g.size().loc[b.index].eq((n + 63999) // 64000 - b.short_tail).all(),
            "Длины",
        )
        if mode == "Baseline":
            end = b.right
            require(b.left.eq(0).all(), "Начало")
        else:
            require((b.right <= end).all(), "Границы A1")
        score = g.fake_score.mean().loc[f.file_id].to_numpy()
        np.testing.assert_allclose(score, f["C " + mode], rtol=0, atol=1e-14)
        f["C " + mode] = score
        wrong = f[(score >= 0.5) != f.true_label]
        errors.append(
            wrong.assign(mode=mode, error=np.where(wrong.true_label == 0, "FP", "FN"))
        )
        print(
            source,
            mode,
            len(a),
            int(b.short_tail.sum()),
            "AUC длительности",
            roc_auc_score(f.true_label, n),
        )
    pd.testing.assert_frame_equal(
        pd.concat(errors, ignore_index=True), read("errors"), rtol=0, atol=1e-14
    )
    table = read("comparison").set_index("model")
    require(list(table.index) == list(f.columns[4:]), "Модели")
    for name in table.index:
        result = measure(f, name)
        np.testing.assert_allclose(
            table.loc[name, list(result)],
            list(result.values()),
            atol=1e-12,
            rtol=0,
            equal_nan=True,
        )
    print(pd.crosstab([f.true_label, f["C Baseline"] >= 0.5], f["C A1"] >= 0.5))
    return f, table.reset_index().assign(dataset=source)


def main(mlaad, private):
    frames, tables = zip(
        *(audit(folder, k) for folder, k in zip((mlaad, private), ROOTS))
    )
    require(set(frames[0].sha256).isdisjoint(frames[1].sha256), "Совпадение файлов")
    pd.concat(tables).to_csv(DOCS / "evidence/combined26_metrics.csv", index=False)
    for cm in (False, True):
        fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
        for row, (f, ds) in enumerate(zip(frames, ["MLAAD", "Личные записи"])):
            for ax, name in zip(axes[row], ["C Baseline", "C A1"]):
                ax.set_title(ds + " · " + name)
                if cm:
                    m = confusion_matrix(f.true_label, f[name] >= 0.5)
                    ax.imshow(m, cmap="Blues", vmin=0, vmax=m.max())
                    for (i, j), v in np.ndenumerate(m):
                        ax.text(
                            j,
                            i,
                            str(v),
                            ha="center",
                            va="center",
                            fontsize=15,
                            color="white" if v > m.max() / 2 else "black",
                        )
                    ax.set(
                        xticks=[0, 1],
                        yticks=[0, 1],
                        xticklabels=["REAL", "RVC"],
                        yticklabels=["REAL", "RVC"],
                        xlabel="Прогноз",
                        ylabel="Истина",
                    )
                else:
                    for y, label, color in [
                        (0, "REAL", "#125677"),
                        (1, "RVC", "#c65a18"),
                    ]:
                        vals = f.loc[f.true_label == y, name]
                        if row:
                            ax.scatter(vals, [y] * len(vals), color=color, s=45)
                            ax.set(
                                yticks=[0, 1],
                                yticklabels=["REAL", "RVC"],
                                ylim=(-0.5, 1.5),
                            )
                        else:
                            ax.hist(
                                vals,
                                bins=np.linspace(0, 1, 41),
                                color=color,
                                alpha=0.8,
                                label=label,
                            )
                            ax.legend()
                            ax.set_ylabel("Число файлов")
                    ax.axvline(0.5, color="black", ls="--")
                    ax.set(xlim=(0, 1), xlabel="Оценка FAKE")
        fig.savefig(
            DOCS
            / "generated"
            / ("combined26_cm.png" if cm else "combined26_scores.png"),
            dpi=180,
        )
        plt.close(fig)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
