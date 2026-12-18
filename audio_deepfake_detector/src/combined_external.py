"""№26. Фиксированная диагностика C без оптимизатора и подбора порога."""

from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from . import arad_external as personal
from . import combined_xlsr as train
from . import mlaad_evaluation as mlaad
from . import rvc_analysis as r
from .combined_dataset import check
from .external_evaluation import decode_audio
from .mlaad_silence_duration_analysis import activity
from .ruasd_preparation import resample_mono
from .xlsr_feature_cache import encoder_digest

HEAD = "1cc5bc3d9ce1924e7d54b6d34f785e7dbfa384bb4e47e845fc573a096247282b"
HISTORY = "ce24ac430d33c241b5e1bb6f47822553613c7b2c2b74d475af9f2ba6a582413a"
ENCODER = "98cf8ebaf9eb70580430370ba4bbcc080d8ed2b1d591f5c990874ed2ddea391b"
VALID = "eeee67e904911b05eba1a035772bf7e01b0f7ec2bd2696bbb81b3370b14de880"
OLD = "training_arad_xlsr_v1/runs/xlsr_arad_frozen_v1/evaluations"
ARAD = "XLS-R ArAD (13)"
PINS = {
    "CNN RuASD": "527d8f95051e1b58cf9c8fc87eaeef8d057f32c9ddab90bf7a7360dbea12b9c2",
    "XLS-R RuASD (2)": "dd607f104781e1dd2c8b3c90d8dd92c4f855788fb68d5b051e223124cb2ab71e",
    "XLS-R RuASD (11)": "6da70e6040694e6246aff2436d892df328a06356ccb5f658710e557c5ff9794d",
    ARAD: "25ca90b8951492784eae3c248dd11f0bf93a42a756847434854a0f6ed4620429",
    "MLAAD": "f6829d004a89bcca73ab9beaa7fd7c3e3d58169fc8c6733e3a1926771a336979",
}


def checkpoint(folder):
    """Только голова C из подтверждённой эпохи. Не восстанавливать оптимизатор."""
    check(r.sha(folder / "history.json") == HISTORY, "История C изменилась")
    history = r.read(folder / "history.json")
    best = r.read(folder / "best.json")
    state = train.checked(folder / "epoch_015.pth", HEAD)
    cfg = state["config"]
    check(
        best == r.read(folder / "epoch_015.json")
        and best["sha256"] == HEAD
        and best["config"] == cfg
        and best["best"] == best["epoch"] == state["epoch"] == 15
        and np.argmax([v["criterion"] for v in history]) == 14
        and history[14] == state["metrics"] == best["metrics"],
        "Снимок не соответствует №25",
    )
    check(
        all(cfg[k] == v for k, v in train.PROTOCOL.items())
        and (cfg["mode"], cfg["threshold"], cfg["dropout"]) == ("C", 0.5, 0.2),
        "Архитектура или порог",
    )
    net = train.head("C", cfg["dropout"])
    net.load_state_dict(state["head"], strict=True)
    return net.eval().requires_grad_(False), state["metrics"]


@torch.inference_mode()
def verify_validation(base, net, expected):
    """CPU, только уже сохранённые блоки validation. Энкодер не вызывается."""
    d, _ = train.manifests(base / "combined_dataset_v1/runs" / train.RUN, False)
    d = d[d.split == "validation"].reset_index(drop=True)
    spec = {**train.PROTOCOL, "batch": 4}
    folder = base / "training_combined_v1/features" / train.key(spec)
    x = torch.empty(len(d), 2048)
    for _, group in d.groupby(["pilot", "dataset"]):
        for start in range(0, len(group), 512):
            rows = group.iloc[start : start + 512]
            ids = rows.segment_id.tolist()
            path = folder / train.key([spec, ids])
            block = train.checked(
                path.with_suffix(".pt"), r.read(path.with_suffix(".json"))["sha256"]
            )
            check(block["ids"] == ids and block["spec"] == spec, "Чужая часть кэша")
            x[rows.index.tolist()] = block["x"]
    check(
        sha256(x.numpy().tobytes()).hexdigest() == VALID,
        "Признаки validation изменились",
    )
    actual = train.metrics(d, net(x).flatten().sigmoid().numpy())
    for level in ("segments", "files"):
        for corpus, m in actual[level].items():
            for k, value in m.items():
                np.testing.assert_allclose(
                    value, expected[level][corpus][k], atol=1e-6, rtol=0
                )
    return actual["criterion"]


def load_model(base):
    from transformers import Wav2Vec2Model

    net, expected = checkpoint(
        base / "training_combined_v1/runs/combined_frozen_v1/full/C"
    )
    print("Validation, среднее F1", verify_validation(base, net, expected))
    encoder = Wav2Vec2Model.from_pretrained(train.MODEL_ID, revision=train.REV)
    check(
        encoder.config.hidden_size == 1024 and encoder_digest(encoder) == ENCODER,
        "Другие веса XLS-R",
    )
    return encoder.eval().requires_grad_(False).cuda(), net.cuda()


def reference(path, name):
    check(r.sha(path) == PINS[name], f"Другие прогнозы {name}")
    return pd.read_csv(path, dtype={"file_id": str}, low_memory=False)


def align(rows, previous, column):
    """Совмещать по содержимому с проверкой истинной метки."""
    check(
        len(rows) == len(previous)
        and rows.sha256.is_unique
        and previous.sha256.is_unique
        and set(rows.sha256) == set(previous.sha256),
        "Разные файлы",
    )
    matched = previous.set_index("sha256").loc[rows.sha256]
    check(np.array_equal(matched.true_label, rows.true_label), "Другие метки")
    return matched[column].to_numpy()


def private_inputs(base):
    root = personal.locate(base, "external_test_v1")
    rows = personal.scan(root)
    rows["pair_id"] = rows.speaker_id
    old = {}
    for name, (folder, digest) in personal.PREVIOUS.items():
        cnn = name == "CNN RuASD"
        parent = (
            root / "results"
            if cnn
            else base / "training_xlsr_v1/evaluations/xlsr_baseline_v1/external_rvc"
        )
        path = personal.locate(base, parent / folder)
        cfg = r.read(path / "evaluation_config.json")
        check(cfg["threshold"] == 0.5 and cfg["checkpoint_sha256"] == digest, name)
        frame = reference(path / "file_predictions.csv", name)
        if cnn:
            frame["sha256"] = frame.relative_path.map(cfg["input_sha256"])
        old[name] = align(rows, frame, "fake_score")
    prev = reference(
        base
        / OLD
        / "external_rvc/d68e073455f4481290acea1b12ea65f9/file_predictions.csv",
        ARAD,
    )
    old[ARAD] = align(rows, prev, "fake_score")
    return rows, old


def mlaad_inputs(base, token):
    prev = reference(
        base
        / OLD
        / "external_rvc/d68e073455f4481290acea1b12ea65f9/file_predictions.csv",
        ARAD,
    )
    rows = mlaad.restore(base, Path("/content/datasets/external_test_v2"), prev, token)
    ref = reference(
        base
        / OLD
        / "mlaad_preprocessing_evaluation/full/dab47782d5e64348b108b3cb076e19da/file_predictions.csv",
        "MLAAD",
    )
    # Восстановитель присваивает внутренние псевдонимы. Вернуть ID пар №23 по хешам.
    for k in ("file_id", "pair_id"):
        rows[k] = align(rows, ref, k)
    return rows, {
        ARAD + " " + k: align(rows, ref, k) for k in ("Baseline", "A1", "A1_D4")
    }


@torch.inference_mode()
def predict(x, model, mode, batch=4):
    encoder, net = model
    check(
        mode in ("Baseline", "A1") and not encoder.training and not net.training,
        "Режим оценки",
    )
    bounds = activity(x) if mode == "A1" else (0, len(x))
    check(bounds is not None, "Нет активной речи")
    left, right = bounds
    x = x[left:right]
    check(len(x) >= 400 and np.isfinite(x).all(), "Нет полного кадра XLS-R")
    device = next(net.parameters()).device
    scores = []
    for i in range(0, len(x), 64000 * batch):
        piece = x[i : i + 64000 * batch]
        n = (len(piece) + 63999) // 64000
        sizes = (len(piece) - np.arange(n) * 64000).clip(max=64000)
        wave = np.pad(piece, (0, 64000 * n - len(piece))).reshape(n, 64000)
        wave = torch.from_numpy(wave[sizes >= 400]).float().to(device)
        lengths = torch.tensor(sizes[sizes >= 400], device=device)
        if not len(lengths):
            continue
        mask = torch.arange(64000, device=device)[None, :] < lengths[:, None]
        h = encoder(wave, attention_mask=mask.long()).last_hidden_state
        frames = encoder._get_feat_extract_output_lengths(lengths)
        valid = torch.arange(h.size(1), device=device)[None, :] < frames[:, None]
        scores.extend(net(train.pool(h, valid)).flatten().sigmoid().cpu().tolist())
    return {
        "left": int(left),
        "right": int(right),
        "skipped": int(0 < len(x) % 64000 < 400),
        "scores": scores,
    }


def chunk(rows, model, mode):
    result = []
    for row in rows.itertuples():
        path = Path(row.audio_path)
        check(r.sha(path) == row.sha256, "Изменён файл")
        x, sr = decode_audio(path)
        result.append(
            dict(
                file_id=row.file_id, **predict(resample_mono(x, sr, 16000), model, mode)
            )
        )
    return result


def progress(rows, model, mode, root):
    """Переиспользовать только завершённые пачки с верными ID и хешами."""
    result = []
    for i in tqdm(range(0, len(rows), 16), desc=mode, unit="пачка"):
        group = rows.iloc[i : i + 16]
        path = root / mode / f"{i:05}.json"
        if not path.exists():
            data = chunk(group, model, mode)
            train.write_json(path, {"data": data, "digest": train.key(data)})
        saved = r.read(path)
        data = saved["data"]
        check(
            saved["digest"] == train.key(data)
            and [x["file_id"] for x in data] == group.file_id.tolist(),
            "Неверный журнал",
        )
        result.extend(data)
    return result


def measure(frame):
    pairs = frame.pivot(index="pair_id", columns="true_label", values="fake_score")
    check(
        set(pairs.columns) == {0, 1}
        and not pairs.isna().any().any()
        and len(pairs) * 2 == len(frame),
        "Неполные пары",
    )
    return dict(
        **r.metrics(frame),
        pairs=len(pairs),
        pair_rank=float((pairs[1] > pairs[0]).mean()),
        ties=int((pairs[1] == pairs[0]).sum()),
    )


def report(rows, old, predictions, out):
    files = rows[["file_id", "pair_id", "sha256", "true_label"]].copy()
    scores = dict(old)
    segments = []
    for mode, data in predictions.items():
        scores["C " + mode] = [np.mean(x["scores"]) for x in data]
        for item in data:
            for i, score in enumerate(item["scores"]):
                segments.append(
                    {
                        "file_id": item["file_id"],
                        "mode": mode,
                        "segment": i,
                        "fake_score": score,
                        "left": item["left"],
                        "right": item["right"],
                        "short_tail": item["skipped"],
                    }
                )
    table = []
    fig, axes = plt.subplots(
        (len(scores) + 1) // 2,
        2,
        figsize=(11, 3 * ((len(scores) + 1) // 2)),
        squeeze=False,
        layout="constrained",
    )
    for (name, p), ax in zip(scores.items(), axes.flat):
        files[name] = p
        frame = files.assign(fake_score=p)
        table.append(dict(model=name, **measure(frame)))
        for y, label, color in [(0, "REAL", "#167488"), (1, "RVC", "#bf5826")]:
            ax.hist(
                frame.loc[frame.true_label == y, "fake_score"],
                bins=np.linspace(0, 1, 21),
                alpha=0.65,
                color=color,
                label=label,
            )
        ax.axvline(0.5, color="black", ls="--")
        ax.set(title=name, xlabel="Оценка FAKE", ylabel="Число файлов")
        ax.legend()
    if len(scores) % 2:
        axes.flat[-1].axis("off")
    fig.savefig(out / "scores.png", dpi=160)
    plt.show()
    plt.close(fig)
    metrics = pd.DataFrame(table)
    fig, axes = plt.subplots(
        (len(table) + 1) // 2,
        2,
        figsize=(9, 3 * ((len(table) + 1) // 2)),
        squeeze=False,
        layout="constrained",
    )
    for ax, m in zip(axes.flat, table):
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=m["pairs"])
        for (i, j), n in np.ndenumerate(cm):
            ax.text(
                j,
                i,
                str(n),
                ha="center",
                va="center",
                color="white" if n > m["pairs"] * 0.6 else "black",
            )
        ax.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["REAL", "RVC"],
            yticklabels=["REAL", "RVC"],
            xlabel="Прогноз",
            ylabel="Истинный класс",
            title=m["model"],
        )
    if len(table) % 2:
        axes.flat[-1].axis("off")
    fig.savefig(out / "confusion.png", dpi=160)
    plt.show()
    plt.close(fig)
    files.to_csv(out / "file_predictions.csv", index=False)
    pd.DataFrame(segments).to_csv(out / "segment_predictions.csv", index=False)
    metrics.to_csv(out / "comparison.csv", index=False)
    errors = []
    for name in predictions:
        wrong = files[(files["C " + name] >= 0.5) != files.true_label].copy()
        errors.append(
            wrong.assign(mode=name, error=np.where(wrong.true_label == 0, "FP", "FN"))
        )
    pd.concat(errors).to_csv(out / "errors.csv", index=False)
    lines = [
        "# Диагностика C до fine-tuning",
        "",
        "Порог 0,5. Положительный класс RVC. Данные ранее использованы для диагностики. Это не независимый тест.",
        "",
        "| Модель | FP | FN | F1 | ROC-AUC | Доля верно упорядоченных пар |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in table:
        lines.append(
            f"| {row['model']} | {row['fp']} | {row['fn']} | {row['f1']:.4f} | {row['roc_auc']:.4f} | {row['pair_rank']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Для C окна короче 400 отсчётов пропущены по протоколу №25. В прежнем ArAD короткий хвост мог давать один кадр с дополнением. A1 меняет только краевую тишину.",
        ]
    )
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return metrics


def evaluate(base, model, commit, dataset, token=None, a1=True):
    check(dataset in ("private", "mlaad"), "Только диагностические данные")
    rows, old = (
        private_inputs(base) if dataset == "private" else mlaad_inputs(base, token)
    )
    modes = ["Baseline", "A1"] if a1 else ["Baseline"]
    cfg = {
        "source": dataset,
        "protocol": train.PROTOCOL,
        "commit": commit,
        "encoder": ENCODER,
        "checkpoint": HEAD,
        "epoch": 15,
        "threshold": 0.5,
        "aggregation": "mean sigmoid",
        "code": r.sha(Path(__file__)),
        "inputs": train.key(
            rows[["file_id", "pair_id", "sha256", "true_label"]].values.tolist()
        ),
        "diagnostic": True,
    }
    root = base / "evaluation_combined_v1" / dataset / train.key(cfg)
    predictions = {m: progress(rows, model, m, root) for m in modes}
    out = root / "reports" / uuid4().hex
    out.mkdir(parents=True)
    train.write_json(out / "config.json", dict(**cfg, modes=modes, references=PINS))
    result = report(rows, old, predictions, out)
    train.write_json(out / "checksums.json", {p.name: r.sha(p) for p in out.iterdir()})
    print(out)
    return result
