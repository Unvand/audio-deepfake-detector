"""№25. Один замороженный XLS-R и три независимые головы."""

import json
import shutil
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score
from torch import nn
from tqdm.auto import tqdm

from . import arad_data as ar
from . import combined_dataset as cd
from .drive_checkpoint_io import file_sha256, publish_verified
from .training_metrics import binary_metrics
from .xlsr_training import MODEL_ID, masked_mean

RUN = "b12ea8b3c3e246b3b55be6b40a75af10"
COMPLETE = "e3c390983646045538d9bfbb3ac6d0c830997870b0c08ff2687d2e76fdb14f96"
REV = "1a640f32ac3e39899438a2931f9924c02f080a54"
GROUP = ["dataset", "label"]
WORK = Path("/content/combined25")
FLAC = Path("/content/ruasd_prepared_cache")
ARAD = Path("/content/datasets/arad_24")
PROTOCOL = {
    "model": MODEL_ID,
    "revision": REV,
    "manifest": COMPLETE,
    "rate": 16000,
    "samples": 64000,
    "min_samples": 400,
    "pooling": "masked-mean-population-std-fp32-v1",
}


def key(obj):
    return sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def manifests(folder, pilot):
    """Ни test, ни excluded не открываются. Пилот берёт исходные файлы целиком."""
    cd.check(file_sha256(folder / "complete.json") == COMPLETE, "Не тот запуск №24")
    info = json.loads((folder / "complete.json").read_text())
    frames = []
    for split in ("train", "validation"):
        path = folder / f"{split}.csv.gz"
        cd.check(file_sha256(path) == info["sha256"][path.name], str(path))
        d = pd.read_csv(path, low_memory=False)
        cd.check(
            d.split.eq(split).all()
            and d.label.map(ar.PROJECT_LABELS).eq(d.label_id).all(),
            "Метки или split",
        )
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    cd.check(
        d.segment_id.is_unique
        and all(
            d.groupby(k).split.nunique().max() == 1 for k in ("sample_id", "pcm_sha256")
        ),
        "Утечка",
    )
    # После resample_poly длина равна ceil(N/2) для FLAC, без округления вниз.
    n = np.rint(d.valid_duration_sec * d.sample_rate).astype(int)
    d["samples"] = np.where(d.dataset == "RuASD", (n + 1) // 2, n)
    short = d[d.samples < 400].copy()
    d = d[d.samples >= 400].copy()
    src = d.drop_duplicates("sample_id").sort_values("sample_id")
    ids = src.groupby(["split", *GROUP]).head(8).sample_id
    d["pilot"] = d.sample_id.isin(ids)
    if pilot:
        d = d[d.pilot].copy()
    t = d[d.split == "train"]
    d.loc[t.index, "sampling_weight"] = (
        0.25
        / t.groupby(GROUP).sample_id.transform("nunique")
        / t.groupby("sample_id").segment_id.transform("size")
    )
    cd.check(
        np.allclose(d[d.split == "train"].groupby(GROUP).sampling_weight.sum(), 0.25),
        "Веса",
    )
    return d.reset_index(drop=True), short


def restore(base):
    cd.check(
        file_sha256(base / "prepared_v1/ruasd_segments_manifest.csv")
        == cd.INPUTS["prepared_v1/ruasd_segments_manifest.csv"],
        "Манифест TAR изменён",
    )
    snap = ar.official_snapshot(cd.REV)
    try:
        ar.verify_download(ARAD, snap, include_test=False, sha256_check=True)
    except ValueError:
        ar.download_arad(ARAD, snap, include_test=False)
    print(cd.restore_tar_cache(base / "prepared_v1", base / "prepared_v1_tar", FLAC))


def arad_bytes(paths):
    """Один последовательный проход вместо открытия Parquet для каждого окна."""
    data = {}
    for _, name, i, row in ar.parquet_rows(ARAD, splits=("train",)):
        path = f"{name}#row={i}"
        if path in paths:
            data[path] = ar.read_audio_bytes(row["audio"])
            if len(data) == len(paths):
                break
    cd.check(len(data) == len(paths), "Не хватает строк ArAD")
    return data


def waveform(row, data):
    if row.dataset == "ArAD":
        raw = data[row.audio_path]
        cd.check(sha256(raw).hexdigest() == row.content_sha256, row.audio_path)
        x, sr, _ = ar.decode_audio(raw)
        window = ar.waveform_window(x, sr, 0)
    else:
        window = cd.load_window(row, FLAC, ARAD)
    cd.check(
        window[1].sum() == row.samples and cd.pcm_hash(window) == row.pcm_sha256,
        f"PCM отличается от №24: {row.segment_id}",
    )
    return window[0]


def pool(hidden, mask):
    """Стандартное отклонение генеральной совокупности. Для одного кадра σ=0."""
    cd.check(bool(mask.any(1).all()), "Нет кадров")
    h = hidden.float().masked_fill(~mask.unsqueeze(-1), 0)
    mean = masked_mean(h, mask)
    std = masked_mean((h - mean[:, None]).square(), mask).sqrt()
    return torch.cat([mean, std], 1)


@torch.inference_mode()
def encode(model, rows, data, batch, device):
    blocks = []
    for i in range(0, len(rows), batch):
        sub = rows.iloc[i : i + batch]
        x = torch.from_numpy(
            np.stack([waveform(r, data) for r in sub.itertuples()])
        ).to(device)
        lengths = torch.tensor(sub.samples.tolist(), device=device)
        mask = torch.arange(x.size(1), device=device)[None, :] < lengths[:, None]
        h = model(x, attention_mask=mask.long()).last_hidden_state
        frames = model._get_feat_extract_output_lengths(lengths)
        valid = torch.arange(h.size(1), device=device)[None, :] < frames[:, None]
        blocks.append(pool(h, valid).cpu())
    return torch.cat(blocks)


def write_json(path, obj):
    publish_verified(
        lambda p: p.write_text(json.dumps(obj, allow_nan=False, indent=2)), path, WORK
    )


def save_tensor(path, obj):
    return publish_verified(lambda p: torch.save(obj, p), path, WORK)


def checked(path, digest):
    cd.check(file_sha256(path) == digest, f"SHA-256: {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


def features(base, d, batch, device):
    """Публикуем пачки по 512 окон. Состав пилота совпадает с частью полного кэша."""
    cd.check(batch > 0, "Размер batch")
    spec = {**PROTOCOL, "batch": batch}
    root = base / "training_combined_v1" / "features" / key(spec)
    jobs = []
    for _, group in d.groupby(["pilot", "dataset", "split"], sort=False):
        for start in range(0, len(group), 512):
            rows = group.iloc[start : start + 512]
            token = key([spec, rows.segment_id.tolist()])
            path = root / (token + ".pt")
            jobs.append((rows, path, path.with_suffix(".json")))
    missing = pd.concat([r for r, _, j in jobs if not j.exists()] + [d.iloc[:0]])
    data = {}
    model = None
    if len(missing):
        from transformers import Wav2Vec2Model

        restore(base)
        paths = set(missing.loc[missing.dataset == "ArAD", "audio_path"])
        if paths:
            data = arad_bytes(paths)
        model = (
            Wav2Vec2Model.from_pretrained(MODEL_ID, revision=REV)
            .eval()
            .requires_grad_(False)
            .to(device)
        )
        cd.check(
            model.config.hidden_size == 1024
            and model._get_feat_extract_output_lengths(
                torch.tensor([399, 400])
            ).tolist()
            == [0, 1],
            "Архитектура XLS-R",
        )
    out = torch.empty(len(d), 2048)
    for rows, path, receipt in tqdm(jobs, desc="XLS-R · части"):
        ids = rows.segment_id.tolist()
        if not receipt.exists():
            values = encode(model, rows, data, batch, device)
            cd.check(torch.isfinite(values).all(), "Некорректные признаки")
            digest = save_tensor(path, {"ids": ids, "x": values, "spec": spec})
            write_json(receipt, {"sha256": digest})
        digest = json.loads(receipt.read_text())["sha256"]
        local = WORK / path.name
        WORK.mkdir(parents=True, exist_ok=True)
        if not local.exists() or file_sha256(local) != digest:
            shutil.copyfile(path, local)
        item = checked(local, digest)
        cd.check(
            item["ids"] == ids
            and item["spec"] == spec
            and item["x"].shape == (len(ids), 2048)
            and torch.isfinite(item["x"]).all(),
            "Кэш не соответствует №24",
        )
        out[rows.index.to_numpy(copy=True)] = item["x"]
    return out


def head(mode, dropout):
    if mode == "C":
        return nn.Sequential(
            nn.Linear(2048, 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, 1)
        )
    cd.check(mode in ("A", "B"), "Неизвестный вариант")
    return nn.Sequential(
        nn.Dropout(dropout), nn.Linear(1024 if mode == "A" else 2048, 1)
    )


def metrics(valid, scores):
    """Порог 0,5. Первичная единица оценки — файл, положительный класс FAKE."""
    segments = valid.assign(score=scores)
    files = segments.groupby(
        ["dataset", "sample_id", "label_id"], as_index=False
    ).score.mean()
    report = {}
    for level, frame in [("segments", segments), ("files", files)]:
        report[level] = {}
        for name, part in [("all", frame), *frame.groupby("dataset")]:
            y = part.label_id.to_numpy()
            p = part.score.to_numpy()
            m = binary_metrics(y, p)
            cm = confusion_matrix(y, p >= 0.5, labels=[0, 1])
            tn, fp, fn, tp = map(int, cm.ravel())
            fpr = fp / (tn + fp)
            fnr = fn / (tp + fn)
            m.update(
                n=len(y),
                balanced_accuracy=1 - (fpr + fnr) / 2,
                roc_auc=float(roc_auc_score(y, p)),
                fpr=fpr,
                fnr=fnr,
                confusion=cm.tolist(),
            )
            report[level][name] = m
    report["criterion"] = sum(report["files"][k]["f1"] for k in ("RuASD", "ArAD")) / 2
    return report


def fit(
    d,
    x,
    root,
    mode,
    device,
    *,
    epochs=30,
    patience=7,
    lr=0.001,
    decay=0.0001,
    dropout=0.2,
    seed=42,
    batch=256,
):
    """Один каталог на вариант. Только подтверждённая эпоха участвует в Resume."""
    cd.check(
        epochs > 0
        and patience > 0
        and batch > 0
        and lr > 0
        and decay >= 0
        and 0 <= dropout < 1,
        "Настройки",
    )
    cfg = dict(
        **PROTOCOL,
        mode=mode,
        seed=seed,
        lr=lr,
        decay=decay,
        dropout=dropout,
        batch=batch,
        patience=patience,
        threshold=0.5,
        selection="mean_file_f1",
        ids=key(d.segment_id.tolist()),
        features=sha256(x.numpy().tobytes()).hexdigest(),
    )
    root = root / mode
    root.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(seed)
    net = head(mode, dropout).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=decay)
    loss = nn.BCEWithLogitsLoss()
    train = d.split.eq("train").to_numpy(copy=True)
    valid = d[~train]
    features = x[:, : 1024 if mode == "A" else 2048]
    xt, xv = features[train].to(device), features[~train].to(device)
    y = torch.tensor(d.label_id.to_numpy(), dtype=torch.float32)
    yt, yv = y[train].to(device), y[~train].to(device)
    weights = torch.tensor(
        d.loc[train, "sampling_weight"].to_numpy(), dtype=torch.double
    )
    history = []
    best = 0

    def verify(epoch, expected):
        record = json.loads((root / f"epoch_{epoch:03}.json").read_text())
        saved = checked(root / f"epoch_{epoch:03}.pth", record["sha256"])
        cd.check(
            saved["config"] == cfg
            and saved["epoch"] == epoch
            and saved["metrics"] == expected,
            "История или конфигурация изменилась. Выберите новый RUN_ID",
        )
        return saved

    for epoch, j in enumerate(sorted(root.glob("epoch_*.json")), 1):
        row = json.loads(j.read_text())
        cd.check(
            row["epoch"] == epoch and row["config"] == cfg,
            "Несовместимый Resume. Выберите новый RUN_ID",
        )
        history.append(row["metrics"])
        if not best or history[-1]["criterion"] > history[best - 1]["criterion"]:
            best = epoch
        cd.check(row["best"] == best, "Несогласованная лучшая эпоха")
    if history:
        prev = verify(len(history), history[-1])
        opt.load_state_dict(prev["optimizer"])
        winner = verify(best, history[best - 1])
        net.load_state_dict(winner["head"])
        net.eval()
        with torch.no_grad():
            score = metrics(valid, net(xv).flatten().sigmoid().cpu().numpy())[
                "criterion"
            ]
        cd.check(
            abs(score - history[best - 1]["criterion"]) < 1e-10,
            "F1 лучшей головы не совпадает с историей",
        )
        net.load_state_dict(prev["head"])
        print(mode, "Resume", len(history), "лучшая", best)
    for epoch in range(len(history) + 1, epochs + 1):
        if best and epoch - 1 - best >= patience:
            break
        torch.manual_seed(seed + epoch)
        indices = torch.multinomial(
            weights,
            len(weights),
            replacement=True,
            generator=torch.Generator().manual_seed(seed + epoch),
        )
        net.train()
        total = 0.0
        for idx in tqdm(
            indices.to(device).split(batch),
            desc=f"{mode} {epoch}/{epochs}",
            leave=False,
        ):
            opt.zero_grad(set_to_none=True)
            value = loss(net(xt[idx]).flatten(), yt[idx])
            value.backward()
            opt.step()
            total += value.item() * len(idx)
        net.eval()
        with torch.no_grad():
            logits = net(xv).flatten()
            row = metrics(valid, logits.sigmoid().cpu().numpy())
            row.update(
                train_loss=total / len(indices), validation_loss=loss(logits, yv).item()
            )
        improved = not best or row["criterion"] > history[best - 1]["criterion"]
        checkpoint = {
            "config": cfg,
            "epoch": epoch,
            "metrics": row,
            "head": net.state_dict(),
            "optimizer": opt.state_dict(),
        }
        target = root / f"epoch_{epoch:03}.pth"
        digest = save_tensor(target, checkpoint)
        saved = checked(target, digest)
        cd.check(
            saved["epoch"] == epoch and saved["metrics"] == row, "Ошибка записи эпохи"
        )
        if improved:
            net.load_state_dict(saved["head"])
            with torch.no_grad():
                torch.testing.assert_close(net(xv).flatten(), logits)
            best = epoch
        write_json(
            target.with_suffix(".json"),
            {
                "config": cfg,
                "epoch": epoch,
                "metrics": row,
                "sha256": digest,
                "best": best,
            },
        )
        history.append(row)
        if improved:
            write_json(
                root / "best.json", json.loads(target.with_suffix(".json").read_text())
            )
        print(
            mode,
            epoch,
            "loss",
            round(row["train_loss"], 5),
            round(row["validation_loss"], 5),
            "F1 RU/AR",
            *[round(row["files"][k]["f1"], 4) for k in ("RuASD", "ArAD")],
            "среднее",
            round(row["criterion"], 4),
            "лучшая",
            best,
        )
    verify(best, history[best - 1])
    write_json(root / "history.json", history)
    write_json(
        root / "best.json", json.loads((root / f"epoch_{best:03}.json").read_text())
    )
    return history


def compare(histories, root):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    rows = []
    for mode, h in histories.items():
        best = int(np.argmax([r["criterion"] for r in h]))
        for level in ("segments", "files"):
            for corpus, m in h[best][level].items():
                rows.append(
                    dict(
                        mode=mode,
                        epoch=best + 1,
                        criterion=h[best]["criterion"],
                        level=level,
                        corpus=corpus,
                        **m,
                    )
                )
        for ax, k, title in zip(
            axes.flat,
            ["train_loss", "validation_loss", "criterion", "eer"],
            [
                "Потери обучения",
                "Потери валидации",
                "Среднее F1 по корпусам",
                "EER всех файлов",
            ],
            strict=True,
        ):
            ax.plot(
                range(1, len(h) + 1),
                [r[k] if k != "eer" else r["files"]["all"]["eer"] for r in h],
                label=mode,
                marker=".",
            )
            ax.set(xlabel="Эпоха", title=title)
            ax.legend()
    table = pd.DataFrame(rows)
    name = "comparison_" + "".join(histories) + "_" + key(histories)[:12]
    fig.savefig(root / (name + ".png"), dpi=160)
    table.to_csv(root / (name + ".csv"), index=False)
    plt.show()
    return table
