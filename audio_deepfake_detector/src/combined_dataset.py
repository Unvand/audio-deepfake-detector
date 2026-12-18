"""№24. Сборка виртуального датасета без экспорта аудио на Drive."""

import json
from hashlib import sha256
from uuid import uuid4

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm.auto import tqdm

from . import arad_data as ar
from .colab_tar_cache import restore_tar_cache

REV = "9dbe1c09acc5907741dcd8c64d7a1d092ff1886d"
INPUTS = {
    "ruasd_final_manifest.csv": "9b6f3e10ff0854390a253d644c8d10172dfe19e486dcc97475db003668d1cf4c",
    "prepared_v1/ruasd_segments_manifest.csv": "6dfe05bbc871556515a9844605b4901515182bf3eb9c202fa08d7d442c6d7ac0",
    "external_datasets/arad/reports/arad_metadata.csv": "64c130f902048c5f129cdcc099396655cc7fe27a5f21a125dd08d8d7556a8fcb",
    "external_datasets/arad/manifests/arad_xlsr_pilot_manifest.csv": "cdd0ef027631f2567997f21697b24a3810faebb8296ff9a90354d4cdacefd9f2",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def split_arad(meta, pilot, seed):
    """Закрепить прошлый пилот и официальный test. Делить оставшиеся файлы до окон."""
    check(
        meta.sample_id.is_unique
        and pilot.sample_id.is_unique
        and meta.audio_path.is_unique,
        "Повторы ArAD",
    )
    check(
        meta.dataset_revision.eq(REV).all()
        and meta.split.isin(["train", "test"]).all(),
        "Версия ArAD",
    )
    check(
        meta.label.map(ar.PROJECT_LABELS).eq(meta.label_id).all()
        and meta.raw_label.map(ar.SOURCE_LABELS).eq(meta.label).all(),
        "Метки ArAD",
    )
    d = meta.set_index("sample_id").copy()
    known = pilot.set_index("sample_id")
    check(
        known.index.isin(d.index).all()
        and known.split.isin(["train", "validation"]).all(),
        "Состав пилота",
    )
    check(
        d.loc[known.index, "split"].eq("train").all()
        and d.loc[known.index, "content_sha256"].eq(known.content_sha256).all(),
        "Конфликт пилота",
    )
    d["original_split"] = d.split
    d.loc[known.index, "split"] = known.split
    for _, group in d[d.split.eq("train") & ~d.index.isin(known.index)].groupby(
        "label"
    ):
        ids = sorted(group.index, key=lambda x: sha256(f"{seed}:{x}".encode()).digest())
        d.loc[ids[: round(len(ids) * 0.2)], "split"] = "validation"
    return d.reset_index()


def plan(base, seed=42):
    """Загрузить только закреплённые версии реестров."""
    for name, h in INPUTS.items():
        check(digest(base / name) == h, f"Изменился реестр {name}")
    raw, r, m, p = (
        pd.read_csv(base / n, low_memory=False, keep_default_na=False) for n in INPUTS
    )
    check(
        raw.sample_id.is_unique
        and raw.__key__.is_unique
        and set(raw.sample_id) == set(r.sample_id),
        "Источники RuASD",
    )
    check(
        raw.label.isin(ar.PROJECT_LABELS).all()
        and raw.split.isin(["train", "validation", "test_unseen"]).all(),
        "Метки RuASD",
    )
    r = r.merge(
        raw[
            [
                "sample_id",
                "split",
                "label",
                "subset",
                "__key__",
                "__url__",
                "source_type",
            ]
        ],
        on=["sample_id", "split", "label", "subset"],
        how="left",
        validate="many_to_one",
    )
    check(
        r.__key__.notna().all() and r.segment_id.is_unique and r.audio_path.is_unique,
        "Связь с RuASD",
    )
    check(
        r.processing_status.eq("success").all()
        and r.target_sample_rate.eq(32000).all()
        and r.segment_duration_sec.eq(4).all(),
        "Формат FLAC",
    )
    r = r.sort_values(["sample_id", "segment_index"])
    g = r.groupby("sample_id")
    check(
        g.cumcount().eq(r.segment_index).all()
        and r.start_sec.eq(4 * r.segment_index).all()
        and np.allclose(
            g.valid_duration_sec.sum(),
            g.original_duration.first(),
            rtol=0,
            atol=1 / 32000,
        ),
        "Окна RuASD",
    )
    r = r.assign(
        dataset="RuASD",
        language="ru",
        label_id=r.label.map(ar.PROJECT_LABELS),
        duration_sec=r.original_duration,
        original_split=r.split,
        attack_type=r.source_type,
        sample_rate=32000,
        split=r.split.replace({"test_unseen": "test"}),
    )
    a = split_arad(m, p, seed)
    check(
        a.duration_sec.between(0, 4, inclusive="right").all()
        and a.sample_rate.eq(16000).all(),
        "Формат ArAD",
    )
    a = a.assign(
        dataset="ArAD",
        subset=a.generator_id,
        segment_id=a.sample_id + ":seg0000",
        segment_index=0,
        start_sec=0,
        valid_duration_sec=a.duration_sec,
    )
    cols = [
        "dataset",
        "sample_id",
        "split",
        "original_split",
        "label",
        "label_id",
        "language",
        "subset",
        "attack_type",
        "duration_sec",
        "sample_rate",
        "segment_id",
        "segment_index",
        "start_sec",
        "valid_duration_sec",
        "audio_path",
    ]
    d = pd.concat(
        [
            r[cols + ["__key__", "__url__"]],
            a[cols + ["dataset_revision", "content_sha256", "raw_label"]],
        ],
        ignore_index=True,
    )
    check(
        d.segment_id.is_unique and d.groupby("sample_id").dataset.nunique().eq(1).all(),
        "Пересечение идентификаторов",
    )
    return d


def restore(base, cache, local_arad):
    """Только train и validation RuASD. Официальный test ArAD нужен для сверки дублей."""
    snap = ar.official_snapshot(REV)
    try:
        info = ar.verify_download(local_arad, snap, sha256_check=True)
    except ValueError:
        info = ar.download_arad(local_arad, snap)
    print("ArAD", info)
    print(
        "RuASD",
        restore_tar_cache(base / "prepared_v1", base / "prepared_v1_tar", cache),
    )


def flac_window(path, seconds):
    wave, rate = sf.read(path, dtype="float32")
    check(
        rate == 32000 and wave.shape == (128000,) and np.isfinite(wave).all(),
        f"Повреждён {path}",
    )
    return ar.waveform_window(wave[: round(seconds * rate)], rate, 0)


def load_window(row, cache, local_arad):
    """Будущий вход XLS-R, 16 кГц, 4 с и маска без дополнения."""
    check(row.split in ("train", "validation"), "Отложенная запись")
    if row.dataset == "RuASD":
        return flac_window(cache / row.audio_path, row.valid_duration_sec)
    x, sr, _ = ar.load_parquet_audio(local_arad, row.audio_path)
    return ar.waveform_window(x, sr, 0)


def pcm_hash(window):
    x, mask = window
    return sha256(
        np.clip(np.rint(x[mask] * 32768), -32768, 32767).astype("<i2").tobytes()
    ).hexdigest()


def audit_arad(rows, local):
    expected = rows.set_index("audio_path")
    found = {}
    for split, name, i, row in tqdm(
        ar.parquet_rows(local), total=len(rows), desc="ArAD"
    ):
        path = f"{name}#row={i}"
        rec = expected.loc[path]
        data = ar.read_audio_bytes(row["audio"])
        check(
            path not in found
            and split == rec.original_split
            and row["label"] == rec.raw_label
            and sha256(data).hexdigest() == rec.content_sha256,
            path,
        )
        wave, sr, ch = ar.decode_audio(data)
        check(
            sr == 16000 and ch == 1 and len(wave) == round(rec.duration_sec * sr), path
        )
        found[path] = pcm_hash(ar.waveform_window(wave, sr, 0))
    check(len(found) == len(rows), "Неполный ArAD")
    return found


def audit_flac(rows, root, journal):
    """Возобновление по пачкам. Ключ учитывает изменение файлов и длительностей."""
    journal.mkdir(parents=True, exist_ok=True)
    found = {}
    for start in tqdm(range(0, len(rows), 256), desc=str(root)):
        batch = rows.iloc[start : start + 256]
        keys = []
        for row in batch.itertuples():
            stat = (root / row.audio_path).stat()
            keys.append(
                (row.audio_path, row.valid_duration_sec, stat.st_size, stat.st_mtime_ns)
            )
        key = sha256(json.dumps(keys).encode()).hexdigest()
        path = journal / (key + ".json")
        if path.exists():
            try:
                data = json.loads(path.read_text())
                if (
                    list(data["files"]) == list(batch.audio_path)
                    and data["digest"]
                    == sha256(json.dumps(data["files"]).encode()).hexdigest()
                ):
                    found.update(data["files"])
                    continue
            except (ValueError, TypeError, KeyError):
                pass
        files = {
            name: pcm_hash(flac_window(root / name, sec)) for name, sec, *_ in keys
        }
        temp = path.with_suffix(".tmp")
        temp.write_text(
            json.dumps(
                {
                    "files": files,
                    "digest": sha256(json.dumps(files).encode()).hexdigest(),
                }
            )
        )
        temp.replace(path)
        found.update(files)
    return found


def isolate(d, hashes):
    """Убрать целиком записи с совпадениями против более защищённой части."""
    d = d.copy()
    d["pcm_sha256"] = d.audio_path.map(hashes)
    check(
        d.pcm_sha256.notna().all()
        and d.groupby("sample_id").split.nunique().eq(1).all(),
        "Неполный аудит или пересечение записей",
    )
    rank = d.split.map({"train": 0, "validation": 1, "test": 2})
    check(rank.notna().all(), "Неизвестная часть")
    conflicts = rank < rank.groupby(d.pcm_sha256).transform("max")
    blocked = d.sample_id.isin(d.loc[conflicts, "sample_id"])
    clean = d[~blocked].copy()
    check(clean.groupby("pcm_sha256").split.nunique().eq(1).all(), "Пересечение PCM")
    train = clean.loc[clean.split == "train"]
    groups = train.groupby(["dataset", "label"])
    check(groups.ngroups == 4, "Отсутствует класс или корпус")
    clean["sampling_weight"] = 0.0
    clean.loc[train.index, "sampling_weight"] = (
        0.25
        / groups.sample_id.transform("nunique")
        / train.groupby("sample_id").segment_id.transform("size")
    )
    return clean, d[blocked]


def audit(d, base, cache, local_arad):
    hashes = audit_arad(d[d.dataset == "ArAD"], local_arad)
    for held, root in [(False, cache), (True, base / "prepared_v1")]:
        rows = d[(d.dataset == "RuASD") & (d.split.eq("test") == held)]
        hashes.update(
            audit_flac(rows, root, base / "combined_dataset_v1" / "audit_pcm16_v1")
        )
    return isolate(d, hashes)


def summary(d):
    return (
        d.groupby(["split", "dataset", "label"])
        .agg(
            sources=("sample_id", "nunique"),
            segments=("segment_id", "size"),
            seconds=("valid_duration_sec", "sum"),
            median_window=("valid_duration_sec", "median"),
            under_25ms=("valid_duration_sec", lambda x: (x < 0.025).sum()),
            weight=("sampling_weight", "sum"),
        )
        .reset_index()
    )


def export(clean, blocked, base, seed, commit):
    """Уникальная публикация. Финальный JSON служит признаком полного запуска."""
    out = base / "combined_dataset_v1" / "runs" / uuid4().hex
    out.mkdir(parents=True)
    for split in ("train", "validation", "test"):
        rows = clean[clean.split == split]
        check(len(rows) > 0, split)
        rows.to_csv(out / f"{split}.csv.gz", index=False)
    blocked.to_csv(out / "excluded.csv.gz", index=False)
    summary(clean).to_csv(out / "summary.csv", index=False)
    sources = clean.drop_duplicates("sample_id")
    sources.groupby(["split", "dataset", "label"]).duration_sec.describe().to_csv(
        out / "durations.csv"
    )
    clean.groupby(
        ["split", "dataset", "label", "subset", "attack_type"]
    ).sample_id.nunique().to_csv(out / "sources.csv")
    config = {
        "commit": commit,
        "seed": seed,
        "inputs": INPUTS,
        "arad_revision": REV,
        "labels": ar.PROJECT_LABELS,
        "rate": 16000,
        "seconds": 4,
        "excluded_sources": blocked.sample_id.nunique(),
        "sha256": {f.name: digest(f) for f in out.iterdir()},
    }
    (out / "complete.json").write_text(json.dumps(config, indent=2))
    return out
