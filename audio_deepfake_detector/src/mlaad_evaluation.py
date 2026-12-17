"""Воспроизведение фиксированного набора №20 и возобновление №19."""

import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm.auto import tqdm

from . import mlaad_preparation as m
from . import rvc_analysis as r

AUDIT = "ecfae8d66454405ab26c013b0c10fd7d"
READY = "440b918cb9104d6f935de52d1e3517e4"
MANIFEST = "c7c0068c2c5c9b1429ab169e0d82717b0d4211d8281b3bba160fdeb59a1741f7"
PAIRS = 921
PINS = {
    "metadata_audit.json": "093b103a832aa3e517cb6bd7668b05921aa822217358d8354b638c46691df085",
    "plan.csv": "919489bda48652711ea4710548c4bdac298725b0c3207923873ebcaf4facefc5",
    "overlap_report.csv": "2a0083ecda0b3b003d5a1fbb0ebbd7af61ad9677a776869d653237ba46d91f66",
    "selection_rules.json": "15e900db4c69055dbb8be93eab2f6e908025705184fc4e3c05bf1b99bc1d465e",
}


def verified_plan(base):
    folder = base / "external_datasets/mlaad_ru_rvc" / AUDIT
    ready = folder / READY
    source = ready / "selected_manifest.csv"
    summary = r.read(ready / "dataset_summary.json")
    if (
        summary["audit"] != AUDIT
        or "DATASET_READY" not in summary["status"]
        or summary["errors"]
        or summary["manifest_sha256"] != MANIFEST
    ):
        raise ValueError("Нет подтверждения DATASET_READY для выбранного аудита")
    for path, h in [(folder / k, v) for k, v in PINS.items()] + [(source, MANIFEST)]:
        if r.sha(path) != h:
            raise ValueError(f"Не совпал SHA-256 файла {path.name}")
    info = r.read(folder / "metadata_audit.json")
    if (
        info["repo"] != m.REPO
        or info["revision"] != m.REV
        or info["errors"]
        or r.read(folder / "selection_rules.json") != m.RULES
    ):
        raise ValueError("Другая ревизия или правила отбора")
    plan = pd.read_csv(folder / "plan.csv", keep_default_na=False)
    overlap = pd.read_csv(folder / "overlap_report.csv", keep_default_na=False)
    files = pd.read_csv(source, keep_default_na=False)
    check_pairs(plan, overlap, files)
    return source, plan, files


def check_pairs(plan, overlap, files):
    allowed = overlap[overlap.reason == ""]
    if (
        len(plan) != PAIRS
        or len(overlap) - len(allowed) != 79
        or set(zip(plan.fake, plan.real)) != set(zip(allowed.fake, allowed.real))
        or set(plan.fake) & set(overlap[overlap.reason != ""].fake)
    ):
        raise ValueError("Состав плана или исключения RuASD изменены")
    ids = {m.digest(k.encode())[:20] for k in plan.real}
    if (
        len(ids) != PAIRS
        or set(files.pair_id) != ids
        or files.file_id.duplicated().any()
        or files.sha256.duplicated().any()
        or files.pcm_sha256.duplicated().any()
        or len(files) != 2 * PAIRS
        or not pd.crosstab(files.pair_id, files.label).eq(1).all().all()
        or set(files.label) != {"REAL", "FAKE"}
    ):
        raise ValueError("Неверный состав пар или дубликаты")
    for x in files.itertuples():
        if (
            x.file_id != x.label + "_" + x.pair_id
            or x.relative_path != f"audio/{x.label}/{x.file_id}.wav"
            or (x.label == "FAKE" and x.attack_type != "RVC")
        ):
            raise ValueError("Неверные ID, пути или метки")


def validate_local(root, files, old):
    if r.sha(root / "manifest.csv") != MANIFEST:
        raise ValueError("SHA-256 локального manifest.csv отличается от аудита №20")
    if {
        p.relative_to(root).as_posix()
        for p in (root / "audio").rglob("*")
        if p.is_file()
    } != set(files.relative_path):
        raise ValueError("Лишние либо отсутствующие аудиофайлы")
    rows = r.validate_manifest(root, set(old.sha256))
    if (
        rows.sha256.tolist() != files.sha256.tolist()
        or not np.allclose(
            rows.duration_seconds, files.duration_seconds, rtol=0, atol=1e-7
        )
        or not rows.sample_rate.eq(
            files.label.map({"REAL": 16000, "FAKE": 22050})
        ).all()
        or any(sf.info(p).channels != 1 for p in rows.audio_path)
    ):
        raise ValueError("Хеш, длительность, каналы или частота WAV отличаются от №20")
    return rows


def restore(base, root, old, token, enabled=True):
    source, plan, files = verified_plan(base)
    if root.is_symlink() or any(
        (root / p).is_symlink() for p in ("audio", "audio/REAL", "audio/FAKE")
    ):
        raise ValueError("Недопустимая ссылка в каталоге набора")
    if (root / "manifest.csv").exists() and r.sha(root / "manifest.csv") != MANIFEST:
        raise ValueError(
            "Другой или повреждённый manifest.csv. Проверьте локальный каталог."
        )
    if (root / "manifest.csv").exists() and all(
        (root / x.relative_path).is_file() and r.sha(root / x.relative_path) == x.sha256
        for x in files.itertuples()
    ):
        return validate_local(root, files, old)
    if not enabled:
        raise ValueError("Набор отсутствует или повреждён, включите восстановление")
    work = root.parent / "mlaad_ru_rvc" / PINS["plan.csv"]
    work.mkdir(parents=True, exist_ok=True)
    log = base / "external_datasets/mlaad_ru_rvc/restores" / uuid4().hex
    log.mkdir(parents=True)
    status = dict(audit=AUDIT, status=[], errors=[])
    hashes = files.set_index("file_id").sha256
    keys = {
        label + "_" + m.digest(x.real.encode())[:20]: key
        for x in plan.itertuples()
        for label, key in [("REAL", x.real), ("FAKE", x.fake)]
    }
    paths = m.download_plan(
        plan,
        work,
        root,
        log,
        token,
        status,
        lambda: m.dump(log / "status.json", status),
        {key: hashes[i] for i, key in keys.items()},
    )
    for x in files.itertuples():
        target = root / x.relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink():
            raise ValueError("Ссылка вместо WAV")
        if not target.exists() or r.sha(target) != x.sha256:
            tmp = target.with_suffix("." + uuid4().hex)
            tmp.hardlink_to(paths[keys[x.file_id]])
            tmp.replace(target)
    tmp = root / "manifest.part"
    tmp.write_bytes(source.read_bytes())
    if r.sha(tmp) != MANIFEST:
        raise ValueError("Изменился исходный manifest на Drive")
    tmp.replace(root / "manifest.csv")
    rows = validate_local(root, files, old)
    m.dump(log / "status.json", dict(status="DATASET_READY", manifest=MANIFEST))
    return rows


def resume(rows, config, parent, predict):
    """Один атомарный JSON с контрольной суммой на каждую завершённую запись."""
    identity = {
        k: v
        for k, v in config.items()
        if k not in ("timestamp", "device", "experiment_id")
    }
    experiment = m.digest(json.dumps(identity, sort_keys=True).encode())
    config["experiment_id"] = experiment
    folder = parent / "progress" / experiment
    folder.mkdir(parents=True, exist_ok=True)
    m.dump(folder / "config.json", identity)

    def load(row):
        path = folder / (row.file_id + ".json")
        if path.exists():
            data = r.read(path)
            body = data["body"]
            if (
                m.digest(json.dumps(body, sort_keys=True).encode()) != data["sha256"]
                or body["experiment"] != experiment
                or body["file"]["sha256"] != row.sha256
                or body["file"]["file_id"] != row.file_id
                or body["file"]["true_label"] != row.true_label
                or len(body["segments"]) != body["file"]["n_segments"]
            ):
                raise ValueError("Повреждён журнал прогресса " + row.file_id)
            return body

    done = {row.file_id: load(row) for row in rows.itertuples()}
    print(
        "Всего", len(rows), "уже обработано", sum(v is not None for v in done.values())
    )
    for i, row in enumerate(
        tqdm(rows.itertuples(), total=len(rows), desc="XLS-R MLAAD")
    ):
        if done[row.file_id] is not None:
            continue
        f, s = predict(rows.iloc[[i]])
        body = dict(
            experiment=experiment,
            file=f.to_dict("records")[0],
            segments=s.to_dict("records"),
        )
        m.dump(
            folder / (row.file_id + ".json"),
            dict(body=body, sha256=m.digest(json.dumps(body, sort_keys=True).encode())),
        )
        done[row.file_id] = load(row)
    return pd.DataFrame([v["file"] for v in done.values()]), pd.DataFrame(
        [x for v in done.values() for x in v["segments"]]
    )


def report(out, files, config):
    for key in ["book", "true_class"]:
        pd.DataFrame(
            [dict(group=k, count=len(g), **r.metrics(g)) for k, g in files.groupby(key)]
        ).to_csv(out / (key + "_metrics.csv"), index=False, na_rep="N/A")
    pd.DataFrame(
        {
            "file_id": files.file_id,
            "sha256": files.sha256,
            "experiment": config["experiment_id"],
        }
    ).to_csv(out / "progress.csv", index=False)
    metrics = r.metrics(files)
    with (out / "diagnostic_analysis.md").open("a") as stream:
        stream.write(f"""
## MLAAD RU RVC · XLS-R ArAD, эпоха 13

Верно REAL {metrics["tn"]}/921, обнаружено RVC {metrics["tp"]}/921.
Прогресс на Drive хранится в progress/{config["experiment_id"]}.

REAL записаны при 16 кГц, FAKE при 22 050 Гц. Оба класса проходят один путь обработки
с приведением к моно и 16 кГц, окнами 4 с, маской и усреднением вероятностей.
Возможны признаки источника, кодирования и исходной полосы частот. Разделить их влияние
и эффект RVC по этой оценке нельзя.

921 пара относится к трём исходным чтецам и восьми произведениям. Группы speaker_id
обозначают чтецов оригиналов, включая связанные подделки. Независимость по голосам
не подтверждена. Бутстреп по трём чтецам нестабилен. Файлы и сегменты внутри групп зависимы.
""")
