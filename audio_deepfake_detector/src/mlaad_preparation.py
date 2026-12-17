"""Подготовка пар MLAAD и M-AILABS без загрузки моделей."""

import csv
import hashlib
import io
import json
import re
import shutil
import tarfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from uuid import uuid4

import numpy as np
import pandas as pd
import requests
from urllib3.exceptions import HTTPError as StreamError
import soundfile as sf
from scipy.signal import resample_poly
from tqdm.auto import tqdm

from .rvc_analysis import sha, validate_manifest

REPO = "mueller91/MLAAD"
REV = "d7a7baa1300ad0170ad9b3dde7ea4f6f0cd1369f"
PREFIX = "fake/ru/RVC/"
ARCHIVE = "https://ics.tau-ceti.space/data/Training/stt_tts/ru_RU.tgz"
HELP = (
    "Откройте https://huggingface.co/datasets/mueller91/MLAAD, примите условия, "
    "создайте read-токен, добавьте HF_TOKEN в секреты Colab и разрешите доступ блокноту."
)
RULES = dict(
    seed=42,
    max_pairs=1000,
    min_seconds=0.5,
    min_rms=0.0001,
    silence_threshold=0.001,
    max_silence=0.95,
    max_reader_share=0.5,
    order="случайная перестановка, один оригинал, исключение всей пары при совпадении",
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def safe(value):
    path = PurePosixPath(value)
    if (
        not value
        or not path.name
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in value
        or ":" in value
    ):
        raise ValueError("Небезопасный путь")
    return path


def original(value):
    p = safe(value)
    if "ru_RU" in p.parts:
        p = PurePosixPath(*p.parts[p.parts.index("ru_RU") :])
    elif p.parts[0] == "by_book":
        p = PurePosixPath("ru_RU") / p
    if (
        p.parts[:2] != ("ru_RU", "by_book")
        or p.suffix.lower() != ".wav"
        or len(p.parts) < 6
    ):
        raise ValueError("Неоднозначный original_file")
    return p


def parse(data):
    for enc in (
        "utf-8-sig",
        "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "cp1251",
    ):
        try:
            text = data.decode(enc)
            break
        except UnicodeError:
            continue
    else:
        raise ValueError("Неизвестная кодировка")
    for sep in "|;,\t":
        cols = next(csv.reader(io.StringIO(text), delimiter=sep))
        if {"path", "original_file", "language"} <= set(cols):
            if len(set(cols)) != len(cols):
                raise ValueError("Повторы полей")
            df = pd.read_csv(
                io.StringIO(text), sep=sep, dtype=str, keep_default_na=False
            )
            if not isinstance(df.index, pd.RangeIndex) or df.empty:
                raise ValueError("Повреждён CSV")
            return df, enc, sep
    raise ValueError("Проверьте разделитель и поля path, original_file, language")


def history(base, v1):
    paths = [
        base / "ruasd_final_manifest.csv",
        base / "prepared_v1/ruasd_segments_manifest.csv",
        base / "training_arad_xlsr_v1/runs/xlsr_arad_frozen_v1/derived_manifest.csv",
        v1,
    ]
    keys, hashes, counts = {}, set(), {}
    for p in paths:
        if not p.is_file():
            counts[p.name] = "недоступен"
            continue
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
        counts[p.name] = dict(rows=len(df), sha256=sha(p))
        for col in ("content_sha256", "sha256", "pcm_sha256"):
            if col in df:
                hashes.update(df[col].str.lower())
        if "subset" in df:
            mail = df[df.subset.str.upper() == "M-AILABS"].drop_duplicates("sample_id")
            counts[p.name]["M-AILABS"] = mail.split.value_counts().to_dict()
            for r in mail.itertuples():
                keys[r.sample_id.removeprefix("raw_real_M-AILABS_").lower()] = r.split
    if not v1.is_file() or len(set(pd.read_csv(v1).sha256)) != 8:
        raise ValueError("Не найдены восемь хешей v1")
    return keys, hashes, counts


def inventory(df, wav, keys):
    rows = []
    for row in df.to_dict("records"):
        path = safe(row["path"].strip())
        name = path.name
        if str(path) not in (name, "RVC/" + name, "ru/RVC/" + name, PREFIX + name):
            raise ValueError("Неожиданный путь MLAAD")
        fields = " ".join(
            row.get(c, "")
            for c in ("model_name", "architecture", "generator", "attack_type")
        ).lower()
        reason = ""
        if (
            row["language"].strip().lower() not in ("ru", "russian", "ru_ru", "rus")
            or row.get("is_original_language", "").lower() in ("false", "0", "no")
            or re.search(r"tts|seed.?vc|openvoice", fields)
            or (fields.strip() and not re.search(r"\brvc|retrieval.based", fields))
            or row.get("label", "").lower() in ("real", "bonafide", "genuine")
        ):
            reason = "проверить язык или метод"
        try:
            real = original(row["original_file"].strip())
        except ValueError:
            rows.append(
                dict(
                    fake=PREFIX + name,
                    real="",
                    reader="",
                    book="",
                    overlap="неизвестно",
                    split="",
                    reason="нет точного пути REAL",
                )
            )
            continue
        split = keys.get(real.stem.lower()) or keys.get(path.stem.lower())
        if path.stem.lower() != real.stem.lower():
            reason = "расхождение идентификаторов, нужна сверка"
        reader = real.parts[3] if real.parts[2] in ("male", "female") else ""
        book = real.parts[4]
        same_book = real.stem.lower().rsplit("_s", 1)[0] in {
            k.rsplit("_s", 1)[0] for k in keys
        }
        rows.append(
            dict(
                fake=PREFIX + name,
                real=str(real),
                reader=reader,
                book=book,
                overlap="вероятное"
                if split
                else "общая книга"
                if same_book
                else "нет совпадения ID"
                if keys
                else "неизвестно",
                split=split or "",
                reason=reason or ("RuASD" if split else ""),
            )
        )
    result = pd.DataFrame(rows)
    if result.fake.duplicated().any() or set(result.fake) != set(wav):
        raise ValueError("Повтор или расхождение строк meta.csv и WAV")
    return result


def select(df):
    pool = df[df.reason == ""].sample(frac=1, random_state=42).drop_duplicates("real")
    known = pool[pool.reader != ""]
    if len(known):
        counts = known.reader.value_counts()
        if len(counts) < 2 and len(known) > len(pool) / 2:
            raise ValueError("Недостаточно разных чтецов для ограничения 50%")
        top = counts.index[0]
        other = pool[pool.reader != top]
        pool = pd.concat([other, pool[pool.reader == top].head(len(other))])
    if pool.empty:
        raise ValueError("Нет подтверждаемых пар")
    return pool.head(1000).reset_index(drop=True)


def retry(fn):
    for attempt in range(3):
        try:
            return fn()
        except (
            requests.RequestException,
            StreamError,
            EOFError,
            tarfile.ReadError,
            ConnectionError,
            TimeoutError,
        ) as e:
            if attempt == 2 or getattr(
                getattr(e, "response", None), "status_code", 0
            ) in (401, 403, 404):
                raise
            time.sleep(2**attempt)


def audit(base, token, v1):
    import huggingface_hub as hf

    if not token:
        raise PermissionError(HELP)
    out = base / "external_datasets/mlaad_ru_rvc" / uuid4().hex
    out.mkdir(parents=True)
    try:
        api = hf.HfApi(token=token)
        if api.dataset_info(REPO, revision=REV, expand=["sha"]).sha != REV:
            raise ValueError("revision")
        entries = list(
            api.list_repo_tree(
                REPO, repo_type="dataset", revision=REV, path_in_repo=PREFIX.rstrip("/")
            )
        )
        wav = {e.path: e.size for e in entries if e.path.endswith(".wav")}
        lfs = {
            e.path: e.lfs.sha256
            for e in entries
            if getattr(e, "lfs", None) and re.fullmatch("[a-fA-F0-9]{64}", e.lfs.sha256)
        }
        meta = Path(
            hf.hf_hub_download(
                REPO,
                PREFIX + "meta.csv",
                repo_type="dataset",
                revision=REV,
                token=token,
            )
        )
    except Exception:
        raise PermissionError("Проверьте API, ревизию и доступ. " + HELP) from None
    shutil.copyfile(meta, out / "meta.csv")
    keys, hashes, sources = history(base, v1)
    info = dict(
        repo=REPO,
        revision=REV,
        date=datetime.now(timezone.utc).isoformat(),
        hf=hf.__version__,
        count=len(wav),
        bytes=sum(wav.values()),
        meta_sha256=sha(out / "meta.csv"),
        history=sources,
        status=[],
        independence="не подтверждена",
        errors=[],
    )
    dump(out / "selection_rules.json", RULES)
    try:
        df, enc, sep = parse(meta.read_bytes())
        info.update(
            encoding=enc,
            delimiter=sep,
            columns=list(df),
            rows=len(df),
            empty=df.eq("").sum().to_dict(),
            distinct=df.nunique().to_dict(),
            values={
                k: df[k].value_counts().to_dict()
                for k in [
                    "architecture",
                    "model_name",
                    "language",
                    "is_original_language",
                ]
                if k in df
            },
        )
        if len(wav) != 1000 or sum(wav.values()) != 412197308:
            raise ValueError("Количество или размер WAV отличается от исследования")
        info.update(
            duplicate_paths=int(df.path.duplicated().sum()),
            unique_originals=df.original_file.nunique(),
        )
        inv = inventory(df, wav, keys)
        inv.to_csv(out / "source_inventory.csv", index=False)
        inv[["fake", "real", "overlap", "split", "reason"]].to_csv(
            out / "overlap_report.csv", index=False
        )
        info.update(
            books=inv.book.nunique(),
            readers=inv.reader.replace("", np.nan).nunique(),
            overlaps=inv.overlap.value_counts().to_dict(),
            excluded=inv.reason.value_counts().to_dict(),
        )
        info["status"].append("METADATA_AUDITED")
        chosen = select(inv)
        chosen["bytes"] = chosen.fake.map(wav)
        chosen["expected_sha256"] = chosen.fake.map(lfs).fillna("")
        chosen.to_csv(out / "plan.csv", index=False)
        info.update(plan_sha256=sha(out / "plan.csv"), pairs=len(chosen))
        if not keys or not {"train", "validation", "test_unseen"} <= set(keys.values()):
            raise ValueError("Не удалось проверить все разделы RuASD")
    except Exception as exc:
        info["errors"].append(str(exc))
    dump(out / "metadata_audit.json", info)
    (out / "audit.md").write_text(
        "# Предварительный аудит\n\nСуществование оригиналов проверяется только при чтении TGZ. "
        "Общая книга не доказывает совпадение записи. Идентификаторы чтецов доступны лишь для одиночных каталогов. "
        "Независимость по дикторам не установлена.\n\n"
        + json.dumps(info, ensure_ascii=False, indent=2)
    )
    print(out, info)
    return out


def space(folder, needed=0):
    free = shutil.disk_usage(folder).free
    if free < needed + 2**30:
        raise OSError("Мало места в Colab, нужен резерв 1 ГиБ")
    return free


def quality(path):
    signal, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(signal) or not np.isfinite(signal).all():
        raise ValueError("пустой или некорректный WAV")
    wave = signal.mean(axis=1)
    silence = float(np.mean(abs(wave) < 0.001))
    pcm = resample_poly(wave, 16000, rate)
    reason = (
        "короткий"
        if len(wave) / rate < 0.5
        else "тихий"
        if np.sqrt(np.mean(wave**2)) < 0.0001
        else "тишина"
        if silence > 0.95
        else ""
    )
    return dict(
        sha256=sha(path),
        pcm_sha256=digest(
            np.clip(np.rint(pcm * 32767), -32768, 32767).astype("<i2").tobytes()
        ),
        duration_seconds=len(wave) / rate,
        sample_rate=rate,
        channels=signal.shape[1],
        silence=silence,
        reason=reason,
    )


def unpack(stream, wanted, store):
    seen = set()
    import gzip

    with (
        gzip.GzipFile(fileobj=stream, mode="rb") as archive,
        tarfile.open(fileobj=archive, mode="r|") as tar,
    ):
        for member in tar:
            if member.name in (".", "./") and member.isdir():
                continue
            key = str(safe(member.name))
            if key not in wanted:
                continue
            if (
                not member.isfile()
                or member.issym()
                or member.islnk()
                or key in seen
                or not 0 < member.size <= 64 * 2**20
            ):
                raise ValueError("Опасный или повторный элемент TGZ")
            seen.add(key)
            with tar.extractfile(member) as source:
                store(key, source, member.size)
        while archive.read(1024 * 1024):
            pass
    return seen


def plots(data, excluded, out):
    import matplotlib.pyplot as plt

    for key, title in [
        ("label", "Баланс классов"),
        ("duration_seconds", "Длительность, с"),
        ("sample_rate", "Частота, Гц"),
        ("reader", "Исходные чтецы"),
        ("book", "Произведения"),
        ("excluded", "Причины исключения пар"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
        if key == "duration_seconds":
            for label, g in data.groupby("label"):
                ax.hist(g[key], bins=20, label=label, alpha=0.6)
            ax.legend()
        else:
            counts = (
                pd.Series(excluded, dtype=int)
                if key == "excluded"
                else data[key].replace("", "неизвестно").value_counts()
            )
            if len(counts):
                counts.plot.bar(ax=ax, rot=35)
        ax.set_title(title)
        fig.savefig(out / (key + ".png"))
        plt.close(fig)


def prepare(base, audit_dir, token, v1, local=Path("/content/datasets")):

    info = json.loads((audit_dir / "metadata_audit.json").read_text())
    keys, hashes, sources = history(base, v1)
    if (
        info["errors"]
        or info["revision"] != REV
        or info["history"] != sources
        or not keys
        or info["plan_sha256"] != sha(audit_dir / "plan.csv")
        or info["meta_sha256"] != sha(audit_dir / "meta.csv")
        or json.loads((audit_dir / "selection_rules.json").read_text()) != RULES
    ):
        raise ValueError("Требуется повторить аудит A")
    plan = pd.read_csv(
        audit_dir / "plan.csv",
        keep_default_na=False,
        dtype={"reader": str, "book": str},
    )
    previous = list(audit_dir.glob("*/selected_manifest.csv"))
    expected = {}
    if previous:
        confirmed = pd.read_csv(previous[0], dtype=str, keep_default_na=False)
        ids = set(confirmed.pair_id)
        plan = plan[plan.real.map(lambda name: digest(name.encode())[:20]).isin(ids)]
        if len(plan) != len(ids) or len(confirmed) != 2 * len(ids):
            raise ValueError("Состав сохранённого набора не совпадает с планом")
        expected = dict(zip(confirmed.file_id, confirmed.sha256))
    out = audit_dir / uuid4().hex
    out.mkdir()
    print("Журнал", out)
    work = local / "mlaad_ru_rvc" / info["plan_sha256"]
    work.mkdir(parents=True, exist_ok=True)
    root = local / "external_test_v2"
    stage = work / uuid4().hex
    stage.mkdir()
    summary = dict(
        status=["METADATA_AUDITED"],
        independence="не подтверждена",
        audit=audit_dir.name,
        free_before=space(work),
        errors=[],
    )

    def save():
        dump(out / "dataset_summary.json", summary)

    save()
    paths = download_plan(plan, work, root, out, token, summary, save)
    excluded = Counter(pd.read_csv(audit_dir / "overlap_report.csv").reason.dropna())
    report, valid = [], []
    for r in tqdm(plan.itertuples(), total=len(plan), desc="Контроль пар"):
        pair = digest(r.real.encode())[:20]
        members = []
        for label, key in [("REAL", r.real), ("FAKE", r.fake)]:
            try:
                q = quality(paths[key])
            except (RuntimeError, ValueError):
                q = dict(reason="ошибка декодирования")
            if expected and q.get("sha256") != expected[label + "_" + pair]:
                raise ValueError("Хеш восстановленного WAV не совпал с Drive")
            if not q["reason"] and {q["sha256"], q["pcm_sha256"]} & hashes:
                q["reason"] = "совпадение SHA-256"
            members.append(
                dict(
                    pair_id=pair,
                    label=label,
                    key=key,
                    book=r.book,
                    reader=digest(r.reader.encode())[:12] if r.reader else "",
                    **q,
                )
            )
        report.extend(members)
        reason = next((x["reason"] for x in members if x["reason"]), "")
        if not reason and members[0]["pcm_sha256"] == members[1]["pcm_sha256"]:
            reason = "одинаковый сигнал пары"
        if reason:
            excluded[reason] += 1
            for x in members:
                x["excluded_pair"] = reason
            continue
        for x in members:
            hashes.update([x["sha256"], x["pcm_sha256"]])
            valid.append(x)
    pd.DataFrame(report).to_csv(out / "audio_quality_report.csv", index=False)
    summary.update(exclusions=dict(excluded), free_after=space(work))
    pd.DataFrame(report)[["pair_id", "label", "reason"]].to_csv(
        out / "overlap_report.csv", index=False
    )
    summary["status"].append("OVERLAP_CHECKED")
    save()
    if not valid:
        raise ValueError("Нет пригодных пар")
    data = pd.DataFrame(valid)
    counts = data.reader.value_counts(normalize=True)
    if counts.drop("", errors="ignore").max() > 0.5:
        raise ValueError("После проверок один чтец даёт более половины записей")
    for label in ("REAL", "FAKE"):
        (stage / "audio" / label).mkdir(parents=True)
    data["file_id"] = data.label + "_" + data.pair_id
    data["relative_path"] = "audio/" + data.label + "/" + data.file_id + ".wav"
    data["source_dataset"] = data.label.map({"REAL": "M-AILABS", "FAKE": "MLAAD"})
    data["attack_type"] = data.label.map({"REAL": "", "FAKE": "RVC"})
    data["speaker_id"] = data.reader.where(data.label == "REAL", "")
    for row in data.itertuples():
        (stage / row.relative_path).hardlink_to(paths[row.key])
    manifest = data.drop(columns=["key", "reason"])
    manifest.to_csv(stage / "manifest.csv", index=False)
    checked = validate_manifest(stage, set(pd.read_csv(v1).sha256))
    if checked.sha256.tolist() != data.sha256.tolist():
        raise ValueError("Не совпали хеши")
    if expected:
        if expected != dict(zip(data.file_id, data.sha256)):
            raise ValueError(
                "Набор изменился относительно сохранённого. Начните новый аудит."
            )
    shutil.copyfile(stage / "manifest.csv", out / "selected_manifest.csv")
    plots(data, excluded, out)
    if root.exists():
        if not (root / ".mlaad").exists():
            raise FileExistsError(
                "Существующий набор v2 сохранён. Выберите другую локальную папку."
            )
        root.rename(local / ("external_test_v2_backup_" + uuid4().hex))
    (stage / ".mlaad").write_text(out.name)
    stage.rename(root)
    summary.update(
        counts=data.label.value_counts().to_dict(),
        manifest_sha256=sha(root / "manifest.csv"),
        rates=data.sample_rate.value_counts().to_dict(),
        channels=data.channels.value_counts().to_dict(),
        sources=data.source_dataset.value_counts().to_dict(),
        books=data.book.value_counts().to_dict(),
        readers=data.reader.value_counts().to_dict(),
        free_after=space(work),
    )
    summary["status"].append("DATASET_READY")
    save()
    (out / "audit.md").write_text(
        "# Готовность для №19\n\nПроверены точные пути, SHA доступных файлов и нормализованный PCM внутри набора. "
        "Ранее использованные исходники доступны не полностью. Независимость по дикторам не доказана.\n\n"
        + json.dumps(summary, ensure_ascii=False, indent=2)
    )
    print(root, summary)
    return out


def download_plan(plan, work, root, out, token, summary, save, required=None):
    """Общий загрузчик №19 и №20. Проверенные локальные файлы имеют приоритет."""
    from huggingface_hub import hf_hub_url

    paths = {
        key: work / (digest(key.encode()) + ".wav") for key in [*plan.real, *plan.fake]
    }
    remote = dict(zip(plan.fake, plan.get("expected_sha256", [""] * len(plan))))
    remote.update(required or {})
    if required:
        for row in plan.itertuples():
            pair = digest(row.real.encode())[:20]
            for label, key in [("REAL", row.real), ("FAKE", row.fake)]:
                source = root / "audio" / label / (label + "_" + pair + ".wav")
                if (
                    source.is_file()
                    and not source.is_symlink()
                    and sha(source) == required[key]
                ):
                    if not paths[key].exists():
                        paths[key].hardlink_to(source)
                    if sha(paths[key]) == required[key]:
                        paths[key].with_suffix(".sha256").write_text(required[key])
    log = out / "download_log.csv"

    def event(key, status):
        with log.open("a", newline="") as f:
            writer = csv.writer(f)
            if not f.tell():
                writer.writerow(["source", "status"])
            writer.writerow([key, status])

    def cached(key):
        p = paths[key]
        receipt = p.with_suffix(".sha256")
        if not p.is_file() or not receipt.exists():
            return False
        checksum = sha(p)
        return checksum == receipt.read_text() and checksum == (
            remote.get(key) or checksum
        )

    def store(key, stream, size):
        p = paths[key]
        if cached(key):
            return
        space(work, size)
        tmp = p.with_suffix(".part")
        with tmp.open("wb") as f:
            shutil.copyfileobj(stream, f)
        if tmp.stat().st_size != size:
            raise EOFError("Неполный файл")
        if remote.get(key) and sha(tmp) != remote[key]:
            raise EOFError("Не совпала контрольная сумма Hugging Face")
        tmp.replace(p)
        p.with_suffix(".sha256").write_text(sha(p))
        event(key, "получен")

    missing = {k for k in plan.real if not cached(k)}
    for k in paths:
        if cached(k):
            event(k, "проверен локально")
    pending = [r for r in plan.itertuples() if not cached(r.fake)]
    if pending and callable(token):
        token = token()
    space(work, sum(r.bytes for r in pending) + len(missing) * 1024**2)

    def extract():
        with requests.get(ARCHIVE, stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            stream = response.raw
            found = unpack(stream, missing, store)

            if found != missing:
                raise EOFError(
                    f"Нет точного соответствия для {len(missing - found)} REAL"
                )

    validated_archive = work / "archive_verified"
    if missing:
        try:
            with requests.head(ARCHIVE, allow_redirects=True, timeout=30) as header:
                header.raise_for_status()
                if int(header.headers.get("Content-Length", 0)) != 3867126697:
                    raise ValueError(
                        "Размер официального архива изменился. Проверьте источник."
                    )
            retry(extract)
            validated_archive.write_text(ARCHIVE)
        except Exception as exc:
            summary["errors"].append(str(exc))
            save()
            raise
    summary["status"].append("SOURCE_MATCHED")
    save()

    def fetch(key, size):
        with requests.get(
            hf_hub_url(REPO, key, repo_type="dataset", revision=REV),
            headers={"Authorization": "Bearer " + token},
            stream=True,
            timeout=(15, 90),
        ) as response:
            response.raise_for_status()
            store(key, response.raw, size)

    for r in tqdm(plan.itertuples(), total=len(plan), desc="MLAAD RVC"):
        if not cached(r.fake):
            try:
                retry(lambda: fetch(r.fake, r.bytes))
            except Exception:
                event(r.fake, "ошибка")
                summary["errors"].append(r.fake)
                save()
                raise RuntimeError(
                    "Ошибка загрузки. Проверьте доступ и повторите этап B."
                ) from None
    summary["status"].append("AUDIO_DOWNLOADED")
    save()
    return paths
