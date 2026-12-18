"""Подготовка ArAD из официальных Parquet без запуска обучения и извлечения WAV."""

from __future__ import annotations

from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
from math import ceil
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

REPO_ID = "DeepFake-Audio-Rangers/Arabic_Audio_Deepfake"
API_URL = f"https://huggingface.co/api/datasets/{REPO_ID}"
CARD_URL = f"https://huggingface.co/datasets/{REPO_ID}/raw/main/README.md"
SOURCE_LABELS = {0: "fake", 1: "real"}
PROJECT_LABELS = {"real": 0, "fake": 1}
REQUIRED_COLUMNS = ("sample_id", "audio_path", "label", "speaker_id", "source_dataset",
                    "generator_id", "attack_type", "language", "split", "duration_sec",
                    "sample_rate", "source_recording_id")


def official_snapshot(revision: str | None = None) -> dict:
    """Прочитать текущую карточку и список файлов только через официальный HF API."""
    def read(url: str):
        request = urllib.request.Request(url, headers={"User-Agent": "VKR-ArAD-audit/1.0"})
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)
    info = read(f"{API_URL}/revision/{revision}" if revision else API_URL)
    if revision and info["sha"] != revision:
        raise ValueError("Другая ревизия ArAD")
    revision = info["sha"]
    tree = read(f"{API_URL}/tree/{revision}?recursive=true&expand=true")
    features = info["cardData"]["dataset_info"]["features"]
    label_feature = next(item for item in features if item["name"] == "label")
    labels = label_feature["dtype"]["class_label"]["names"]
    if {int(k): v for k, v in labels.items()} != SOURCE_LABELS:
        raise ValueError(f"Метки ArAD изменились: {labels}; подготовка остановлена")
    files = {}
    for item in tree:
        path = item.get("path", "")
        if path.startswith("data/") and path.endswith(".parquet"):
            files[path] = {"size": int(item["size"]),
                           "sha256": item.get("lfs", {}).get("oid")}
    if not files or not any("/train-" in p for p in files) or not any("/test-" in p for p in files):
        raise ValueError("Официальные train/test Parquet ArAD не найдены")
    return {"repo_id": REPO_ID, "revision": revision, "files": files,
            "splits": info["cardData"]["dataset_info"]["splits"],
            "source_labels": SOURCE_LABELS, "license": info["cardData"].get("license")}


def required_bytes(root: Path, snapshot: dict, *, include_test: bool = True) -> int:
    """Оценить объём ещё отсутствующих файлов, используя только размеры."""
    files = selected_files(snapshot, include_test=include_test)
    return sum(meta["size"] for name, meta in files.items()
               if not (root / name).is_file() or (root / name).stat().st_size != meta["size"])


def selected_files(snapshot: dict, *, include_test: bool = True) -> dict:
    return {name: meta for name, meta in snapshot["files"].items()
            if include_test or "/train-" in name}


def verify_download(root: Path, snapshot: dict, *, include_test: bool = True,
                    sha256_check: bool = False) -> dict:
    """Сверить локальные файлы с размерами и при запросе SHA-256 LFS."""
    checked = 0
    total = 0
    for name, meta in selected_files(snapshot, include_test=include_test).items():
        path = root / name
        if not path.is_file() or path.stat().st_size != meta["size"]:
            raise ValueError(f"Отсутствует или неполный Parquet: {name}")
        if sha256_check:
            if not meta.get("sha256"):
                raise ValueError(f"Официальный SHA-256 отсутствует: {name}")
            digest = sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != meta["sha256"]:
                raise ValueError(f"SHA-256 не совпадает: {name}")
        checked += 1
        total += meta["size"]
    return {"files": checked, "bytes": total, "sha256_checked": sha256_check}


def download_arad(root: Path, snapshot: dict, *, include_test: bool = True,
                  reserve_bytes: int = 1024**3) -> dict:
    """Скачать только официальные Parquet конкретной ревизии в локальный Colab."""
    import shutil
    from huggingface_hub import snapshot_download
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < required_bytes(root, snapshot, include_test=include_test) + reserve_bytes:
        raise OSError("Недостаточно локального места для ArAD и резерва")
    names = list(selected_files(snapshot, include_test=include_test))
    snapshot_download(repo_id=REPO_ID, repo_type="dataset", revision=snapshot["revision"],
                      local_dir=root, allow_patterns=names + ["README.md"],
                      max_workers=2)
    result = verify_download(root, snapshot, include_test=include_test, sha256_check=True)
    (root / "arad_snapshot.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    return result


def normalize_label(raw_label: int, source_labels: dict[int, str]) -> tuple[str, int]:
    """Явно перевести 0=fake, 1=real ArAD в REAL=0, FAKE=1 проекта."""
    if source_labels != SOURCE_LABELS or raw_label not in source_labels:
        raise ValueError("Схема меток ArAD не подтверждена")
    label = source_labels[raw_label]
    return label, PROJECT_LABELS[label]


def parquet_rows(root: Path, *, splits: tuple[str, ...] = ("train", "test")):
    """Итерировать сырые строки Parquet без экспорта тысяч WAV."""
    import pyarrow.parquet as pq
    for split in splits:
        for path in sorted((root / "data").glob(f"{split}-*.parquet")):
            relative = path.relative_to(root).as_posix()
            parquet = pq.ParquetFile(path)
            offset = 0
            for table in parquet.iter_batches(batch_size=32, columns=["audio", "label"]):
                for index, row in enumerate(table.to_pylist()):
                    yield split, relative, offset + index, row
                offset += len(table)


def read_audio_bytes(audio: dict) -> bytes:
    payload = audio.get("bytes")
    if not isinstance(payload, bytes) or not payload:
        raise ValueError("Parquet не содержит аудиобайты; путь из исходного корпуса не подставляем")
    return payload


def decode_audio(payload: bytes) -> tuple[np.ndarray, int, int]:
    """Прочитать реальное аудио и вернуть mono waveform, частоту и число каналов."""
    import soundfile as sf
    wave, rate = sf.read(BytesIO(payload), dtype="float32", always_2d=True)
    if not len(wave) or not np.isfinite(wave).all() or rate <= 0:
        raise ValueError("Некорректное аудио ArAD")
    return wave.mean(axis=1).astype(np.float32), int(rate), wave.shape[1]


def load_parquet_audio(root: Path, audio_path: str) -> tuple[np.ndarray, int, int]:
    """Декодировать одну строку ArAD, не раскрывая весь Parquet в память."""
    import pyarrow.parquet as pq
    location, row_text = audio_path.rsplit("#row=", 1)
    index = int(row_text)
    if index < 0 or not location.startswith("data/") or ".." in Path(location).parts:
        raise ValueError("Недопустимый audio_path ArAD")
    parquet = pq.ParquetFile(Path(root) / location)
    offset = 0
    for group in range(parquet.num_row_groups):
        count = parquet.metadata.row_group(group).num_rows
        if offset <= index < offset + count:
            batch_number, within_batch = divmod(index - offset, 32)
            batches = parquet.iter_batches(batch_size=32, row_groups=[group], columns=["audio"])
            for _ in range(batch_number):
                next(batches)
            audio = next(batches)["audio"][within_batch].as_py()
            return decode_audio(read_audio_bytes(audio))
        offset += count
    raise IndexError(f"Строка Parquet отсутствует: {audio_path}")


def scan_arad(root: Path, snapshot: dict, *, splits: tuple[str, ...] = ("train", "test")) -> pd.DataFrame:
    """Собрать реальные технические свойства каждого файла без изменения аудио."""
    rows = []
    for split, relative, index, raw in parquet_rows(root, splits=splits):
        label, binary = normalize_label(int(raw["label"]), SOURCE_LABELS)
        payload = read_audio_bytes(raw["audio"])
        waveform, rate, channels = decode_audio(payload)
        import soundfile as sf
        info = sf.info(BytesIO(payload))
        rows.append({"sample_id": f"arad:{split}:{relative.rsplit('/', 1)[-1]}:{index}",
                     "audio_path": f"{relative}#row={index}", "raw_label": int(raw["label"]),
                     "label": label, "label_id": binary, "speaker_id": "UNKNOWN",
                     "source_dataset": "ArAD", "generator_id": "UNKNOWN",
                     "attack_type": "RVC" if label == "fake" else "bonafide", "language": "ar",
                     "split": split, "duration_sec": len(waveform) / rate, "sample_rate": rate,
                     "channels": channels, "format": info.format, "subtype": info.subtype,
                     "rms": float(np.sqrt(np.mean(np.square(waveform)))),
                     "silence_fraction_0.01": float(np.mean(np.abs(waveform) < 0.01)),
                     "content_sha256": sha256(payload).hexdigest(),
                     "source_recording_id": "UNKNOWN", "dataset_revision": snapshot["revision"]})
    frame = pd.DataFrame(rows)
    if frame.empty or frame.sample_id.duplicated().any():
        raise ValueError("Нет записей или обнаружен повтор sample_id")
    return frame


def select_pilot(metadata: pd.DataFrame, *, seed: int = 42, per_class: int = 2000,
                 validation_fraction: float = 0.2) -> pd.DataFrame:
    """Выбрать целые файлы только из авторского train; test остаётся закрытым."""
    if per_class < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Недопустимый размер пилота")
    train = metadata.loc[metadata.split.eq("train")].copy()
    if metadata.groupby("content_sha256").split.nunique().gt(1).any():
        raise ValueError("Одинаковые аудиобайты найдены в авторских train/test")
    if (train.sample_id.duplicated().any() or train.audio_path.duplicated().any()
            or train.content_sha256.duplicated().any()):
        raise ValueError("Найдены повторяющиеся исходные записи; разберите их до pilot")
    if set(train.label) != {"real", "fake"}:
        raise ValueError("Нужны оба класса")
    selected = []
    for label in ("real", "fake"):
        group = train.loc[train.label.eq(label)].sort_values("sample_id")
        selected.append(group.sample(n=min(per_class, len(group)), random_state=seed))
    result = pd.concat(selected, ignore_index=True)
    # Одни и те же байты никогда не могут оказаться в разных split.
    if result.content_sha256.duplicated().any():
        raise ValueError("Повтор аудио между классами")
    indices_train, indices_validation = [], []
    rng = np.random.default_rng(seed)
    for label in ("real", "fake"):
        indices = result.index[result.label.eq(label)].to_numpy(copy=True)
        rng.shuffle(indices)
        n_validation = min(len(indices) - 1, max(1, round(len(indices) * validation_fraction)))
        if n_validation < 1:
            raise ValueError("Недостаточно файлов для train/validation в каждом классе")
        indices_validation.extend(indices[:n_validation])
        indices_train.extend(indices[n_validation:])
    result["split"] = "validation"
    result.loc[indices_train, "split"] = "train"
    if result.groupby("sample_id").split.nunique().gt(1).any():
        raise ValueError("Пересечение исходных записей между split")
    return result.sort_values("sample_id").reset_index(drop=True)


def segment_manifest(pilot: pd.DataFrame, *, seconds: float = 4.0) -> pd.DataFrame:
    """Описать окна; реальные waveform будут прочитаны из Parquet по запросу."""
    if seconds <= 0 or set(pilot.split) - {"train", "validation"}:
        raise ValueError("Недопустимые окна или split")
    rows = []
    for row in pilot.itertuples(index=False):
        total = max(1, ceil(row.duration_sec / seconds))
        for part in range(total):
            record = {field: getattr(row, field) for field in REQUIRED_COLUMNS}
            record.update({"segment_id": f"{row.sample_id}:seg{part:04d}",
                           "segment_index": part, "valid_duration_sec":
                           min(seconds, max(0.0, row.duration_sec - part * seconds)),
                           "dataset_revision": row.dataset_revision,
                           "content_sha256": row.content_sha256,
                           "label_id": row.label_id})
            rows.append(record)
    result = pd.DataFrame(rows)
    if result.segment_id.duplicated().any() or result.groupby("sample_id").split.nunique().gt(1).any():
        raise ValueError("Повтор сегмента или утечка между split")
    return result


def waveform_window(waveform: np.ndarray, rate: int, index: int, *, target_rate: int = 16000,
                    seconds: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """Mono → 16 кГц → окно с правым zero padding и маской валидного времени."""
    from scipy.signal import resample_poly
    if waveform.ndim != 1 or index < 0 or rate <= 0:
        raise ValueError("Некорректное аудио или индекс")
    if rate != target_rate:
        ratio = Fraction(target_rate, rate)
        waveform = resample_poly(waveform, ratio.numerator, ratio.denominator)
    length = round(seconds * target_rate)
    start = index * length
    segment = np.asarray(waveform[start:start + length], dtype=np.float32)
    valid = len(segment)
    if not valid:
        raise ValueError("Индекс окна за пределами записи")
    mask = np.arange(length) < valid
    return np.pad(segment, (0, length - valid)), mask


def manifest_sha256(frame: pd.DataFrame) -> str:
    """Стабильный digest выбранных строк для будущего эксперимента."""
    value = frame.sort_values("segment_id").to_csv(index=False, lineterminator="\n")
    return sha256(value.encode("utf-8")).hexdigest()


class AradParquetDataset:
    """Совместимый с XLS-R Dataset: (waveform, attention_mask, label, sample_id)."""

    def __init__(self, frame: pd.DataFrame, root: Path, split: str):
        self.rows = frame.loc[frame.split.eq(split)].reset_index(drop=True)
        if self.rows.empty or split not in {"train", "validation"}:
            raise ValueError("Нужен непустой train/validation")
        self.root = Path(root)
        self._cached_key = None
        self._cached_waveform = None
        self._cached_rate = None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        import torch
        row = self.rows.iloc[index]
        key = row.audio_path
        if key != self._cached_key:
            self._cached_waveform, self._cached_rate, _ = load_parquet_audio(self.root, key)
            self._cached_key = key
        wave, mask = waveform_window(self._cached_waveform, self._cached_rate,
                                     int(row.segment_index))
        return (torch.from_numpy(wave.copy()), torch.from_numpy(mask),
                torch.tensor(float(row.label_id)), str(row.sample_id))
