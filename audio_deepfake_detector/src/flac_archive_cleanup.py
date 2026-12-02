"""Побайтовый аудит RuASD TAR перед возможной очисткой исходных FLAC.

План не удаляет данные. Архивы test_unseen отсутствуют в текущем наборе,
поэтому этот split никогда не попадает в кандидаты.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
from typing import Callable

MANIFEST = "ruasd_segments_manifest.csv"
SPLITS = ("train", "validation")
CONFIRMATION = "DELETE VERIFIED ARCHIVED TRAIN VALIDATION FLAC"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_path(root: Path, relative: str, split: str) -> Path:
    name = PurePosixPath(relative)
    if (name.is_absolute() or len(name.parts) < 2 or name.parts[0] != split
            or ".." in name.parts or "\\" in relative or name.suffix.lower() != ".flac"
            or name.as_posix() != relative):
        raise ValueError(f"Недопустимый путь FLAC: {relative}")
    target = root / relative
    if target.is_symlink() or any(parent.is_symlink() for parent in target.parents if parent != root):
        raise ValueError(f"Символическая ссылка в пути FLAC: {relative}")
    return target


def _manifest(source: Path, expected_counts: dict[str, int]) -> tuple[str, dict[str, list[str]]]:
    path = source / MANIFEST
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(path)
    rows = {split: [] for split in (*SPLITS, "test_unseen")}
    seen: set[str] = set()
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not {"audio_path", "split", "sample_id", "segment_id", "label"}.issubset(reader.fieldnames or []):
            raise ValueError("Manifest не содержит обязательных столбцов")
        for row in reader:
            split, name = row["split"], row["audio_path"]
            if split not in rows or name in seen:
                raise ValueError("Неизвестный split или повтор audio_path")
            _safe_path(source, name, split)
            seen.add(name)
            rows[split].append(name)
    if {split: len(names) for split, names in rows.items()} != expected_counts:
        raise ValueError("Состав manifest отличается от ожидаемого RuASD")
    return sha256_file(path), rows


def _verify_archive(archive: Path, receipt: dict, planned: dict[str, int], local_work: Path,
                    reserve_bytes: int) -> None:
    """Проверить полный SHA TAR и каждого элемента на локальном диске Colab."""
    expected_sha = receipt["sha256"]
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        raise ValueError(f"Нет SHA-256 архива {archive}")
    if archive.stat().st_size != receipt.get("archive_bytes"):
        raise ValueError(f"Размер TAR изменился: {archive}")
    if shutil.disk_usage(local_work).free < archive.stat().st_size + reserve_bytes:
        raise OSError("Для проверки TAR нужно место на локальном диске Colab")
    with tempfile.TemporaryDirectory(dir=local_work) as directory:
        local = Path(directory) / archive.name
        shutil.copyfile(archive, local)
        if sha256_file(local) != expected_sha:
            raise ValueError(f"SHA-256 TAR не совпадает: {archive}")
        expected_names = list(planned)
        with tarfile.open(local, "r:") as packed:
            for name in expected_names:
                member = packed.next()
                if member is None or not member.isfile() or member.name != name or member.size != planned[name]:
                    raise ValueError(f"Состав TAR не совпадает с планом: {archive}, {name}")
                if member.issym() or member.islnk():
                    raise ValueError(f"Ссылка внутри TAR: {name}")
                stream = packed.extractfile(member)
                if stream is None:
                    raise ValueError(f"Не читается элемент TAR: {name}")
                digest = hashlib.sha256()
                with stream:
                    for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                        digest.update(block)
                if digest.hexdigest() != receipt["members"][name]:
                    raise ValueError(f"SHA-256 файла внутри TAR не совпадает: {name}")
            if packed.next() is not None:
                raise ValueError(f"Лишний элемент TAR: {archive}")


def audit_flac_archives(
    source_root: Path, archive_root: Path, local_work: Path, *,
    expected_counts: dict[str, int] | None = None,
    progress: Callable[[int, int, str], None] | None = None,
    reserve_bytes: int = 1024**3,
) -> dict:
    """Сверить manifest, три TAR, receipts и текущие FLAC побайтово.

    Возвращает полный план только после успешной проверки всех частей. Размер
    освобождения берётся из реально существующих FLAC, а не размера TAR.
    """
    source, archives, local = map(lambda value: Path(value).resolve(), (source_root, archive_root, local_work))
    if source == archives or source in archives.parents or archives in source.parents:
        raise ValueError("Исходный и архивный каталоги должны быть разными")
    if local == source or local in source.parents or source in local.parents or local == archives or local in archives.parents or archives in local.parents:
        raise ValueError("Локальный staging должен быть отдельно от Drive-каталогов")
    local.mkdir(parents=True, exist_ok=True)
    counts = expected_counts or {"train": 26350, "validation": 6518, "test_unseen": 5149}
    manifest_sha, rows = _manifest(source, counts)
    version = archives / manifest_sha
    if not version.is_dir():
        raise FileNotFoundError(f"Архивы не относятся к текущему manifest: {version}")
    archive_checksums: dict[str, str] = {}
    candidates: list[dict] = []
    completed = 0
    total = sum(len(rows[split]) for split in SPLITS)
    for split in SPLITS:
        directory = version / split
        plan_path = directory / "plan.json"
        if not plan_path.is_file() or plan_path.is_symlink():
            raise FileNotFoundError(plan_path)
        shards = json.loads(plan_path.read_text(encoding="utf-8"))["shards"]
        planned_names = [name for shard in shards for name in shard["members"]]
        if planned_names != rows[split] or len(set(planned_names)) != len(planned_names):
            raise ValueError(f"План {split} не соответствует manifest")
        for index, shard in enumerate(shards):
            archive = directory / f"part-{index:04d}.tar"
            receipt_path = archive.with_suffix(".json")
            if archive.is_symlink() or receipt_path.is_symlink():
                raise ValueError("Символическая ссылка на TAR или JSON")
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            if (set(receipt["members"]) != set(shard["members"])
                    or archive.stat().st_size != int(shard["bytes"])):
                raise ValueError(f"JSON/план/размер TAR не совпадают: {archive}")
            receipt["archive_bytes"] = int(shard["bytes"])
            _verify_archive(archive, receipt, shard["members"], local, reserve_bytes)
            archive_checksums[str(archive.relative_to(archives))] = receipt["sha256"]
            for name, size in shard["members"].items():
                path = _safe_path(source, name, split)
                if not path.is_file() or path.stat().st_size != size:
                    raise ValueError(f"Исходный FLAC отсутствует или его размер изменился: {name}")
                digest = sha256_file(path)
                if digest != receipt["members"][name]:
                    raise ValueError(f"Исходный FLAC не равен архивной копии: {name}")
                candidates.append({"audio_path": name, "size_bytes": size, "sha256": digest,
                                   "archive": str(archive.relative_to(archives))})
                completed += 1
                if progress is not None:
                    progress(completed, total, name)
    return {"manifest_sha256": manifest_sha, "archive_sha256": archive_checksums,
            "manifest_counts": {split: len(names) for split, names in rows.items()},
            "archived_files": len(candidates), "unarchived_test_files": len(rows["test_unseen"]),
            "reclaimable_bytes": sum(row["size_bytes"] for row in candidates),
            "candidates": candidates}


def delete_audited_flac(
    source_root: Path, archive_root: Path, local_work: Path, plan: dict, *,
    dry_run: bool = True, execute_delete: bool = False, confirmation: str = "",
    expected_files: int = 0, expected_bytes: int = 0, journal_path: Path | None = None,
    expected_counts: dict[str, int] | None = None,
    reserve_bytes: int = 1024**3,
) -> dict:
    """Удалить пофайлово только вновь проверенный фиксированный train/validation план."""
    if dry_run or not execute_delete:
        return {"dry_run": True, "candidate_files": plan["archived_files"],
                "candidate_bytes": plan["reclaimable_bytes"], "deleted_files": 0}
    if confirmation != CONFIRMATION or journal_path is None:
        raise ValueError("Нет отдельного точного подтверждения или пути журнала")
    if expected_files != plan["archived_files"] or expected_bytes != plan["reclaimable_bytes"]:
        raise ValueError("Ожидаемое число/объём файлов не совпадает")
    # Полный повторный аудит непосредственно перед удалением защищает от
    # изменившегося manifest, TAR, JSON или исходных FLAC.
    current = audit_flac_archives(source_root, archive_root, local_work,
                                  expected_counts=expected_counts, reserve_bytes=reserve_bytes)
    if current != plan:
        raise ValueError("Данные изменились после DRY_RUN")
    journal = Path(journal_path)
    if journal.exists():
        raise FileExistsError(journal)
    journal.parent.mkdir(parents=True, exist_ok=True)
    deleted = 0
    with journal.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps({"event": "plan", "manifest_sha256": plan["manifest_sha256"],
                                 "archive_sha256": plan["archive_sha256"],
                                 "files": expected_files, "bytes": expected_bytes}) + "\n")
        stream.flush()
        for row in plan["candidates"]:
            path = _safe_path(Path(source_root).resolve(), row["audio_path"],
                              row["audio_path"].split("/", 1)[0])
            if (not path.is_file() or path.stat().st_size != row["size_bytes"]
                    or sha256_file(path) != row["sha256"]):
                raise ValueError(f"FLAC изменился во время очистки: {row['audio_path']}")
            path.unlink()
            deleted += 1
            stream.write(json.dumps({"event": "deleted", "audio_path": row["audio_path"],
                                     "sha256": row["sha256"], "size_bytes": row["size_bytes"]}) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    return {"dry_run": False, "deleted_files": deleted, "deleted_bytes": expected_bytes}
