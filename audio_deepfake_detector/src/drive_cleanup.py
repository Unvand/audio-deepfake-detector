"""Узкий разрешённый список для будущей очистки XLS-R feature cache."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from audio_deepfake_detector.src.xlsr_checkpoint_audit import sha256_file

_SHARD = re.compile(r"part-\d{4}\.npz\Z")
_CACHE_RELATIVE = Path("training_xlsr_v1/feature_cache/xlsr_baseline_v1")
_CONFIRMATION = "DELETE VERIFIED XLSR FEATURE CACHE"


def feature_cache_plan(root: Path) -> list[dict[str, Any]]:
    """Перечислить и хешировать только фиксированные train/validation NPZ."""
    root = Path(root)
    cache = root / _CACHE_RELATIVE
    if cache.is_symlink():
        raise ValueError("Кэш является символической ссылкой")
    plan: list[dict[str, Any]] = []
    for split in ("train", "validation"):
        directory = cache / split
        if directory.is_symlink():
            raise ValueError(f"Каталог {split} является символической ссылкой")
        if not directory.is_dir():
            continue
        for path in sorted(directory.iterdir()):
            if path.is_symlink() or not path.is_file() or not _SHARD.fullmatch(path.name):
                continue
            plan.append({"relative_path": str(path.relative_to(root)), "size": path.stat().st_size,
                         "sha256": sha256_file(path)})
    return plan


def checked_cleanup(
    root: Path, plan: list[dict[str, Any]], *, audit_ok: bool,
    dry_run: bool = True, execute_delete: bool = False,
    confirmation: str = "", expected_files: int = 0, expected_bytes: int = 0,
    journal_path: Path | None = None,
) -> dict[str, Any]:
    """Удалить только повторно проверенные NPZ после отдельного явного выбора.

    Функция никогда не принимает произвольный каталог удаления и не выполняет
    рекурсивное удаление. В реальном режиме журнал обязателен.
    """
    root = Path(root)
    current = feature_cache_plan(root)
    if current != plan:
        raise ValueError("Список или SHA файлов изменился после планирования")
    total = sum(item["size"] for item in current)
    result = {"candidate_files": len(current), "candidate_bytes": total,
              "deleted_files": 0, "deleted_bytes": 0, "dry_run": True}
    if dry_run or not execute_delete:
        return result
    if not audit_ok:
        raise ValueError("Проверка best_model, last_checkpoint и истории не пройдена")
    if not current or confirmation != _CONFIRMATION:
        raise ValueError("Нет точного подтверждения удаления feature cache")
    if expected_files != len(current) or expected_bytes != total:
        raise ValueError("Ожидаемое число или объём файлов не совпадает")
    if journal_path is None:
        raise ValueError("Для удаления нужен путь журнала")
    journal_path = Path(journal_path)
    if journal_path.exists():
        raise FileExistsError(journal_path)
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    # Записать план до первого удаления; при сбое он сохраняется для аудита.
    with journal_path.open("x", encoding="utf-8") as journal:
        journal.write(json.dumps({"event": "plan", "files": current}, ensure_ascii=False) + "\n")
        journal.flush()
        for item in current:
            path = root / item["relative_path"]
            if path.is_symlink() or path.stat().st_size != item["size"] or sha256_file(path) != item["sha256"]:
                raise ValueError(f"Файл изменился: {item['relative_path']}")
            path.unlink()
            result["deleted_files"] += 1
            result["deleted_bytes"] += item["size"]
            journal.write(json.dumps({"event": "deleted", "relative_path": item["relative_path"],
                                      "sha256": item["sha256"]}, ensure_ascii=False) + "\n")
            journal.flush()
    result["dry_run"] = False
    return result
