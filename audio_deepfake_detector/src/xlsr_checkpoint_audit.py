"""Проверка происхождения XLS-R checkpoint без запуска обучения."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


def sha256_file(path: Path) -> str:
    """Вычислить SHA-256 существующего файла потоково."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def epoch_numbers(state: Mapping[str, Any], *, kind: str) -> tuple[int, int]:
    """Вернуть zero-based индекс и человекочитаемый номер, включая старый формат.

    Старый best_model хранит `epoch` с нуля; кэшированный last_checkpoint
    хранит число уже завершённых эпох. Поля нового формата не меняют старое.
    """
    if kind not in {"best", "last"}:
        raise ValueError("kind должен быть best или last")
    if "epoch_index" in state or "epoch_number" in state:
        index = int(state["epoch_index"])
        number = int(state["epoch_number"])
        if index < 0 or number != index + 1:
            raise ValueError("Несогласованные epoch_index и epoch_number")
    else:
        legacy = int(state["epoch"])
        index, number = (legacy, legacy + 1) if kind == "best" else (legacy - 1, legacy)
        if index < 0:
            raise ValueError("Недопустимое значение legacy epoch")
    return index, number


def audit_states(
    best: Mapping[str, Any], history: list[dict[str, Any]],
    last: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Сопоставить best, last и историю по эпохе, F1 и идентичности кэша."""
    problems: list[str] = []
    if not history:
        return {"ok": False, "problems": ["История обучения пуста"]}
    epoch_index, epoch_number = epoch_numbers(best, kind="best")
    best_row = max(history, key=lambda row: float(row["validation_source"]["f1"]))
    history_epoch = int(best_row["epoch"])
    history_f1 = float(best_row["validation_source"]["f1"])
    checkpoint_f1 = float(best["best_f1"])
    if epoch_number != history_epoch:
        problems.append(f"best_model: эпоха {epoch_number}, максимум истории на эпохе {history_epoch}")
    if abs(checkpoint_f1 - history_f1) > 1e-6:
        problems.append(f"best_model: best_f1={checkpoint_f1}, история={history_f1}")
    if epoch_number > len(history):
        problems.append("Эпоха best_model выходит за пределы истории")
    last_number = None
    if last is not None:
        _, last_number = epoch_numbers(last, kind="last")
        if last_number != int(history[-1]["epoch"]):
            problems.append("Последний checkpoint не совпадает с последней эпохой истории")
        if abs(float(last["best_f1"]) - history_f1) > 1e-6:
            problems.append("best_f1 последнего checkpoint не совпадает с историей")
        if best.get("cache_identity") != last.get("cache_identity"):
            problems.append("Идентичность кэша best и last различается")
        best_config = dict(best.get("config") or {})
        last_config = dict(last.get("config") or {})
        # Увеличение только общего числа эпох разрешено при Resume.
        best_config.pop("epochs", None)
        last_config.pop("epochs", None)
        if best_config != last_config:
            problems.append("Конфигурации best и last различаются")
    return {
        "ok": not problems, "problems": problems,
        "best_epoch_index": epoch_index, "best_epoch_number": epoch_number,
        "history_best_epoch_number": history_epoch,
        "checkpoint_best_f1": checkpoint_f1, "history_best_f1": history_f1,
        "last_epoch_number": last_number,
        "git_commit": best.get("git_commit"),
        "config": best.get("config"),
        "cache_identity": best.get("cache_identity"),
    }


def audit_checkpoint_files(run_dir: Path, *, expected_sha256: str | None = None) -> dict[str, Any]:
    """Прочитать метаданные готовых checkpoint в Colab, не запуская модель.

    Функция читает большой best_model.pth на месте в Google Drive и не копирует
    его в репозиторий. Вызывать только для собственного доверенного checkpoint.
    """
    import torch

    run_dir = Path(run_dir)
    best_path = run_dir / "best_model.pth"
    last_path = run_dir / "last_checkpoint.pth"
    history_path = run_dir / "training_history.json"
    for path in (best_path, last_path, history_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    checksum = sha256_file(best_path)
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    last = torch.load(last_path, map_location="cpu", weights_only=False)
    history = json.loads(history_path.read_text(encoding="utf-8"))
    if not isinstance(best, dict) or not isinstance(best.get("model"), dict) or not best["model"]:
        raise ValueError("best_model.pth не содержит веса модели")
    if not isinstance(last, dict) or not isinstance(last.get("head"), dict) or not last["head"]:
        raise ValueError("last_checkpoint.pth не содержит веса классификатора")
    result = audit_states(best, history, last)
    result["best_sha256"] = checksum
    result["best_size_bytes"] = best_path.stat().st_size
    result["last_size_bytes"] = last_path.stat().st_size
    if expected_sha256:
        # Исторический SHA нужен для атрибуции старой оценки. Новый корректный
        # best_model может иметь другой SHA; это само по себе не запрещает
        # отдельную повторную оценку с новым каталогом результатов.
        result["historical_evaluation_sha256"] = expected_sha256
        result["historical_sha_match"] = checksum.lower() == expected_sha256.lower()
    return result
