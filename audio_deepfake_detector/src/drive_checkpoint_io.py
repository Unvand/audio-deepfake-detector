"""Проверенная запись больших checkpoint через локальный staging Colab."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import tempfile
from typing import Callable


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def publish_verified(
    writer: Callable[[Path], None], target: Path, local_work: Path, *,
    replace_fn: Callable[[Path, Path], None] = os.replace,
) -> str:
    """Записать локально, скопировать `.part`, заменить и сверить SHA повторно.

    Старый target сохраняется до успешной проверки `.part`. Если смонтированный
    Drive оставил старые байты после replace, функция завершится ошибкой.
    """
    target, local_work = Path(target), Path(local_work)
    if target.parent.resolve() == local_work.resolve() or target.parent.resolve() in local_work.resolve().parents:
        raise ValueError("Staging должен находиться вне каталога checkpoint")
    target.parent.mkdir(parents=True, exist_ok=True)
    local_work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=local_work) as directory:
        local = Path(directory) / target.name
        writer(local)
        expected = file_sha256(local)
        partial = target.with_name(target.name + ".part")
        shutil.copyfile(local, partial)
        if file_sha256(partial) != expected:
            raise ValueError(f"Копия .part не совпадает с локальной: {partial}")
        replace_fn(partial, target)
        if file_sha256(target) != expected:
            raise ValueError(f"После replace checkpoint не совпадает с локальной копией: {target}")
    return expected
