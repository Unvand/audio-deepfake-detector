"""Диагностическая внешняя оценка XLS-R и парное сравнение с сохранённой CNN."""

from __future__ import annotations

import hashlib
import json
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from tqdm.auto import tqdm

from audio_deepfake_detector.src.external_evaluation import (
    decode_audio,
    safe_metrics,
    scan_external_files,
)
from audio_deepfake_detector.src.ruasd_preparation import (
    resample_mono,
    segment_with_padding,
)
from audio_deepfake_detector.src.xlsr_training import XLSRConfig, XLSRDetector
from audio_deepfake_detector.src.xlsr_checkpoint_audit import audit_states, epoch_numbers


def sha256_file(path: Path) -> str:
    """Вычислить SHA-256 без чтения всего checkpoint в память."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_external_model(checkpoint: Path, device: torch.device | None = None):
    """Загрузить best_model и зафиксировать порог из его конфигурации."""
    checkpoint = Path(checkpoint)
    if checkpoint.name != "best_model.pth" or not checkpoint.is_file():
        raise FileNotFoundError(f"Ожидается best_model.pth: {checkpoint}")
    checksum = sha256_file(checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not {"config", "model", "epoch"} <= state.keys():
        raise ValueError("Checkpoint XLS-R неполный")
    history_path = checkpoint.parent / "training_history.json"
    if history_path.is_file():
        history = json.loads(history_path.read_text(encoding="utf-8"))
        last_path = checkpoint.parent / "last_checkpoint.pth"
        last = torch.load(last_path, map_location="cpu", weights_only=False) if last_path.is_file() else None
        audit = audit_states(state, history, last)
        if not audit["ok"]:
            raise ValueError("Checkpoint не совпадает с историей обучения: " + "; ".join(audit["problems"]))
    else:
        warnings.warn("История обучения отсутствует: эпоху best_model проверить нельзя", stacklevel=2)
    config = XLSRConfig(**state["config"])
    config.validate()
    if config.sample_rate != 16_000 or config.seconds != 4.0:
        raise ValueError("Внешняя предобработка требует checkpoint 16 кГц / 4 с")
    model = XLSRDetector.from_pretrained(config)
    model.load_state_dict(state["model"], strict=True)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    return model, config, state, checksum, device


def audio_segments(path: Path, config: XLSRConfig) -> list[tuple[np.ndarray, np.ndarray]]:
    """Повторить mono/resample/pad и mask из WaveformDataset без FLAC-кэша."""
    wave, rate = decode_audio(path)
    wave = resample_mono(wave, rate, config.sample_rate)
    length = round(config.sample_rate * config.seconds)
    output = []
    for segment, seconds in segment_with_padding(wave, config.sample_rate, config.seconds):
        if len(segment) != length:
            raise ValueError("Неверная длина сегмента")
        valid = min(length, max(1, round(seconds * config.sample_rate)))
        output.append((segment.astype(np.float32), np.arange(length) < valid))
    return output


def infer_file(model: XLSRDetector, path: Path, config: XLSRConfig,
               device: torch.device, batch_size: int = 2) -> list[float]:
    """Инференс по всем фрагментам одного файла без обновления весов."""
    if batch_size < 1:
        raise ValueError("batch_size должен быть положительным")
    parts = audio_segments(path, config)
    scores = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(parts), batch_size):
            batch = parts[start:start + batch_size]
            wave = torch.from_numpy(np.stack([item[0] for item in batch])).to(device)
            mask = torch.from_numpy(np.stack([item[1] for item in batch])).to(device)
            logits = model(wave, mask)
            scores.extend(torch.sigmoid(logits.reshape(-1)).cpu().tolist())
    return [float(score) for score in scores]


def anonymize_files(files: pd.DataFrame) -> pd.DataFrame:
    """Назначить псевдонимы дикторам; исходные имена не попадут в результаты."""
    files = files.copy()
    groups = sorted(set(files["group"].astype(str)))
    aliases = {group: f"speaker_{index:02d}" for index, group in enumerate(groups, 1)}
    files["speaker_id"] = files["group"].map(aliases)
    files["file_id"] = files["source_file_id"].astype(str).str[:16]
    if files["file_id"].duplicated().any():
        raise ValueError("Коллизия обезличенных ID")
    return files


def evaluate_files(files: pd.DataFrame, model: XLSRDetector, config: XLSRConfig,
                   device: torch.device, batch_size: int = 2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Получить раздельные прогнозы по сегментам и исходным файлам."""
    if files.empty or files["source_file_id"].duplicated().any():
        raise ValueError("Нет файлов либо повторяются ID")
    records, segments = [], []
    for row in tqdm(files.itertuples(index=False), total=len(files), desc="XLS-R external", unit="файл", disable=len(files)==1):
        path = Path(row.audio_path)
        if sha256_file(path) != row.sha256:
            raise ValueError(f"Файл изменён после сканирования: {row.source_file_id}")
        scores = infer_file(model, path, config, device, batch_size)
        for index, score in enumerate(scores):
            segments.append({"file_id": row.file_id, "speaker_id": row.speaker_id,
                             "segment_index": index, "true_label": row.true_label,
                             "fake_score": score, "predicted_label": int(score >= config.threshold)})
        mean = float(np.mean(scores))
        records.append({"file_id": row.file_id, "speaker_id": row.speaker_id,
                        "true_label": row.true_label, "true_class": row.true_class,
                        "sha256": row.sha256, "n_segments": len(scores),
                        "min_fake_score": min(scores), "max_fake_score": max(scores),
                        "fake_score": mean, "fake_segment_share": float(np.mean(np.asarray(scores) >= config.threshold)),
                        "predicted_label": int(mean >= config.threshold),
                        "correct": bool((mean >= config.threshold) == row.true_label)})
    return pd.DataFrame(records), pd.DataFrame(segments)


def compare_with_cnn(xlsr: pd.DataFrame, scanned: pd.DataFrame, cnn_run: Path) -> pd.DataFrame:
    """Сравнить только при полном совпадении класса, ID и SHA-256 аудио."""
    cnn_run = Path(cnn_run)
    previous = pd.read_csv(cnn_run / "file_predictions.csv")
    settings = json.loads((cnn_run / "evaluation_config.json").read_text())
    hashes = settings.get("input_sha256")
    if not isinstance(hashes, dict) or not {"source_file_id", "relative_path", "true_label", "fake_score", "predicted_label"} <= set(previous):
        raise ValueError("Старый CNN-запуск не содержит данных для проверяемого сопоставления")
    if previous.source_file_id.duplicated().any() or scanned.source_file_id.duplicated().any():
        raise ValueError("Повтор исходного файла в сравнении")
    prior = previous.copy()
    prior["sha256"] = prior.relative_path.map(hashes)
    if prior.sha256.isna().any() or len(prior) != len(xlsr):
        raise ValueError("Состав CNN и XLS-R различается")
    cnn_threshold = float(settings["threshold"])
    if not 0 < cnn_threshold < 1 or not prior.fake_score.between(0, 1).all():
        raise ValueError("Порог или оценки старого CNN-запуска некорректны")
    if not (prior.fake_score.ge(cnn_threshold).astype(int) == prior.predicted_label.astype(int)).all():
        raise ValueError("Прогнозы CNN не соответствуют сохранённому порогу")
    expected = scanned.set_index("source_file_id")
    if set(prior.source_file_id) != set(expected.index):
        raise ValueError("ID исходных файлов CNN и XLS-R различаются")
    for row in prior.itertuples(index=False):
        current = expected.loc[row.source_file_id]
        if row.sha256 != current.sha256 or int(row.true_label) != int(current.true_label) or row.relative_path != current.relative_path:
            raise ValueError("Аудио, метка или путь изменились после CNN-теста")
    # В сохранённых таблицах используем исходный ID только внутри памяти.
    lookup = prior.set_index("source_file_id")
    by_short = {identifier[:16]: identifier for identifier in scanned.source_file_id}
    rows = []
    for row in xlsr.itertuples(index=False):
        old = lookup.loc[by_short[row.file_id]]
        rows.append({"file_id": row.file_id, "speaker_id": row.speaker_id,
                     "true_label": row.true_label, "cnn_fake_score": float(old.fake_score),
                     "xlsr_fake_score": row.fake_score,
                     "cnn_threshold": cnn_threshold,
                     "cnn_predicted_label": int(old.predicted_label),
                     "xlsr_predicted_label": row.predicted_label})
    return pd.DataFrame(rows)


def comparison_counts(table: pd.DataFrame) -> dict[str, int]:
    """Подсчитать четыре исхода парного сравнения."""
    cnn = table.cnn_predicted_label.eq(table.true_label)
    xlsr = table.xlsr_predicted_label.eq(table.true_label)
    return {"both_correct": int((cnn & xlsr).sum()),
            "both_wrong": int((~cnn & ~xlsr).sum()),
            "only_cnn_wrong": int((~cnn & xlsr).sum()),
            "only_xlsr_wrong": int((cnn & ~xlsr).sum())}


def _matrix_figure(table: pd.DataFrame, title: str) -> plt.Figure:
    matrix = confusion_matrix(table.true_label, table.predicted_label, labels=[0, 1])
    fig, ax = plt.subplots(layout="constrained")
    ax.imshow(matrix, cmap="Blues", vmin=0)
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, str(value), ha="center", va="center")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["REAL", "FAKE"],
           yticklabels=["REAL", "FAKE"], xlabel="Прогноз", ylabel="Истинный класс", title=title)
    return fig


def make_figures(files: pd.DataFrame, segments: pd.DataFrame,
                 comparison: pd.DataFrame | None, threshold: float) -> dict[str, plt.Figure]:
    """Построить графики с русскими подписями и осью score от нуля до единицы."""
    figures = {"xlsr_confusion": _matrix_figure(files, "XLS-R: матрица ошибок")}
    fig, ax = plt.subplots(layout="constrained")
    for label, group in files.groupby("true_class"):
        ax.hist(group.fake_score, bins=np.linspace(0, 1, 11), alpha=.5, label=label)
    ax.axvline(threshold, color="black", linestyle="--", label="Порог")
    ax.set(xlabel="FAKE-score", ylabel="Число файлов", title="XLS-R: распределение оценок", xlim=(0, 1))
    ax.legend(); figures["xlsr_scores"] = fig
    fig, ax = plt.subplots(layout="constrained")
    for file_id, group in segments.groupby("file_id", sort=True):
        ax.plot(group.segment_index, group.fake_score, marker=".", label=file_id)
    ax.axhline(threshold, color="black", linestyle="--")
    ax.set(xlabel="Номер сегмента", ylabel="FAKE-score", title="XLS-R: оценки четырёхсекундных сегментов", ylim=(0, 1))
    if len(files) <= 12: ax.legend(fontsize="small")
    figures["xlsr_segments"] = fig
    if comparison is not None:
        old = comparison.rename(columns={"cnn_predicted_label": "predicted_label"})
        figures["cnn_confusion"] = _matrix_figure(old, "CNN: матрица ошибок")
        cnn = safe_metrics(pd.DataFrame({"true_label": comparison.true_label, "fake_score": comparison.cnn_fake_score}),
                           float(comparison.cnn_threshold.iloc[0]))
        xlsr = safe_metrics(files, threshold)
        fig, ax = plt.subplots(layout="constrained")
        positions = np.arange(2)
        ax.bar(positions - .18, [cnn["accuracy"], cnn["f1"]], .36, label="CNN")
        ax.bar(positions + .18, [xlsr["accuracy"], xlsr["f1"]], .36, label="XLS-R")
        ax.set(xticks=positions, xticklabels=["Accuracy", "F1"], ylim=(0, 1), title="Метрики на одинаковых файлах")
        ax.legend(); figures["model_metrics"] = fig
        fig, ax = plt.subplots(layout="constrained")
        positions = np.arange(len(comparison))
        ax.plot(positions, comparison.cnn_fake_score, "o", label="CNN")
        ax.plot(positions, comparison.xlsr_fake_score, "s", label="XLS-R")
        ax.axhline(threshold, color="black", linestyle="--", label="Порог XLS-R")
        cnn_threshold = float(comparison.cnn_threshold.iloc[0])
        if cnn_threshold != threshold:
            ax.axhline(cnn_threshold, color="gray", linestyle=":", label="Порог CNN")
        ax.set(xticks=positions, xticklabels=comparison.file_id, ylim=(0, 1),
               xlabel="Обезличенный файл", ylabel="FAKE-score", title="Сравнение оценок по файлам")
        ax.tick_params(axis="x", rotation=45); ax.legend(); figures["model_scores"] = fig
    return figures


def run_external(checkpoint: Path, input_root: Path, *, cnn_run: Path | None = None,
                 batch_size: int = 2, git_commit: str = "UNKNOWN",
                 model_loader=load_external_model) -> dict:
    """Выполнить неизменяемую оценку и строгое парное сравнение при наличии CNN CSV."""
    started = time.monotonic()
    files, decode_errors = scan_external_files(input_root)
    if not decode_errors.empty:
        raise ValueError(f"Есть недекодируемые файлы: {len(decode_errors)}; исправьте набор до сравнения")
    if files.empty:
        raise ValueError("В папках REAL/FAKE нет файлов")
    files = anonymize_files(files)
    model, config, state, checksum, device = model_loader(checkpoint)
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
    predictions, segments = evaluate_files(files, model, config, device, batch_size)
    if sha256_file(checkpoint) != checksum:
        raise RuntimeError("Checkpoint изменился во время оценки")
    comparison = compare_with_cnn(predictions, files, cnn_run) if cnn_run is not None else None
    metrics = {"file": safe_metrics(predictions, config.threshold),
               "segment": safe_metrics(segments, config.threshold)}
    if comparison is not None:
        metrics["cnn_file"] = safe_metrics(pd.DataFrame({"true_label": comparison.true_label,
                                                         "fake_score": comparison.cnn_fake_score}),
                                           float(comparison.cnn_threshold.iloc[0]))
        metrics["paired_counts"] = comparison_counts(comparison)
    errors = predictions.loc[~predictions.correct].copy()
    errors["error_type"] = np.where(errors.true_label.eq(0), "FP", "FN")
    errors["segment_fake_scores"] = errors.file_id.map(
        segments.groupby("file_id").fake_score.apply(lambda scores: json.dumps(scores.tolist()))
    )
    if comparison is not None:
        errors = errors.merge(comparison[["file_id", "cnn_predicted_label"]], on="file_id", how="left")
    metadata = {"evaluated_at_utc": datetime.now(UTC).isoformat(), "git_commit": git_commit,
                "model_id": config.model_id, "checkpoint": str(checkpoint), "checkpoint_sha256": checksum,
                "checkpoint_epoch": int(state["epoch"]),
                "checkpoint_epoch_index": epoch_numbers(state, kind="best")[0],
                "checkpoint_epoch_number": epoch_numbers(state, kind="best")[1],
                "checkpoint_best_f1": state.get("best_f1"),
                "preprocessing": {"sample_rate": config.sample_rate,
                "seconds": config.seconds, "channels": "mean to mono", "resampling": "scipy resample_poly",
                "padding": "right zero", "attention_mask": "valid duration"},
                "threshold": config.threshold, "aggregation": "mean segment sigmoid score per file",
                "batch_size": batch_size, "device": str(device), "n_files": len(predictions),
                "n_segments": len(segments), "elapsed_seconds": time.monotonic() - started,
                "peak_cuda_mib": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
                "cnn_run": str(cnn_run) if cnn_run is not None else None,
                "diagnostic_only": True}
    return {"files": predictions, "segments": segments, "comparison": comparison,
            "errors": errors, "metrics": metrics, "config": metadata}


def save_results(result: dict, root: Path) -> Path:
    """Сохранить обезличенные результаты в новом каталоге без перезаписи."""
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    output = Path(root) / f"run_{stamp}_{uuid4().hex[:8]}"
    output.mkdir(parents=True, exist_ok=False)
    result["files"].to_csv(output / "file_predictions.csv", index=False)
    result["segments"].to_csv(output / "segment_predictions.csv", index=False)
    result["errors"].to_csv(output / "error_analysis.csv", index=False)
    if result["comparison"] is not None:
        result["comparison"].to_csv(output / "model_comparison.csv", index=False)
    for key, filename in (("metrics", "metrics.json"), ("config", "evaluation_config.json")):
        (output / filename).write_text(json.dumps(result[key], ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    figures = make_figures(result["files"], result["segments"], result["comparison"], result["config"]["threshold"])
    (output / "plots").mkdir()
    for name, figure in figures.items():
        figure.savefig(output / "plots" / f"{name}.png", dpi=160, bbox_inches="tight")
        plt.close(figure)
    file_metrics = result["metrics"]["file"]
    segment_metrics = result["metrics"]["segment"]
    def fmt(key, table=file_metrics):
        value = table[key]
        return "N/A" if value is None else f"{value:.4f}"
    lines = ["# Внешнее диагностическое сравнение XLS-R и CNN", "",
             f"Модель: `{result['config']['model_id']}`; checkpoint SHA-256: `{result['config']['checkpoint_sha256']}`.",
             f"Исходных файлов: {result['config']['n_files']}; сегментов: {result['config']['n_segments']}.",
             f"Порог из checkpoint: {result['config']['threshold']}; FAKE=1. Основные показатели — по файлам.", "",
             (f"XLS-R: Accuracy={fmt('accuracy')}, Precision={fmt('precision')}, Recall={fmt('recall')}, "
             f"F1={fmt('f1')}, EER={fmt('eer')}, ROC-AUC={fmt('roc_auc')}, "
             f"FAR={fmt('far_fpr')}, FRR={fmt('frr_fnr')}; FP={file_metrics['fp']}, FN={file_metrics['fn']}.")]
    lines.append(f"По сегментам XLS-R: Accuracy={fmt('accuracy', segment_metrics)}, "
                 f"F1={fmt('f1', segment_metrics)}, EER={fmt('eer', segment_metrics)}.")
    if result["comparison"] is not None:
        old = result["metrics"]["cnn_file"]
        lines.append(f"CNN на этих же файлах: Accuracy={fmt('accuracy', old)}, "
                     f"F1={fmt('f1', old)}, EER={fmt('eer', old)}.")
        lines.append(f"Парные исходы: {result['metrics']['paired_counts']}.")
        lines += ["", "## Матрицы ошибок", "",
                  "![Матрица ошибок XLS-R](plots/xlsr_confusion.png)", "",
                  "![Матрица ошибок CNN](plots/cnn_confusion.png)", ""]
    lines += ["", "## Ошибки XLS-R", ""]
    if result["errors"].empty:
        lines.append("Ошибок на этой выборке не было; выборка мала.")
    else:
        lines += ["| Файл | Тип | FAKE-score | Прогноз CNN |",
                  "|---|---|---:|---|"]
        for row in result["errors"].itertuples(index=False):
            cnn_prediction = getattr(row, "cnn_predicted_label", None)
            cnn_text = "N/A" if cnn_prediction is None else ("FAKE" if cnn_prediction == 1 else "REAL")
            lines.append(f"| {row.file_id} | {row.error_type} | {row.fake_score:.4f} | {cnn_text} |")
    lines += ["", ("Ранее просмотренные REAL/RVC файлы — диагностический набор, а не новый независимый тест. "
              "Он не позволяет надёжно заключить о превосходстве модели. Порог, веса и аудио не менялись; "
              "причины отдельных ошибок требуют измерений."), ""]
    (output / "evaluation_summary.md").write_text("\n".join(lines), encoding="utf-8")
    return output
