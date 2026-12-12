"""Парная диагностика ArAD на фиксированных русскоязычных REAL/RVC."""
import hashlib
import io
import json
import platform
from importlib.metadata import version
from uuid import uuid4

import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import roc_curve

from . import arad_training as arad
from . import xlsr_external_evaluation as external
from .xlsr_training import XLSRConfig, XLSRDetector

RUN = "xlsr_arad_frozen_v1"
BEST = {"epoch": 13, "bytes": 32597,
        "sha256": "b52e29bb4f5a126c7f201ee5613f05a43f2118352b9d066e98b61399e488577c"}
INPUT_ID = "cd760f316907031f7f9e20372f637af9990605b588ce140a3b5686108442f475"
PREVIOUS = {
    "CNN RuASD": ("run_20261127_165511_c1b6379c", "9f14397e44f0fc3729124bd1fd02fa9fd21313a8f036aa19db42069c27e2d713"),
    "XLS-R RuASD (2)": ("run_20261201_181253_2e4d3d85", "c48196d2e1eb7e0c19d3c8f057419671daadd64808ecdefef983cf42536f8fd2"),
    "XLS-R RuASD (11)": ("run_20261209_102051_49b376f7", "cedfb8747474a62170b157454be0b5475b1f059ef9b2e0324844a69f848c59a6"),
}


def locate(base, relative):
    """Искать только в пределах проекта и сообщать о перемещении."""
    target = base / relative
    if target.is_dir():
        return target
    matches = {p for pattern in ("", "*/", "*/*/", "*/runs/", "training*/evaluations/*/*/")
               for p in base.glob(pattern + target.name) if p.is_dir()}
    matches = sorted(matches)
    if len(matches) != 1:
        raise FileNotFoundError(f"Нет {target}. Найдено вариантов: {len(matches)}")
    print("Каталог перемещён, проверяем", matches[0])
    return matches[0]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checkpoint(run):
    """Разрешить десериализацию только известных байтов головы №17."""
    path = run / "best_model.pth"
    if path.stat().st_size != BEST["bytes"] or read_json(run / "checkpoint_metadata.json")["best_model"] != BEST:
        raise ValueError("Размер или квитанция best_model отличаются от эпохи 13")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != BEST["sha256"]:
        raise ValueError("Ошибка SHA-256 best_model.pth")
    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
    cfg = XLSRConfig(**state["config"])
    cfg.validate()
    history = read_json(run / "training_history.json")
    best = max(history, key=lambda row: row["f1"])
    if (state["epoch"] != 13 or state["best_epoch"] != 13 or best["epoch"] != 13
            or best["f1"] != state["best_f1"] or state["identity"] != read_json(run / "manifest_identity.json")
            or state["identity"]["model_revision"] != arad.MODEL_REV
            or state["config"] != read_json(run / "training_config.json")
            or (cfg.mode, cfg.sample_rate, cfg.seconds, cfg.threshold) != ("frozen", 16000, 4, .5)):
        raise ValueError("История, конфигурация или эпоха не соответствуют №17")
    return state, cfg


class Detector(XLSRDetector):
    def forward(self, waveform, attention_mask):
        return self.head(arad.pooled(self, waveform, attention_mask)).squeeze(-1)


def restore(encoder, state, cfg, device):
    if arad.encoder_digest(encoder) != state["identity"]["encoder_sha256"]:
        raise ValueError("SHA-256 энкодера отличается от №17")
    model = Detector(encoder, encoder.config.hidden_size, cfg)
    model.encoder_sha256 = state["identity"]["encoder_sha256"]
    model.head.load_state_dict(state["head"], strict=True)
    return model.requires_grad_(False).to(device).eval()


def input_id(frame):
    columns = ["file_id", "true_label", "sha256"]
    raw = frame[columns].sort_values("file_id").to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(raw.encode()).hexdigest()


def scan(root):
    try:
        rows, errors = external.scan_external_files(root)
    except ValueError:
        raise ValueError("Проверьте дубликаты между REAL и FAKE") from None
    if len(rows) != 8 or not errors.empty:
        raise ValueError(f"Ожидалось 8 файлов, прочитано {len(rows)}, ошибок {len(errors)}")
    rows = external.anonymize_files(rows)
    pairs = pd.crosstab(rows.speaker_id, rows.true_label)
    if pairs.shape != (4, 2) or not pairs.eq(1).all().all() or input_id(rows) != INPUT_ID:
        raise ValueError("Состав, ID, классы или SHA-256 не совпадают с прежними четырьмя парами")
    return rows


AUDIO = {"sample_rate": 16000, "seconds": 4.0, "channels": "mean to mono",
         "resampling": "scipy resample_poly", "padding": "right zero", "attention_mask": "valid duration"}


def previous(base, root, rows):
    """Проверить три сохранённых запуска до инференса новой модели."""
    results = {}
    for name, (folder, digest) in PREVIOUS.items():
        cnn = name == "CNN RuASD"
        parent = root / "results" if cnn else base / "training_xlsr_v1/evaluations/xlsr_baseline_v1/external_rvc"
        path = locate(base, parent / folder)
        settings = read_json(path / "evaluation_config.json")
        if settings["checkpoint_sha256"] != digest or settings["threshold"] != .5:
            raise ValueError(f"{name}: изменён checkpoint или порог")
        if not cnn and (settings["preprocessing"] != AUDIO
                        or settings["aggregation"] != "mean segment sigmoid score per file"):
            raise ValueError(f"{name}: изменена методика оценки")
        frame = pd.read_csv(path / "file_predictions.csv", dtype={"file_id": str})
        if cnn:
            if settings["aggregation"] != "mean sigmoid FAKE-score per source_file_id":
                raise ValueError("Изменена агрегация CNN")
            frame["file_id"] = frame.source_file_id.str[:16]
            frame["sha256"] = frame.relative_path.map(settings["input_sha256"])
            if set(frame.source_file_id) != set(rows.source_file_id):
                raise ValueError("Изменены ID файлов CNN")
        if (input_id(frame) != INPUT_ID or not frame.fake_score.between(0, 1).all()
                or not frame.fake_score.ge(.5).eq(frame.predicted_label).all()):
            raise ValueError(f"{name}: не совпадают записи или прогнозы")
        results[name] = external.safe_metrics(frame, .5)
    return results


def figures(files, segments, comparison):
    plots = external.make_figures(files, segments, None, .5)
    fig, ax = plt.subplots(layout="constrained")
    paired = files.pivot(index="speaker_id", columns="true_class", values="fake_score")
    paired.rename(columns={"FAKE": "RVC"})[["REAL", "RVC"]].plot.bar(ax=ax, rot=0)
    ax.axhline(.5, linestyle="--", color="gray")
    ax.set(ylim=(0, 1), title="Оценки по четырём парам", xlabel="Диктор", ylabel="FAKE-score")
    plots["pairs"] = fig
    fig, ax = plt.subplots(layout="constrained")
    comparison.set_index("model")[["real_correct", "rvc_correct"]].rename(
        columns={"real_correct": "REAL", "rvc_correct": "RVC"}).plot.barh(ax=ax)
    ax.set(xlabel="Правильно из четырёх", ylabel="", xticks=range(5), title="Сравнение на одних и тех же файлах")
    plots["comparison"] = fig
    fig, ax = plt.subplots(layout="constrained")
    for label, group in segments.groupby("true_label"):
        ax.hist(group.fake_score, bins=20, range=(0, 1), alpha=.55, label=["REAL", "RVC"][label])
    ax.set(title="Распределение оценок сегментов", xlabel="FAKE-score", ylabel="Число сегментов")
    ax.legend()
    plots["segment_distribution"] = fig
    fig, ax = plt.subplots(layout="constrained")
    x, y, _ = roc_curve(files.true_label, files.fake_score)
    ax.plot(x, y, marker="o")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(title="ROC по исходным файлам", xlabel="Доля ложных тревог", ylabel="Доля обнаруженных RVC")
    plots["roc"] = fig
    return plots


def save(run, files, segments, old, config):
    metrics = {}
    for level, table in (("file", files), ("segment", segments)):
        if not table.fake_score.between(0, 1).all():
            raise ValueError("Некорректный FAKE-score")
        table["predicted_class"] = table.predicted_label.map({0: "REAL", 1: "FAKE"})
        metrics[level] = external.safe_metrics(table, .5)
    m = metrics["file"]
    comparison = pd.DataFrame([
        dict(model=name, real_correct=row["tn"], rvc_correct=row["tp"],
             accuracy=row["accuracy"], f1=row["f1"], roc_auc=row["roc_auc"])
        for name, row in {**old, "XLS-R ArAD (13)": m}.items()])
    ref = old["XLS-R RuASD (11)"]
    summary = (
        "# Внешний диагностический набор REAL/RVC\n\n"
        f"XLS-R ArAD, эпоха 13. Верно REAL {m['tn']}/4, обнаружено RVC {m['tp']}/4. "
        f"FP = {m['fp']}, FN = {m['fn']}. Accuracy = {m['accuracy']:.4f}, F1 = {m['f1']:.4f}.\n\n"
        f"Относительно XLS-R RuASD эпохи 11 изменение числа обнаруженных RVC "
        f"{m['tp']-ref['tp']:+d}, ложных тревог {m['fp']-ref['fp']:+d}. " +
        ("Обнаружено больше подделок на этом наборе. " if m["tp"] > ref["tp"]
         else "Увеличения числа обнаруженных подделок на этом наборе нет. ") +
        "Четыре ранее использованные пары не позволяют судить о переносе на всех дикторов.\n\n"
        "Для XLS-R сохранены окна 4 с, 16 кГц и среднее вероятностей. В №17 и №18 "
        "для хвоста короче 400 отсчётов используется один дополненный кадр, в №11 "
        "маску задаёт энкодер. CNN использовала log-Mel при 32 кГц. Порог 0,5 фиксирован.\n")
    out = run / "evaluations/external_rvc" / uuid4().hex
    out.mkdir(parents=True, exist_ok=False)

    def dump(name, data):
        (out / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")

    for name, table in (("file_predictions", files), ("segment_predictions", segments), ("comparison", comparison)):
        table.to_csv(out / (name + ".csv"), index=False)
    dump("metrics.json", metrics)
    dump("evaluation_config.json", config)
    (out / "summary.md").write_text(summary, encoding="utf8")
    for name, fig in figures(files, segments, comparison).items():
        fig.savefig(out / (name + ".png"), dpi=160)
        plt.close(fig)
    dump("checksums.json", {p.name: external.sha256_file(p) for p in out.iterdir()})
    return out


@torch.inference_mode()
def evaluate(run, rows, old, model, device, commit):
    if input_id(rows) != INPUT_ID or model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Повторите подготовку модели и проверку набора")
    if external.sha256_file(run / "best_model.pth") != BEST["sha256"]:
        raise ValueError("Checkpoint изменился после загрузки")
    try:
        files, segments = external.evaluate_files(rows, model, model.config, device)
    except (ValueError, OSError):
        raise ValueError("Ошибка чтения аудио. Повторите проверку входных файлов") from None
    if external.sha256_file(run / "best_model.pth") != BEST["sha256"]:
        raise ValueError("Checkpoint изменился во время проверки")
    if arad.encoder_digest(model.encoder) != model.encoder_sha256:
        raise ValueError("Энкодер изменился во время проверки")
    config = dict(run_id=RUN, checkpoint=BEST, model_id=model.config.model_id,
                  model_revision=arad.MODEL_REV, encoder_sha256=model.encoder_sha256,
                  preprocessing=AUDIO, pooling="masked mean, minimum one frame", threshold=.5,
                  aggregation="mean segment sigmoid score per file", input_id=input_id(files),
                  batch_size=2, device=str(device), git_commit=commit, previous=PREVIOUS,
                  python=platform.python_version(), versions={k: version(k) for k in
                  ("torch", "transformers", "soundfile", "numpy", "scipy", "pandas", "scikit-learn")})
    return save(run, files, segments, old, config)
