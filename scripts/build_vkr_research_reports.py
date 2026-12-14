"""Пересобрать два отчёта ВКР из Markdown и обезличенных числовых данных."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

os.environ.setdefault("MPLCONFIGDIR", "/tmp/vkr_matplotlib")

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
EVIDENCE = DOCS / "evidence"
FIGURES = DOCS / "generated"


def generate_figures() -> None:
    """Строить рисунки только из сохранённых чисел проверенных запусков."""
    FIGURES.mkdir(exist_ok=True)
    with (EVIDENCE / "xlsr_baseline_history_summary.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    verified = json.loads((EVIDENCE / "verified_metrics.json").read_text(encoding="utf-8"))
    assert len(rows) == 15
    assert max(rows, key=lambda x: float(x["validation_source_f1"]))["epoch"] == "11"
    epochs = [int(row["epoch"]) for row in rows]
    figure = Figure(figsize=(8, 8), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(3, 1, sharex=True)
    for key, label in (("train_loss", "Train"), ("validation_loss", "Validation")):
        axes[0].plot(epochs, [float(row[key]) for row in rows], marker="o", label=label)
    axes[0].set_ylabel("Потери")
    axes[0].legend()
    for axis, key, ylabel in ((axes[1], "validation_source_f1", "F1"), (axes[2], "validation_source_eer", "EER")):
        axis.plot(epochs, [float(row[key]) for row in rows], marker="o")
        axis.set_ylabel(ylabel)
    axes[2].set_xlabel("Эпоха")
    for axis in axes:
        axis.grid(alpha=0.25)
    figure.savefig(FIGURES / "xlsr_training.png", dpi=160)

    for model in ("cnn", "xlsr"):
        counts = verified[model]["external_confusion"]
        figure = Figure(figsize=(5, 4), layout="constrained")
        FigureCanvasAgg(figure)
        axis = figure.subplots()
        axis.imshow(counts, vmin=0, vmax=4, cmap="Blues")
        axis.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["REAL", "FAKE"], yticklabels=["REAL", "FAKE"], xlabel="Прогноз", ylabel="Истинный класс", title=f"{model.upper()}: 8 внешних записей")
        for i in range(2):
            for j in range(2):
                axis.text(j, i, str(counts[i][j]), ha="center", va="center", fontsize=16)
        figure.savefig(FIGURES / f"{model}_external_confusion.png", dpi=160)

    figure = Figure(figsize=(7.7, 4.5), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    labels = ["RuASD validation", "RuASD test_unseen", "8 REAL/RVC файлов"]
    x = range(3)
    for shift, model, label in ((-0.19, "cnn", "CNN"), (0.19, "xlsr", "XLS-R")):
        values = [verified[model]["validation_best_source_f1"] if model == "xlsr" else verified[model]["validation_source_f1"], verified[model]["test_unseen_source_f1"], verified[model]["external_source_f1"]]
        axis.bar([n + shift for n in x], values, width=0.36, label=label)
    axis.set(xticks=list(x), xticklabels=labels, ylabel="F1 исходных записей", ylim=(0, 1.08))
    axis.legend()
    axis.grid(axis="y", alpha=0.2)
    figure.savefig(FIGURES / "model_comparison.png", dpi=160)

    with (EVIDENCE / "xlsr_test_unseen_roc.csv").open(newline="") as stream:
        roc = list(csv.DictReader(stream))
    figure = Figure(figsize=(5.8, 5.2), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.plot([float(row["fpr"]) for row in roc], [float(row["tpr"]) for row in roc], label="XLS-R, ROC-AUC=0,974167")
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Случайный порядок")
    axis.set(xlabel="Доля ложных тревог (FPR)", ylabel="Доля обнаруженных FAKE (TPR)", title="RuASD test_unseen, исходные записи")
    axis.legend()
    axis.grid(alpha=0.2)
    figure.savefig(FIGURES / "xlsr_test_roc.png", dpi=160)

    # Восстановленная эпоха 11: обезличенные score взяты из двух Drive CSV.
    with (EVIDENCE / "xlsr_external_scores_by_epoch.csv").open(newline="") as stream:
        scores = list(csv.DictReader(stream))
    assert len(scores) == 8
    assert {row["true_class"] for row in scores} == {"REAL", "FAKE"}
    assert all(sum(row["speaker_id"] == speaker and row["true_class"] == label
                   for row in scores) == 1
               for speaker in {row["speaker_id"] for row in scores}
               for label in ("REAL", "FAKE"))
    figure = Figure(figsize=(8.4, 4.7), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    for row in scores:
        old = float(row["epoch_2_fake_score"])
        new = float(row["epoch_11_fake_score"])
        color = "#2367aa" if row["true_class"] == "REAL" else "#bd5b27"
        axis.scatter(old, new, color=color, s=44)
        axis.annotate(row["speaker_id"].split("_")[-1], (old, new), xytext=(4, 2),
                      textcoords="offset points", fontsize=8)
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
    axis.axhline(0.5, linestyle=":", color="gray")
    axis.axvline(0.5, linestyle=":", color="gray")
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="FAKE-score эпохи 2",
             ylabel="FAKE-score эпохи 11", title="Восемь внешних REAL/RVC файлов")
    axis.scatter([], [], color="#2367aa", label="REAL")
    axis.scatter([], [], color="#bd5b27", label="RVC")
    axis.legend()
    axis.grid(alpha=0.2)
    figure.savefig(FIGURES / "xlsr_external_epochs_scores.png", dpi=160)

    recovered = json.loads((EVIDENCE / "xlsr_recovery_external_metrics.json").read_text(encoding="utf-8"))
    confusion = [verified["xlsr"]["external_confusion"],
                 [[recovered["file_metrics"]["tn"], recovered["file_metrics"]["fp"]],
                  [recovered["file_metrics"]["fn"], recovered["file_metrics"]["tp"]]]]
    figure = Figure(figsize=(8, 3.7), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2)
    for axis, counts, title in zip(axes, confusion, ("Эпоха 2", "Эпоха 11")):
        axis.imshow(counts, vmin=0, vmax=4, cmap="Blues")
        axis.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["REAL", "FAKE"],
                 yticklabels=["REAL", "FAKE"], xlabel="Прогноз", ylabel="Истинный класс", title=title)
        for i in range(2):
            for j in range(2):
                axis.text(j, i, str(counts[i][j]), ha="center", va="center", fontsize=14)
    figure.savefig(FIGURES / "xlsr_external_epochs_confusion.png", dpi=160)


    with (EVIDENCE / "arad_duration.csv").open() as stream:
        groups = list(csv.DictReader(stream))
    figure = Figure(figsize=(8, 4), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2)
    for axis, split in zip(axes, ("train", "validation")):
        for row in groups:
            if row["split"] == split:
                values = [0] + [int(row[k]) for k in ("0.25","0.5","1","2","total")]
                offset = -.19 if row["label"] == "real" else .19
                axis.bar([i+offset for i in range(5)], [b-a for a,b in zip(values,values[1:])],
                         width=.38, label=row["label"].upper())
        axis.set(title=split, ylabel="Записи", xlabel="Длительность, с", xticks=range(5),
                 xticklabels=["<0,25","0,25–0,5","0,5–1","1–2","2–3"])
        axis.tick_params(axis="x", labelsize=8)
        axis.legend()
    figure.savefig(FIGURES / "arad_duration.png", dpi=160)


    with (EVIDENCE / "arad_training_history.csv").open(encoding="utf8") as stream:
        history = list(csv.DictReader(stream))
    epochs = [int(row["epoch"]) for row in history]
    best = int(max(history, key=lambda row: float(row["f1"]))["epoch"])
    figure = Figure(figsize=(9, 6), layout="constrained")
    FigureCanvasAgg(figure)
    for ax, (key, title) in zip(figure.subplots(2, 2).flat, (
        ("train_loss", "Потери на обучении"), ("validation_loss", "Потери на валидации"),
        ("f1", "F1 на валидации"), ("roc_auc", "ROC-AUC на валидации"),
    )):
        ax.plot(epochs, [float(row[key]) for row in history], marker=".", color="#185880")
        ax.axvline(best, color="#aa4826", linestyle="--")
        ax.set(title=title, xlabel="Эпоха", xticks=epochs[::2])
        ax.grid(alpha=.2)
    figure.savefig(FIGURES / "arad_history.png", dpi=180)

    metrics = json.loads((EVIDENCE / "arad_evaluations.json").read_text())["test"]["metrics"]
    figure = Figure(figsize=(5, 3.5), layout="constrained")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    counts = [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]]
    ax.imshow(counts, cmap="Blues", vmin=0)
    for i, row in enumerate(counts):
        for j, count in enumerate(row):
            ax.text(j, i, str(count), ha="center", va="center", fontsize=14,
                    color="white" if count > max(map(max, counts))/2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["REAL", "FAKE"], yticklabels=["REAL", "FAKE"],
           xlabel="Прогноз", ylabel="Истинный класс")
    figure.savefig(FIGURES / "arad_test_matrix.png", dpi=180)


    # Рисунки №18 построены только по подтверждённым CSV.
    import sys
    sys.path.insert(0, str(ROOT))
    import pandas as pd
    import matplotlib.pyplot as plt
    from audio_deepfake_detector.src.rvc_analysis import figures
    frames = pd.read_csv(EVIDENCE / 'rvc18_file_predictions.csv')
    plots = figures(frames)
    for name, figure in plots.items():
        if name in ('scores', 'roc', 'confusion'):
            figure.savefig(FIGURES / ('rvc18_' + name + '.png'), dpi=160)
        plt.close(figure)
    comparison = pd.read_csv(EVIDENCE / 'rvc18_comparison.csv')
    figure, axis = plt.subplots(layout='constrained')
    comparison.set_index('model')[['real_correct','rvc_correct']].rename(
        columns={'real_correct':'REAL','rvc_correct':'RVC'}).plot.barh(ax=axis)
    axis.set(xlabel='Правильно из четырёх', ylabel='', xticks=range(5))
    figure.savefig(FIGURES / 'rvc18_comparison.png', dpi=160)
    plt.close(figure)


    thresholds = pd.read_csv(EVIDENCE / "rvc19_threshold_analysis.csv")
    figure, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for key, name, color in [("recall", "Полнота RVC", "#12617a"), ("fpr", "Ложные тревоги REAL", "#ad4827")]:
        ax.plot(thresholds.threshold, thresholds[key], ".-", label=name, color=color)
    ax.axvline(.5, color="#444444", linestyle="--", label="Рабочий порог 0,5")
    ax.set(xlim=(.34, .56), xlabel="Порог FAKE", ylabel="Доля записей", yticks=[0,.25,.5,.75,1])
    ax.grid(alpha=.2)
    ax.legend(loc="center left", bbox_to_anchor=(1, .5))
    figure.savefig(FIGURES / "rvc19_thresholds.png", dpi=180)
    plt.close(figure)


def _style_docx(path: Path, landscape: bool) -> None:
    document = Document(path)
    for section in document.sections:
        section.page_width, section.page_height = Cm(21), Cm(29.7)
        if landscape:
            section.orientation = WD_ORIENT.LANDSCAPE
            section.page_width, section.page_height = Cm(29.7), Cm(21)
        section.left_margin = Cm(3)
        section.right_margin = Cm(1.5)
        section.top_margin = section.bottom_margin = Cm(2)
        footer = section.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        field = OxmlElement("w:fldSimple")
        field.set(qn("w:instr"), "PAGE")
        footer._p.append(field)
    for body_name in ("Normal", "Body Text", "First Paragraph"):
        body = document.styles[body_name]
        body.font.name = "Times New Roman"
        body.font.size = Pt(14)
        body.paragraph_format.line_spacing = 1.5
        body.paragraph_format.first_line_indent = Cm(1.25)
    for name, size in (("Title", 16), ("Heading 1", 15), ("Heading 2", 14), ("Heading 3", 14)):
        if name not in document.styles:
            continue
        style = document.styles[name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.bold = True
        style.paragraph_format.space_before = Pt(8)
        style.paragraph_format.space_after = Pt(5)
        style.paragraph_format.first_line_indent = Cm(0)
    for paragraph in document.paragraphs:
        if paragraph.style.name in {"Normal", "Body Text", "First Paragraph"}:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for table in document.tables:
        table.autofit = True
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.first_line_indent = Cm(0)
                    paragraph.paragraph_format.line_spacing = 1.0
                    for run in cell._tc.xpath(".//w:r"):
                        props = run.find(qn("w:rPr"))
                        if props is None:
                            props = OxmlElement("w:rPr")
                            run.insert(0, props)
                        fonts = props.find(qn("w:rFonts"))
                        if fonts is None:
                            fonts = OxmlElement("w:rFonts")
                            props.append(fonts)
                        fonts.set(qn("w:ascii"), "Times New Roman")
                        fonts.set(qn("w:hAnsi"), "Times New Roman")
                        size = props.find(qn("w:sz"))
                        if size is None:
                            size = OxmlElement("w:sz")
                            props.append(size)
                        size.set(qn("w:val"), str(18 if landscape else 20))
    document.save(path)


def build_one(name: str, landscape: bool) -> None:
    if shutil.which("pandoc") is None:
        raise RuntimeError("Для Word-экспорта требуется Pandoc")
    source = DOCS / f"{name}.md"
    output = DOCS / f"{name}.docx"
    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory) / "output.docx"
        subprocess.run(["pandoc", str(source), "--from=markdown", "--to=docx", "--metadata=lang:ru-RU", f"--resource-path={DOCS}:{FIGURES}", "--output", str(temp)], check=True)
        _style_docx(temp, landscape)
        shutil.copyfile(temp, output)


def main() -> None:
    generate_figures()
    build_one("VKR_EXPERIMENT_RESULTS", landscape=False)
    build_one("VKR_DATASET_RESEARCH", landscape=True)


if __name__ == "__main__":
    main()
