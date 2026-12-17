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


def mlaad_figures() -> None:
    """Рисунки 17–20 по сохранённым CSV, без обращения к WAV и модели."""
    def rows(name):
        with (EVIDENCE / f"mlaad21_{name}.csv").open(encoding="utf8") as stream:
            return list(csv.DictReader(stream))

    def canvas(height):
        fig = Figure(figsize=(8, height), layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(labelsize=12)
        ax.set_axisbelow(True)
        return fig, ax

    def save(name):
        fig.savefig(FIGURES / f"mlaad21_{name}.png", dpi=220, bbox_inches="tight")

    colors = ["#205781", "#b54c22", "#137367", "#674b89"]
    fig, ax = canvas(2.7)
    durations = sorted(rows("duration_analysis"), key=lambda x: ["<4 с", "4–16 с", "≥16 с"].index(x["duration_group"]))
    labels = ["До 4 с", "4 ≤ t < 16 с", "От 16 с"]
    bars = ax.bar(labels, [100 * float(x["fpr"]) for x in durations], width=.56, color=colors[0])
    ax.bar_label(bars, labels=[f"{v.get_height():.2f} %".replace(".", ",") for v in bars], padding=3, fontsize=12)
    ax.set(ylim=(0, 90), ylabel="Ложные тревоги, %")
    ax.grid(axis="y", alpha=.2)
    save("duration")

    fig, ax = canvas(3.7)
    rho = {(r["true_label"], r[""]): r["fake_score"] for r in rows("audio_correlations")}
    fields = ["silence", "seconds", "rms", "peak", "centroid", "flatness"]
    for i, label in enumerate(["REAL", "RVC"]):
        ax.barh([k + (i-.5)*.36 for k in range(6)], [float(rho[str(i), k]) for k in fields],
                height=.34, label=label, color=colors[i])
    ax.set_yticks(range(6), ["Доля тишины", "Длительность", "RMS", "Пик", "Центроид", "Плоскостность"])
    ax.invert_yaxis()
    ax.axvline(0, color="black", lw=.8)
    ax.set_xlabel("Коэффициент Спирмена с FAKE-score", fontsize=12)
    ax.grid(axis="x", alpha=.2)
    ax.legend(loc="lower right", fontsize=12)
    save("rho")

    fig, ax = canvas(3.5)
    modes = [r for r in rows("control_metrics") if r["mode"] != "repeat"]
    for j, (key, label) in enumerate(zip(["accuracy", "f1", "recall", "fpr"], ["Accuracy", "F1", "Полнота RVC", "FPR"])):
        ax.bar([i+(j-1.5)*.19 for i in range(4)], [100*float(r[key]) for r in modes],
               width=.18, color=colors[j], label=label)
    ax.set_xticks(range(4), ["Исходный", "A", "B", "C"])
    ax.set(ylim=(0, 100), ylabel="Значение, %")
    ax.grid(axis="y", alpha=.2)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(.5, 1), fontsize=11)
    save("metrics")

    fig, ax = canvas(3.3)
    delta = rows("deltas")
    for i, label in enumerate(["REAL", "RVC"]):
        ax.boxplot([[float(r["delta_"+mode]) for r in delta if r["true_label"] == str(i)] for mode in "ABC"],
                   positions=[k+(i-.5)*.34 for k in range(3)], widths=.28, patch_artist=True,
                   boxprops=dict(facecolor=colors[i]), medianprops=dict(color="white", linewidth=2),
                   flierprops=dict(markersize=2, alpha=.4, markeredgecolor=colors[i]))
        ax.plot([], [], color=colors[i], lw=7, label=label)
    ax.set_xticks(range(3), list("ABC"))
    ax.axhline(0, color="black", ls="--", lw=.8)
    ax.set_ylabel("Изменение FAKE-score", fontsize=12)
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(.5, 1), fontsize=11)
    save("delta")


def silence_figures() -> None:
    """Графики полного запуска №22, без прогонов модели."""
    def read(name):
        with (EVIDENCE / f"mlaad22_{name}.csv").open(encoding="utf8") as stream:
            return {r["mode"]: r for r in csv.DictReader(stream)}

    metrics, changes = read("metrics"), read("delta")

    def plot(name, labels, lines, ylabel, bars=False):
        fig = Figure(figsize=(8, 3.4), layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        for i, (label, values) in enumerate(lines.items()):
            if bars:
                width = .8 / len(lines)
                ax.bar([j + (i - (len(lines)-1)/2)*width for j in range(len(labels))],
                       values, width=.94*width, label=label)
            else:
                ax.plot(range(len(labels)), values, marker=["o", "s", "^", "D"][i],
                        linestyle=["-", "--", ":", "-."][i], label=label)
        ax.set_xticks(range(len(labels)), labels, fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.tick_params(axis="y", labelsize=11)
        ax.grid(axis="y", alpha=.23)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        if len(lines)>1:
            ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(.5,1), fontsize=11)
        fig.savefig(FIGURES / f"mlaad22_{name}.png", dpi=200, bbox_inches="tight")

    keys = ["fpr", "recall", "f1", "roc_auc"]
    labels = ["Ложные тревоги", "Полнота RVC", "F1", "ROC-AUC"]
    plot("trim", labels, {name: [float(metrics["A1"][prefix+k]) for k in keys]
                          for name, prefix in [("До", "base_"), ("После A1", "")]}, "Значение", True)
    times = ["0", "250", "500", "1000", "2000"]
    plot("silence", [t+" мс" for t in times],
         {label: [float(changes["B"+t][str(i)]) for t in times] for i,label in enumerate(["REAL","RVC"])},
         "Среднее изменение FAKE-score")
    plot("noise", [t+" мс" for t in times],
         {label: [100*float(metrics[k+t]["fpr"]) for t in times] for k,label in [("B","Тишина"),("N","Шум")]},
         "Ложные тревоги, %")
    plot("duration", [f"{i} с" for i in range(1,5)],
         {label: [float(metrics[f"C{i}"][k]) for i in range(1,5)] for k,label in [("fpr","FPR"),("roc_auc","ROC-AUC")]},
         "Значение")
    plot("padding", ["2 с", "3 с", "4 с (исходная)", "6 с"],
         {"Изменение": [1e6*float(metrics[k]["mae"]) for k in ["D2","D2_3","D0","D2_6"]]},
         "Среднее |Δ score| × 10⁶", True)
    plot("standard", labels, {k: [float(metrics[k][key]) for key in keys] for k in ["D0","D3","D4"]},
         "Значение", True)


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
    # Подписи новых таблиц и рисунков остаются на странице с объектом.
    for paragraph in document.paragraphs:
        if paragraph.text.startswith(tuple(f"Таблица {i} —" for i in range(16, 25))):
            paragraph.paragraph_format.keep_with_next = True
    for shape in list(document.inline_shapes)[16:]:
        paragraph = next(shape._inline.iterancestors(qn("w:p")))
        paragraph.get_or_add_pPr().get_or_add_keepNext().val = True
    document.save(path)


def build_one(name: str, landscape: bool) -> None:
    if shutil.which("pandoc") is None:
        raise RuntimeError("Для Word-экспорта требуется Pandoc")
    if name == "VKR_EXPERIMENT_RESULTS":
        mlaad_figures()
        silence_figures()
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
