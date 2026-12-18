"""Сборка обзора без загрузки данных, весов или запуска моделей."""

import csv
import re
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
TEAL = "#086a71"
NAVY = "#123755"
RUST = "#ad4c25"


def finish(fig, name):
    fig.savefig(HERE / (name + ".png"), dpi=195, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def diagram(rows, name):
    h = len(rows)
    fig, ax = plt.subplots(figsize=(10, h * 0.92))
    ax.axis("off")
    ax.set(xlim=(0, 10), ylim=(0, h))
    for i, row in enumerate(rows):
        y = h - i - 0.5
        for j, label in enumerate(row):
            x = [0.02, 2.48, 5.42, 8.04][j]
            width = [2.14, 2.62, 2.30, 1.92][j]
            if j > 0:
                ax.annotate(
                    "",
                    xy=(x - 0.01, y),
                    xytext=(x - 0.32, y),
                    arrowprops=dict(arrowstyle="->", color=TEAL),
                )
            ax.add_patch(
                FancyBboxPatch(
                    (x, y - 0.39),
                    width,
                    0.78,
                    boxstyle="round,pad=.01,rounding_size=.065",
                    fc=[NAVY, "#e0ebf4", "#d5efea", "#f6e9df"][j],
                    ec="none",
                )
            )
            ax.text(
                x + width / 2,
                y,
                label,
                ha="center",
                va="center",
                fontsize=11.5,
                color="white" if not j else NAVY,
                weight="bold" if not j else "normal",
            )
    finish(fig, name)


def charts():
    diagram(
        [
            ("RawNet2", "Sinc + ResNet", "GRU, последнее\nсостояние", "FC → 2"),
            (
                "RawGAT-ST",
                "Sinc + ResNet",
                "Графы частот\nи времени",
                "Слияние\nи граф → 2",
            ),
            ("AASIST", "Свёртки и графы", "HS-GAL + MGO", "5 векторов\n→ 2"),
            (
                "RawNet3",
                "ParamSincFB\nи Res2Net",
                "Внимание, μ и σ",
                "Вектор голоса\n256",
            ),
            ("W2V + LLGF", "SSL → LCNN", "BiLSTM × 2\nи среднее", "FC"),
            ("SSL-AASIST", "XLS-R → 128", "Карта → графы", "5 векторов\n→ 2"),
            ("Модель C", "XLS-R → 1 024", "Маска, μ и σ", "MLP → 1"),
        ],
        "architectures",
    )
    diagram(
        [
            ("Контроль", "Кадры XLS-R", "Равные веса\nвалидных кадров", "μ и σ → MLP"),
            ("Опыт", "Те же кадры", "Сеть 1 024 → 128\n→ 1 + softmax", "μ и σ → MLP"),
            ("Обе ветви", "Вероятности окон", "Среднее\nпо файлу", "Порог 0,5"),
        ],
        "next",
    )
    fig, ax = plt.subplots(figsize=(9, 3.9), layout="constrained")
    vals = [6.78, 8.78, 6.41, 3.37, 28.91, 2.18, 1.82]
    labels = [
        "Frozen",
        "Frozen + шум и RIR",
        "FT",
        "FT + шум и RIR",
        "FT + RawBoost",
        "FT + шум, RIR, кодеки",
        "То же, пакет 32",
    ]
    bars = ax.barh(labels, vals, color=[NAVY, NAVY, TEAL, TEAL, RUST, TEAL, TEAL])
    ax.bar_label(bars, labels=[f"{v:.2f}".replace(".", ",") for v in vals], padding=4)
    ax.set(xlim=(0, 33), xlabel="EER, %  ·  MHFA, пакет 120, если не указано иное")
    ax.invert_yaxis()
    ax.spines[["right", "top"]].set_visible(False)
    finish(fig, "ablation")
    with (HERE / "../../evidence/mlaad23_metrics.csv").open() as src:
        rows = [r for r in csv.DictReader(src) if r["mode"] != "D4"]
    fig, ax = plt.subplots(figsize=(9, 3.7), layout="constrained")
    for i, (k, label, color) in enumerate(
        [("fp", "Ложные тревоги", NAVY), ("fn", "Пропуски RVC", RUST)]
    ):
        bars = ax.bar(
            [j + (i - 0.5) * 0.34 for j in range(len(rows))],
            [int(r[k]) for r in rows],
            0.34,
            color=color,
            label=label,
        )
        ax.bar_label(bars, padding=3)
    ax.set(
        xticks=range(len(rows)),
        xticklabels=[r["mode"] for r in rows],
        ylim=(0, 760),
        ylabel="Число ошибок из 921 в классе",
    )
    ax.legend(loc="upper left", ncol=2)
    ax.spines[["right", "top"]].set_visible(False)
    finish(fig, "errors")


def word():
    source = (HERE / "README.md").read_text()
    source = re.sub(r"\[Скачать отчёт Word\].*? · ", "", source)
    source = re.sub(
        r"\]\(((?:\.\./)+[^)]+)\)",
        lambda m: (
            "](https://github.com/Unvand/audio-deepfake-detector/blob/6a5e535bc2f5d84f53dcefbf35b7ad142baa9e05/"
            + (HERE / m[1]).resolve().relative_to(HERE.parents[2]).as_posix()
            + ")"
        ),
        source,
    )
    dest = HERE / "ANTI_SPOOFING.docx"
    subprocess.run(
        [
            "pandoc",
            "-f",
            "markdown",
            "-t",
            "docx",
            "--metadata=lang:ru-RU",
            "-o",
            str(dest),
        ],
        cwd=HERE,
        check=True,
        input=source,
        text=True,
    )
    d = Document(dest)
    s = d.sections[0]
    s.page_width, s.page_height = Cm(21), Cm(29.7)
    s.left_margin, s.right_margin = Cm(2.2), Cm(1.8)
    s.top_margin = s.bottom_margin = Cm(2)
    s.header.paragraphs[0].add_run(
        "ВКР     /     Анализ синтезированной речи                                       Обзор методов"
    ).font.size = Pt(9)
    foot = s.footer.paragraphs[0]
    foot.alignment = 2
    page = OxmlElement("w:fldSimple")
    page.set(qn("w:instr"), "PAGE")
    foot._p.append(page)
    for name in ["Normal", "Body Text", "First Paragraph", "Caption", "Image Caption"]:
        if name not in d.styles:
            continue
        style = d.styles[name]
        style.font.name = "Calibri"
        style.font.size = Pt(10 if "Caption" in name else 11.5)
        style.paragraph_format.line_spacing = 1.12
        style.paragraph_format.space_after = Pt(6)
    for p in d.paragraphs:
        if p.style.name.startswith("Heading"):
            p.paragraph_format.keep_with_next = True
            if re.match(r"^(3|4|5|6|7|8|9|10)\. ", p.text):
                p.paragraph_format.page_break_before = True
        if p._p.xpath(".//w:drawing"):
            p.paragraph_format.keep_with_next = True
    for t in d.tables:
        widths = {
            3: [3.9, 6.2, 6.9],
            4: [3.5, 4.4, 4.5, 4.6],
            5: [4.8, 2.7, 2.8, 3.1, 3.6],
            6: [3.2, 2.1, 3.2, 3, 2.8, 2.7],
        }[len(t.columns)]
        if t.cell(0, 0).text.startswith("Фронтенд"):
            widths = [8, 3, 3, 3]
        if t.cell(0, 0).text.startswith("Система") and "DCF" in t.cell(0, 2).text:
            widths = [4.5, 3.1, 3.3, 6.1]
        t.autofit = False
        for col, w in zip(t.columns, widths, strict=True):
            col.width = Cm(w)
        for i, row in enumerate(t.rows):
            props = row._tr.get_or_add_trPr()
            props.append(OxmlElement("w:cantSplit"))
            if not i:
                props.append(OxmlElement("w:tblHeader"))
            for cell, w in zip(row.cells, widths, strict=True):
                cell.width = Cm(w)
                bg = OxmlElement("w:shd")
                bg.set(
                    qn("w:fill"),
                    "123755" if not i else ("EAF3F6" if i % 2 else "F7F9FA"),
                )
                cell._tc.get_or_add_tcPr().append(bg)
                for p in cell.paragraphs:
                    p.paragraph_format.line_spacing = 1.0
                    p.paragraph_format.space_before = p.paragraph_format.space_after = (
                        Pt(4)
                    )
                    p.alignment = 0
                    for run in p.runs:
                        run.font.size = Pt(9.5)
                        if not i:
                            run.font.color.rgb = RGBColor.from_string("FFFFFF")
                            run.bold = True
    d.save(dest)


if __name__ == "__main__":
    charts()
    word()
