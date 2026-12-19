"""Из корня проекта выполнить python -m scripts.build_defense."""

from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

from scripts.build_vkr_research_reports import build_one

docs = Path("docs")
fig, ax = plt.subplots(figsize=(11, 5))
ax.axis("off")
for i, row in enumerate(
    [
        ["RuASD + ArAD", "Разделение по файлам", "Окна 4 с и маски"],
        ["Аудиофайл", "Моно · 16 кГц", "XLS-R 300M"],
        ["PyQt6 · отчёт", "Среднее · порог 0,5", "Mean + Std → MLP"],
    ]
):
    for j, t in enumerate(row):
        x, y = 0.16 + j * 0.34, 0.85 - i * 0.35
        ax.text(
            x,
            y,
            t,
            ha="center",
            va="center",
            fontsize=12,
            color="white",
            bbox={
                "boxstyle": "round,pad=.8",
                "fc": ["#14556B", "#15364E", "#985122"][i],
                "ec": "none",
            },
        )
        if j < 2:
            a, b = (x + 0.125, y), (x + 0.215, y)
            ax.annotate(
                "",
                xy=b if i < 2 else a,
                xytext=a if i < 2 else b,
                arrowprops={"arrowstyle": "->", "lw": 2},
            )
for y in (0.85, 0.5):
    ax.annotate(
        "",
        xy=(0.84, y - 0.26),
        xytext=(0.84, y - 0.09),
        arrowprops={"arrowstyle": "->", "lw": 2},
    )
fig.savefig(docs / "generated/system.png", dpi=160, bbox_inches="tight")
slides = Presentation()
slides.slide_width = Inches(13.33)
slides.slide_height = Inches(7.5)


def page(title, body, img=""):
    s = slides.slides.add_slide(slides.slide_layouts[6])

    def text(y, msg, size, color):
        box = s.shapes.add_textbox(Inches(0.7), Inches(y), Inches(12), Inches(1.5))
        box.text_frame.word_wrap = True
        box.text = msg
        for p in box.text_frame.paragraphs:
            p.font.size = Pt(size)
            p.font.name = "Arial"
            p.font.color.rgb = RGBColor.from_string(color)

    text(
        0.15,
        f"ВКР    /    РЕЧЕВЫЕ ТЕХНОЛОГИИ                                      {len(slides.slides):02}",
        13,
        "15766D",
    )
    text(0.58, title, 28, "143650")
    if img:
        path = docs / "generated" / f"{img}.png"
        w, h = Image.open(path).size
        k = min(11.7 / w, 4.45 / h)
        s.shapes.add_picture(
            str(path), Inches((13.33 - w * k) / 2), Inches(1.45), width=Inches(w * k)
        )
    text(6 if img else 2, body, 18 if img else 24, "20566A")


page(
    "Анализ аудиофайлов на предмет синтезированной речи",
    "Задача — отличить подлинную запись от синтеза и конверсии голоса.\n\nОбъект проверки — отдельный файл без эталонной записи диктора.",
)
page(
    "Почему потребовалась вторая модель",
    "На восьми личных записях CNN распознала 2 из 8.\n\nXLS-R на одном RuASD пропустил все четыре RVC.\n\nГипотеза — совместить русскую речь и другой корпус с конверсией голоса.",
)
page(
    "Данные и контроль пересечений",
    "Разделение до сегментации. Исключено 99 конфликтующих исходных записей. Закрытый test зарезервирован.",
    "combined24_counts",
)
page(
    "От волны до решения",
    "Энкодер предобучен. В №25 обновлялись только параметры классификатора.",
    "system",
)
page(
    "Сравнение на одной validation",
    "Средний файловый F1 двух корпусов. Вариант C с MLP достиг 0,966185 на эпохе 15.",
    "combined25_heads",
)
page(
    "Выбор эпохи",
    "Решение о выборе головы принято до внешней диагностики.",
    "combined25_learning",
)
page(
    "Внешняя диагностика C",
    "MLAAD — 17 ложных тревог и 16 пропусков. Личные записи — один пропуск.",
    "combined26_cm",
)
page(
    "Ранжирование и решение",
    "Все 921 пары упорядочены верно. При пороге 0,5 ошибочно определены 33 отдельных файла.",
    "combined26_scores",
)
page(
    "Что ограничивает выводы",
    "Три чтеца MLAAD. Пять общих книг с RuASD.\n\nИсходная частота полностью разделяет классы MLAAD. Длительность разделяет восемь личных записей.\n\nНеобходимы новые дикторы и единые условия записи.",
)
page(
    "Результат работы",
    "Рабочий вариант — замороженная C и приложение PyQt6.\n\nFT2 пока улучшил среднее ценой снижения F1 ArAD.\n\nСледующий этап — завершить FT2 и проверить устойчивость до финального теста.",
)
slides.save(docs / "VKR_DEFENSE.pptx")
for name in [
    "VKR_THEORY",
    "VKR_DEFENSE",
    "VKR_PROJECT_RESUME",
    "VKR_EXPERIMENT_RESULTS",
    "VKR_NEXT_RESEARCH",
]:
    build_one(name, False)
