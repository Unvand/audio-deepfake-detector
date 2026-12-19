"""Отдельная панель диагностики C."""

import csv
import json

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6 import QtWidgets as w
from PyQt6.QtCore import QThread, QUrl, pyqtSignal


class Job(QThread):
    message = pyqtSignal(str)
    result = pyqtSignal(dict)

    def run(self):
        try:
            from ..src.desktop_c import analyze, load

            model = load(self.folder, self.device, self.message.emit)
            for path in self.paths:
                if self.isInterruptionRequested():
                    break
                try:
                    row = analyze(
                        path,
                        model,
                        self.isInterruptionRequested,
                        self.message.emit,
                        preview=True,
                    )
                    self.result.emit(dict(row, path=path))
                except InterruptedError:
                    break
                except Exception as exc:  # noqa: BLE001 — граница обработчика Qt
                    self.message.emit(f"{path}: {exc}")
        except Exception as exc:  # noqa: BLE001 — граница обработчика Qt
            self.message.emit(str(exc))


class Panel(w.QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("XLS-R · C / эпоха 15")
        self.resize(830, 600)
        box = w.QVBoxLayout(self)
        box.addWidget(
            w.QLabel(
                "Оценка FAKE ≥ 0,5 выделена цветом. Балл не откалиброван. Границы подделки не установлены."
            )
        )
        self.folder = w.QLineEdit(parent.settings.value("C/path", "models/C"))
        box.addWidget(self.folder)
        bar = w.QHBoxLayout()
        box.addLayout(bar)
        self.device = w.QComboBox()
        self.device.addItems(["auto", "cpu", "cuda"])
        bar.addWidget(self.device)
        self.job = Job(self)
        for name, fn in [
            ("Папка C", self.choose),
            ("Анализ файлов", self.start),
            ("Отмена", self.job.requestInterruption),
            ("▶ / Стоп", self.play),
            ("Отчёт", self.export),
        ]:
            b = w.QPushButton(name)
            b.clicked.connect(fn)
            bar.addWidget(b)
        self.progress = w.QProgressBar()
        box.addWidget(self.progress)
        self.list = w.QListWidget()
        box.addWidget(self.list)
        self.canvas = FigureCanvasQTAgg(Figure(figsize=(7, 3), layout="constrained"))
        box.addWidget(self.canvas)
        self.log = w.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(74)
        box.addWidget(self.log)
        self.rows = []
        self.job.message.connect(self.log.appendPlainText)
        self.job.result.connect(self.add)
        self.job.finished.connect(lambda: self.progress.setRange(0, 1))
        self.list.currentRowChanged.connect(self.plot)
        self.player = None

    def choose(self):
        d = w.QFileDialog.getExistingDirectory(self)
        if d:
            self.folder.setText(d)

    def start(self):
        if self.job.isRunning():
            return
        paths = w.QFileDialog.getOpenFileNames(
            self, "Аудио", "", "Audio (*.wav *.mp3 *.ogg *.flac)"
        )[0]
        if paths:
            self.job.folder = self.folder.text()
            self.parent().settings.setValue("C/path", self.job.folder)
            self.job.device = self.device.currentText()
            self.job.paths = paths
            self.progress.setRange(0, 0)
            self.job.start()

    def add(self, r):
        self.rows.append(r)
        self.list.addItem(
            f"{r['label']}   {r['score']:.4f}   {r['file']}   {r['seconds']:.2f} с   {r['rate']} Гц"
        )
        self.list.setCurrentRow(len(self.rows) - 1)

    def plot(self, i):
        if self.player:
            self.player.stop()
        fig = self.canvas.figure
        fig.clear()
        ax, mel = fig.subplots(1, 2)
        mel.imshow(self.rows[i]["mel"], origin="lower", aspect="auto", cmap="magma")
        mel.set(title="Mel · первое окно", xlabel="Кадр (10 мс)", ylabel="Полоса")
        s = self.rows[i]["segments"]
        ax.bar(
            [4 * j for j in range(len(s))],
            s,
            width=3.8,
            align="edge",
            color=["#bd542e" if v >= 0.5 else "#207786" for v in s],
        )
        ax.axhline(0.5, ls="--")
        ax.set(ylim=(0, 1), xlabel="Начало окна, с", ylabel="FAKE-score")
        self.canvas.draw_idle()

    def play(self):
        if not self.rows:
            return
        try:
            from PyQt6.QtMultimedia import QAudioOutput, QMediaPlayer

            if not self.player:
                self.player = QMediaPlayer(self)
                self.audio = QAudioOutput(self)
                self.player.setAudioOutput(self.audio)
            if self.player.isPlaying():
                self.player.stop()
            else:
                self.player.setSource(
                    QUrl.fromLocalFile(self.rows[self.list.currentRow()]["path"])
                )
                self.player.play()
        except Exception as exc:  # noqa: BLE001 — граница обработчика Qt
            self.log.appendPlainText(str(exc))

    def export(self):
        if not self.rows:
            return
        name = w.QFileDialog.getSaveFileName(
            self, "Отчёт", "scores.json", "JSON (*.json);;CSV (*.csv)"
        )[0]
        if not name:
            return
        rows = [
            {k: v for k, v in r.items() if k not in ("path", "mel")} for r in self.rows
        ]
        try:
            with open(name, "x", encoding="utf8", newline="") as f:
                if name.lower().endswith(".csv"):
                    writer = csv.DictWriter(f, rows[0])
                    writer.writeheader()
                    writer.writerows(rows)
                else:
                    json.dump(rows, f, ensure_ascii=False, indent=2)
        except OSError as exc:
            self.log.appendPlainText(str(exc))

    def reject(self):
        if self.job.isRunning():
            self.job.requestInterruption()
            self.log.appendPlainText("Дождитесь остановки и закройте окно повторно")
            return
        if self.player:
            self.player.stop()
        super().reject()
