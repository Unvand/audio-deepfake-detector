# Анализ синтезированной речи

Запускаемый PyQt6-прототип для ВКР по обнаружению синтезированной речи.

```bash
pip install -r requirements.txt
python main.py
```

Основной код, notebook и подробное описание находятся в каталоге
[`audio_deepfake_detector`](audio_deepfake_detector/README.md).

- [Архитектура](ARCHITECTURE.md)
- [Инструкция разработчика](DEVELOPMENT.md)
- [Сравнение датасетов](docs/DATASET_COMPARISON.md)
- [Воспроизводимый notebook исследования](audio_deepfake_detector/notebooks/dataset_research.ipynb)
- [Подготовка RuASD и обучение CNN в Colab](docs/RUASD_COLAB.md)
- [Обучение RuASD из локального кэша Colab](audio_deepfake_detector/notebooks/03_ruasd_train_cnn.ipynb)
- [Проверка и продолжение сборки TAR на CPU](audio_deepfake_detector/notebooks/04_ruasd_tar_archives_cpu.ipynb)
- [Восстановление готовых TAR и обучение CNN](audio_deepfake_detector/notebooks/05_ruasd_train_simple.ipynb)
- [Независимая оценка CNN на test_unseen](audio_deepfake_detector/notebooks/06_ruasd_evaluate_cnn.ipynb)
- [Внешняя оценка CNN на своих REAL/FAKE записях](audio_deepfake_detector/notebooks/07_external_audio_evaluation.ipynb)
- [Диагностика обобщения CNN](audio_deepfake_detector/notebooks/08_diagnose_cnn_generalization.ipynb)
- [Журнал экспериментов ВКР](docs/VKR_EXPERIMENT_LOG.md) · [Отчёт Word](docs/VKR_EXPERIMENT_REPORT.docx)
- [Сверенные результаты экспериментов](docs/VKR_EXPERIMENT_RESULTS.md) · [Word](docs/VKR_EXPERIMENT_RESULTS.docx)
- [Исследование датасетов и RVC](docs/VKR_DATASET_RESEARCH.md) · [Word](docs/VKR_DATASET_RESEARCH.docx) · [План следующего обучения](docs/VKR_TRAINING_IMPROVEMENT_PLAN.md)
- [Аудит места Drive и checkpoint XLS-R](docs/VKR_DRIVE_CLEANUP_REPORT.md) · [CPU notebook 12](audio_deepfake_detector/notebooks/12_drive_cleanup.ipynb) · [Восстановление XLS-R notebook 13](audio_deepfake_detector/notebooks/13_xlsr_recover_best_head.ipynb)
- [ArAD: загрузка в Colab](audio_deepfake_detector/notebooks/14_arad_download.ipynb) · [аудит аудио](audio_deepfake_detector/notebooks/15_arad_data_audit.ipynb) · [manifest для XLS-R](audio_deepfake_detector/notebooks/16_arad_prepare_xlsr.ipynb) · [план RVC-корпусов](docs/VKR_RVC_DATASET_DOWNLOAD_PLAN.md)

Тема переключается кнопкой «Тема» рядом с кнопкой анализа и сохраняется между
запусками. Локальные окна «Руководство пользователя» и «О программе» доступны
в меню «Справка».

CNN пока не обучена: приложение честно показывает статус
`МОДЕЛЬ НЕ ЗАГРУЖЕНА` и не генерирует случайные REAL/FAKE-результаты.

- [Аудит данных XLS-R](audio_deepfake_detector/notebooks/09_xlsr_data_audit.ipynb)
- [Обучение XLS-R](audio_deepfake_detector/notebooks/10_xlsr_train.ipynb)
- [Оценка XLS-R и диагностическое сравнение с CNN на тех же REAL/RVC файлах](audio_deepfake_detector/notebooks/11_xlsr_evaluate.ipynb)

Новые Word-отчёты воспроизводятся из Markdown и обезличенных чисел командой `python scripts/build_vkr_research_reports.py` (нужны `pandoc`, `python-docx`, `matplotlib`). Официальный протокол SSD-PT можно пересчитать без аудио командой `python scripts/analyze_ssd_pt_protocol.py SSD_PT_protocols.zip`.

### Подготовка RuASD + ArAD

[Блокнот №24 в Colab](https://colab.research.google.com/github/Unvand/audio-deepfake-detector/blob/main/audio_deepfake_detector/notebooks/24_prepare_combined_dataset.ipynb) · [Запуск и восстановление](docs/COMBINED_DATASET.md) · [Материалы МФТИ](docs/DLS_SPEECH_REVIEW.md) · [Результаты №23](docs/VKR_EXPERIMENT_RESULTS.md)

### XLS-R на RuASD и ArAD

[Colab №25](https://colab.research.google.com/github/Unvand/audio-deepfake-detector/blob/main/audio_deepfake_detector/notebooks/25_combined_xlsr_training.ipynb) · [Пилот, сравнение A/B/C и Resume](docs/COMBINED_XLSR.md)

### Диагностика XLS-R C до fine-tuning

[Открыть №26 в Colab](https://colab.research.google.com/github/Unvand/audio-deepfake-detector/blob/main/audio_deepfake_detector/notebooks/26_combined_xlsr_external_evaluation.ipynb) · [Проверка весов, запуск и сравнение](docs/COMBINED_EXTERNAL.md) · [Результаты №26](docs/evidence/combined26_metrics.csv)

### №27 · Частичное дообучение XLS-R

[Colab №27](https://colab.research.google.com/github/Unvand/audio-deepfake-detector/blob/main/audio_deepfake_detector/notebooks/27_combined_xlsr_finetuning.ipynb) · [Пилот и Resume](docs/COMBINED_FINETUNING.md) · [Методика и источники](docs/VKR_XLSR_FINETUNING.md)

## Возвращение к ВКР

Начните с [состояния проекта и порядка Resume](docs/VKR_PROJECT_RESUME.md). На момент аудита FT2 остановлен на третьей эпохе. №28 оставить закрытым. [Контекст новой сессии](VKR_CONTEXT_FOR_NEW_CHAT.md) · [Исследования](docs/VKR_NEXT_RESEARCH.md) · [Платформы](docs/PLATFORMS.md) · [Теория](docs/VKR_THEORY.docx) · [Вопросы](docs/VKR_DEFENSE.docx) · [Слайды](docs/VKR_DEFENSE.pptx).

Для локальной C выполните в venv `python -m pip install -r requirements-detector.txt`, затем `python main.py`. Выберите пункт «Детектор XLS-R · C» рядом со справкой. Файлы C/15 берутся со своего Drive, список указан в документе Resume. Для QtMultimedia под Linux может потребоваться установка системных библиотек. Не публикуйте результаты частных записей.

Воспроизведение проверок из корня проекта

- `python scripts/shortcut_study.py PATH_23/file_predictions.csv PATH_26_MLAAD/file_predictions.csv`
- `python -m scripts.bench_c models/C PATH_VALIDATION_BLOCKS`
- `python -m scripts.build_defense` с Pandoc, python-pptx, python-docx и matplotlib
