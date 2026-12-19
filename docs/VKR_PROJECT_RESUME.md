# Возвращение к ВКР — анализ синтезированной речи

## Первый день

Сначала сохранить копию каталога FT2 на отдельном носителе, если позволяет квота. Ничего не чистить. Корень всех путей ниже — MyDrive/VKR_RuASD. Для диагностики без GPU открыть №29, выполнить настройку и проверку состояния. При несовпадении SHA, истории или состояния остановиться. Затем открыть [№27 на исходном коммите](https://colab.research.google.com/github/Unvand/audio-deepfake-detector/blob/a69c3a9e2528a09d9472c1fb934719a461e8189c/audio_deepfake_detector/notebooks/27_combined_xlsr_finetuning.ipynb). Даже при открытии этой ссылки обязательно в первой ячейке задать RESUME_COMMIT = 'a69c3a9e2528a09d9472c1fb934719a461e8189c', поскольку внутри клонируется main. Использовать чистую среду T4.

1. Подключить Drive, сверить выведенный commit. Во второй ячейке PILOT=False, UNFREEZE_LAST=2, RUN_ID='combined_ft2_safe_v2'. Остальное без изменений. Не запускать вторую сессию параллельно.
2. Выполнить шаг 3. Нужны combined_dataset_v1/runs/b12ea8b3c3e246b3b55be6b40a75af10, prepared_v1 с CSV, prepared_v1_tar, доступ к ArAD и Hugging Face. Оставить более 10 ГиБ локально, запас на Drive от 1 ГиБ и место для версий. Кэш признаков №25 для FT не нужен.
3. Шаг 4 с RUN_TRAINING=True. На момент проверки ожидается Resume 3 2400. Если уже есть более свежие квитанции, проверить их. Осталось девять обновлений до validation третьей эпохи. После прерывания validation повторяется. Шаг 5 показывает итог. До завершения не переходить к внешней диагностике FT.
4. Критерий — максимум полусуммы F1 по файлам двух корпусов при 0,5. Требовать улучшение среднего без снижения каждого F1 относительно C. Никогда не заменять оригинал. Внешние данные и test не участвуют в выборе.

## Снимок Drive

training_combined_ft_v1/runs/combined_ft2_safe_v2/full/FT2, отдельно pilot/FT2 (закончена одна техническая эпоха). Полный запуск — AdamW 2e-6 и 2e-5, 2 × 8 окон, AMP, seed 42, максимум 5 эпох, patience 2, без преобразований. История содержит две эпохи. По данным API Drive все три SHA-256 совпали с JSON. Бинарный best проверен отдельно. 36 тензоров, эпоха 2, метрики совпали с историей. last0 и last1 по 309 МБ превышают лимит коннектора 256 МиБ. Состояние AdamW, scheduler и AMP проверить в №29 до оплаты GPU. Не использовать best для Resume.

| Файл | Эпоха и шаг | SHA-256 |
|---|---|---|
| last0.pth | 3 / 2400 | f80ca0ce77ba3f9a551d04352a068cceb2527ca2f7f29280204a43c559e0a3c5 |
| last1.pth | 3 / 1800 | 24cc4e17e9feff971f4fafa72bbd97cc1d2d2ceda6f3319476a19daca217ce70 |
| best.pth | 2 / 0 | 6fb2148ff83318df70350e2d83d469c6f4b6e3ef3c331a78f673c336a8f50da5 |

## Архив работы

- Основная модель training_combined_v1/runs/combined_frozen_v1/full/C. Копировать best.json, epoch_015.json, epoch_015.pth и history.json вместе. A и B рядом, эпоха 3. XLS-R 300M, masked mean/std и MLP 2048 → 256 → 1. Средний F1 validation 0,966185. Диагностика evaluation_combined_v1/{private,mlaad}, ссылки в конце VKR_EXPERIMENT_RESULTS. На MLAAD 33 ошибки, на личных записях одна. Общие книги, частота и длительность ограничивают выводы.
- training_v1/runs/baseline_cached_v1/best_model.pth — CNN, эпоха 8. training_xlsr_v1/runs/{xlsr_baseline_v1,xlsr_head_recovery_v2}/best_model.pth — историческая эпоха 2 и восстановленная 11. training_arad_xlsr_v1/runs/xlsr_arad_frozen_v1/best_model.pth — ArAD, эпоха 13. Сохранять evaluations, external_test_v1, исходные манифесты, кэши и TAR. Старые эксперименты не возобновлять автоматически.

## Карта блокнотов

В репозитории две серии с номером 01 и отдельный dataset_research. Старые блокноты нужны для происхождения результатов. Не повторять подготовку и очистку ради Resume.

| № | Назначение |
|---|---|
| 01 dataset / dataset_research | Протокол ASVspoof и поиск корпусов |
| 01 RuASD | Подготовка FLAC |
| 02 / 03 / 04 / 05 | CNN, локальный кэш, TAR на CPU, простой Resume CNN |
| 06 / 07 / 08 | Оценка CNN, личная диагностика и ошибки |
| 09 / 10 / 11 | Аудит входа XLS-R, обучение и оценка |
| 12 / 13 | Очистка (не запускать), восстановление лучшей головы |
| 14 / 15 / 16 | Загрузка, аудит и подготовка ArAD |
| 17 / 18 / 19 | Обучение ArAD, внешняя оценка, анализ RVC |
| 20 / 21 / 22 / 23 | MLAAD, ошибки, тишина и padding, предобработка |
| 24 / 25 / 26 / 27 | Объединение, обучение A/B/C, диагностика C, FT2 |

## Новые исследования, пока без результатов

Для каждого номера открыть ссылку ниже в новой среде. Ячейка 1 подключает зависимости и Drive. Далее выбрать MODE из MODES. Последняя ячейка RUN=True запускает один вариант. Повторить с PILOT=False только после пилота. Для №28 и 29 пилота на закрытых данных нет. Везде нужна T4, кроме чтения снимков №29. Папки studies_v1/номер/хеш зависят от кода и настроек. В одной среде не запускать два процесса. Для возврата на прежний код клонировать соответствующую ревизию в /content/studyНОМЕР до шага 1. Проверять место на Drive вручную. Нужны локально более 10 ГиБ, запас RAM под Parquet. Шарды оценок возобновляются по 128 окон, FT по шагам, головы по эпохам. Повтор validation начинается заново. Временные скрытые состояния не пишутся на Drive. Для смеси четырёх слоёв запрашиваются все выходы, при нехватке памяти уменьшить пакет в отдельном опыте.

- [№28 · Итоговая проверка C на test №24](https://colab.research.google.com/github/Unvand/audio-deepfake-detector/blob/main/audio_deepfake_detector/notebooks/28_sealed.ipynb)
- [№29 · Состояние FT2 и повтор validation](https://colab.research.google.com/github/Unvand/audio-deepfake-detector/blob/main/audio_deepfake_detector/notebooks/29_verify_ft.ipynb)
- [№30 · Обучение FT2 с одним преобразованием](https://colab.research.google.com/github/Unvand/audio-deepfake-detector/blob/main/audio_deepfake_detector/notebooks/30_augment.ipynb)
- [№31 · Устойчивость C на validation](https://colab.research.google.com/github/Unvand/audio-deepfake-detector/blob/main/audio_deepfake_detector/notebooks/31_stress.ipynb)
- [№32 · Пулинг замороженных кадров](https://colab.research.google.com/github/Unvand/audio-deepfake-detector/blob/main/audio_deepfake_detector/notebooks/32_pool.ipynb)
- [№33 · Слои XLS-R и их смесь](https://colab.research.google.com/github/Unvand/audio-deepfake-detector/blob/main/audio_deepfake_detector/notebooks/33_layers.ipynb)
- [№34 · Глубина адаптации и LoRA](https://colab.research.google.com/github/Unvand/audio-deepfake-detector/blob/main/audio_deepfake_detector/notebooks/34_adapt.ipynb)
- [№35 · Калибровка на половине validation](https://colab.research.google.com/github/Unvand/audio-deepfake-detector/blob/main/audio_deepfake_detector/notebooks/35_calibration.ipynb)
- [№36 · Агрегация длинных последовательностей](https://colab.research.google.com/github/Unvand/audio-deepfake-detector/blob/main/audio_deepfake_detector/notebooks/36_long.ipynb)

1. №29 сначала ячейки 1–2 на CPU для проверки двух слотов, истории, optimizer, scheduler и scaler. После №27 повторить на T4. Ячейки 3–4 выполняют проверку validation и по флагу EXTERNAL=True диагностику. Нужен прежний доступ к MLAAD. Сравнивать с C при неизменном пороге.
2. №31 сначала clean, затем каждый вид помех отдельно. MP3 и Opus требуют ffmpeg. Для MP3 следить за задержкой кодека. Телефонный режим моделирует только полосу через 8 кГц. №30 запускает FT2 с одним изменением с вероятностью 0,5 для train. room — синтетический отклик, codec — μ-law. Сначала контроль clean.
3. №32 сравнивает четыре способа объединения с новой MLP. №33 сравнивает 8, 16, 24 и смесь 6/12/18/24. №34 — исходная C (0), FT2, FT4 и LoRA q/v двух блоков. LoRA и головы пока используют иной цикл оптимизации. Это проверка осуществимости, для причинного сравнения выровнять шаги, batch и расписание. Для пилота не интерпретировать F1. Сохраняются снимки каждой эпохи головы, учитывать размер Drive.
4. №35 вторично делит validation по хешу исходной записи. Температура и предел FPR 5 % обучаются на первой части, проверяются на второй. Поскольку №25 уже использовал validation для отбора эпохи, это разведочный анализ. Для выпуска нужна свежая development-выборка. №36 сравнивает исходные файлы и искусственные последовательности оценок на 16, 60 и 180 с. Это не локализация и не испытание на реальных монтажах.
5. №28 запускать последним. Зафиксировать C/15, порог 0,5, среднюю вероятность окон и правило исключения менее 400 отсчётов. Только тогда SEAL='FINAL_C_015'. Нужны исходные prepared_v1/test_unseen и ArAD test. Считать метрики по сохранённому split №24. Проверить исключения и отличия от полного официального протокола. Не возвращаться к настройке после вскрытия.

## Приложение и ближайшие проверки

Установить Python 3.11–3.12 в venv, выполнить pip install -r requirements-detector.txt и python main.py из корня. В верхнем меню открыть Детектор XLS-R · C, указать каталог четырёх файлов C, выбрать auto, cpu или cuda и один либо несколько файлов. Первый запуск загружает закреплённый энкодер с Hugging Face (около 1,2 ГБ весов). Оставить запас под кэш и копии тензоров. Этапы видны в журнале, прогресс загрузки HF в терминале. Отмена между пакетами, сетевой вызов не прерывается мгновенно. Экспорт в новый CSV либо JSON содержит имена файлов, не публиковать. Старые вкладки предназначены для акустического анализа. На CPU проверить воспроизведение, несколько кодеков и совпадение с №26 до демонстрации.
