# Возвращение к ВКР — анализ синтезированной речи

## Первый день

Сначала сохранить копию каталога FT2 на отдельном носителе, если позволяет квота. Ничего не чистить. Корень всех путей ниже — MyDrive/VKR_RuASD. Для диагностики без GPU открыть №29, выполнить настройку и проверку состояния. При несовпадении SHA, истории или состояния остановиться. Затем открыть [№27 на исходном коммите](https://colab.research.google.com/github/Unvand/audio-deepfake-detector/blob/a69c3a9e2528a09d9472c1fb934719a461e8189c/audio_deepfake_detector/notebooks/27_combined_xlsr_finetuning.ipynb). Даже при открытии этой ссылки обязательно в первой ячейке задать RESUME_COMMIT = 'a69c3a9e2528a09d9472c1fb934719a461e8189c', поскольку внутри клонируется main. Использовать чистую среду T4.

1. Подключить Drive, сверить выведенный commit. Во второй ячейке PILOT=False, UNFREEZE_LAST=2, RUN_ID='combined_ft2_safe_v2'. Остальное без изменений. Не запускать вторую сессию параллельно.
2. Выполнить шаг 3. Нужны combined_dataset_v1/runs/b12ea8b3c3e246b3b55be6b40a75af10, prepared_v1 с CSV, prepared_v1_tar, доступ к ArAD и Hugging Face. Оставить более 10 ГиБ локально, запас на Drive от 1 ГиБ и место для версий. Кэш признаков №25 для FT не нужен.
3. Шаг 4 с RUN_TRAINING=True. На момент проверки ожидается Resume 3 2400. Если уже есть более свежие квитанции, проверить их. Осталось девять обновлений до validation третьей эпохи. После прерывания validation повторяется. Шаг 5 показывает итог. До завершения не переходить к внешней диагностике FT.
4. Критерий — максимум полусуммы F1 по файлам двух корпусов при 0,5. Требовать улучшение среднего без снижения каждого F1 относительно C. Никогда не заменять оригинал. Внешние данные и test не участвуют в выборе.

## Снимок Drive

training_combined_ft_v1/runs/combined_ft2_safe_v2/full/FT2, отдельно pilot/FT2 (закончена одна техническая эпоха). Полный запуск — AdamW 2e-6 и 2e-5, 2 × 8 окон, AMP, seed 42, максимум 5 эпох, patience 2, без преобразований. История содержит две эпохи. По данным API Drive все три SHA-256 совпали с JSON. Бинарное состояние необходимо проверить в №29. Не использовать best для Resume.

| Файл | Эпоха и шаг | SHA-256 |
|---|---|---|
| last0.pth | 3 / 2400 | f80ca0ce77ba3f9a551d04352a068cceb2527ca2f7f29280204a43c559e0a3c5 |
| last1.pth | 3 / 1800 | 24cc4e17e9feff971f4fafa72bbd97cc1d2d2ceda6f3319476a19daca217ce70 |
| best.pth | 2 / 0 | 6fb2148ff83318df70350e2d83d469c6f4b6e3ef3c331a78f673c336a8f50da5 |

## Архив работы

- Основная модель training_combined_v1/runs/combined_frozen_v1/full/C. Копировать best.json, epoch_015.json, epoch_015.pth и history.json вместе. A и B рядом, эпоха 3. XLS-R 300M, masked mean/std и MLP 2048 → 256 → 1. Средний F1 validation 0,966185. Диагностика evaluation_combined_v1/{private,mlaad}, ссылки в конце VKR_EXPERIMENT_RESULTS. На MLAAD 33 ошибки, на личных записях одна. Общие книги, частота и длительность ограничивают выводы.
- training_v1/runs/baseline_cached_v1/best_model.pth — CNN, эпоха 8. training_xlsr_v1/runs/{xlsr_baseline_v1,xlsr_head_recovery_v2}/best_model.pth — историческая эпоха 2 и восстановленная 11. training_arad_xlsr_v1/runs/xlsr_arad_frozen_v1/best_model.pth — ArAD, эпоха 13. Сохранять evaluations, external_test_v1, исходные манифесты, кэши и TAR. Старые эксперименты не возобновлять автоматически.
