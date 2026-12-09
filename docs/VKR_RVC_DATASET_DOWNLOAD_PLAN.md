# План получения RVC-корпусов для следующего эксперимента

Проверено 9 декабря 2026 года. Скачивание и обучение в рамках этого задания не выполнялись. Отдельные данные и веса в Git не добавляются. Положительный класс проекта: **FAKE=1**.

| Приоритет | Корпус и официальный источник | Лицензия и ограничения | Опубликованный объём | Выборочная загрузка | Отличие от ArAD |
|---|---|---|---|---|---|
| 1 | [ArAD, авторский HF](https://huggingface.co/datasets/DeepFake-Audio-Rangers/Arabic_Audio_Deepfake) | [ODC-By](https://opendatacommons.org/licenses/by/1-0/), атрибуция; арабский язык | 19 561 запись; 1 567 148 799 байт download по карточке | Три train Parquet и один test Parquet по официальному HF API; отдельные WAV не опубликованы | Компактный прямой RVC v2/REAL pilot |
| 2 | [SSD-PT, официальный POLEN](https://datahub.polen.fccn.pt/dataset.xhtml?persistentId=doi:10.57979/UC876E) | CC BY-NC 4.0; некоммерческое использование и атрибуция; португальский язык | 242 156 WAV, 26,4 ГБ полный ZIP по официальной записи; отдельный protocol ZIP ~725,8 КБ | [Протокол отдельно](https://datahub.polen.fccn.pt/api/access/datafile/9191); аудио опубликовано ZIP по split, пофайловый серверный доступ к WAV не подтверждён | Гораздо крупнее, включает RVC и Coqui XTTS-v2; протокол даёт attack type, но speaker ID=`x` |
| 3 | [DEEP-VOICE, авторская публикация](https://arxiv.org/abs/2308.12734) и [HF-упаковка](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/DeepVoice) | HF-упаковка указывает MIT; права на исходные голоса публичных лиц нужно проверить отдельно до использования | Два test Parquet: 280 822 155 и 269 593 868 байт; labels Parquet 32 426 байт (HF API) | По отдельным Parquet через HF API; опубликован только test | Английский RVC и небольшой диагностический набор, нет авторского train/dev для сопоставимого обучения |

## Сначала ArAD

Текущий [официальный API](https://huggingface.co/api/datasets/DeepFake-Audio-Rangers/Arabic_Audio_Deepfake) указывает revision `9dbe1c09acc5907741dcd8c64d7a1d092ff1886d`, поля `audio` и `label`, `0=fake, 1=real`, train 15 648, test 3 913. [Карточка](https://huggingface.co/datasets/DeepFake-Audio-Rangers/Arabic_Audio_Deepfake/raw/main/README.md) описывает RVC v2, WAV 16 кГц и арабскую речь. На момент запуска notebook 14 повторно читает API и фиксирует актуальную ревизию. Официальные [Parquet-файлы](https://huggingface.co/api/datasets/DeepFake-Audio-Rangers/Arabic_Audio_Deepfake/tree/main?recursive=true&expand=true) скачиваются в `/content/datasets/arad/`, на Drive автоматически не копируются. Test можно скачать для аудита, но его нельзя использовать для формирования train/validation или выбора модели.

Блокнот 15 декодирует локальное аудио и формирует проверяемые таблицы. Блокнот 16 выбирает до 2 000 REAL и 2 000 FAKE из **авторского train**, создаёт внутреннюю validation по целым файлам и описывает 4-секундные окна без экспорта отдельных WAV. FAKE трактуется как RVC на основании описания **всего корпуса**; в опубликованной схеме нет `generator_id`, `speaker_id` и идентификатора исходной REAL→RVC пары для каждой строки. Поэтому строгая проверка разделения по дикторам и парам невозможна: это ограничение пилота, не доказанное отсутствие утечки. Арабский язык не заменяет русский внешний RVC-тест.

## Затем SSD-PT

Ранее скачанный [официальный протокол v5](https://datahub.polen.fccn.pt/api/access/datafile/9191) имел MD5 `1f43738e01190d42a5703c6f97cedf1f`; его можно отдельно пересчитать командой `python scripts/analyze_ssd_pt_protocol.py SSD_PT_protocols.zip`. В train по протоколу 77 921 RVC, 82 438 REAL и 9 149 Coqui. Перед аудиозагрузкой открыть официальную запись, проверить актуальную версию/лицензию и реальное свободное место Colab и Drive. ZIP по split может требовать скачивания целого архива ради небольшого поднабора; подтверждённого механизма выборки конкретных WAV по серверному API нет. 9 декабря официальный Dataverse API временно вернул HTTP 503, поэтому новые file ID и текущие размеры отдельных ZIP не заявляются как проверенные.

## DEEP-VOICE как отдельная диагностика

Текущий [HF API](https://huggingface.co/api/datasets/SpeechAntiSpoofingBenchmarks/DeepVoice) показывает только `test`, а [дерево](https://huggingface.co/api/datasets/SpeechAntiSpoofingBenchmarks/DeepVoice/tree/main?recursive=true&expand=true) позволяет загрузить два Parquet по отдельности. Использовать его как независимую проверку после разрешения вопросов прав на исходные голоса. Не смешивать с ArAD train и не выбирать на нём порог после просмотра результатов.

## Защита эксперимента

Каждый manifest должен хранить dataset revision, исходный split, label mapping, SHA аудиобайтов и идентификатор исходной записи. При отсутствии speaker/pair ID записывать `UNKNOWN`. Проверять точные дубли между доступными split, не переносить `test` в обучение, не объединять сегменты одной записи между train/validation. Восемь личных REAL/RVC файлов уже изучены и остаются только исторической диагностикой.
