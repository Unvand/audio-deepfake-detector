# Материалы МФТИ и план проверки для детектора речи

Разбор [DeepLearningSchool/Speech](https://github.com/DeepLearningSchool/Speech/tree/3bd6ad5fb11e4b936fa534e5bbe66462d816d831). Номера страниц относятся к PDF. В дереве этой версии не найден общий файл LICENSE. Ссылки приведены для изучения. Код, слайды, веса и аудио не переносились. До заимствования реализации нужно проверить права автора и отдельные условия моделей и корпусов.

## 02. Представления сигнала

[unsolved_DLS_HW2__Beyond_the_Fundamental_A_Spectral_Adventure.ipynb](https://github.com/DeepLearningSchool/Speech/blob/3bd6ad5fb11e4b936fa534e5bbe66462d816d831/week_02_speech_representations/Homework/unsolved_DLS_HW2__Beyond_the_Fundamental_A_Spectral_Adventure.ipynb) · [Lecture 2_ Spectrograms.pdf](https://github.com/DeepLearningSchool/Speech/blob/3bd6ad5fb11e4b936fa534e5bbe66462d816d831/week_02_speech_representations/Lecture/Lecture%202_%20Spectrograms.pdf)

На с. 64, 77 и 82 разобраны оконный спектральный анализ, шаг и шкала Mel. Задание Beyond the Fundamental связывает пики FFT с гармониками инструментов. Для нашей CNN полезно показать, как окно меняет различимость гармоник и переходов. Один пик не доказывает синтез. Сравнить log-Mel и XLS-R на одних записях с одинаковой полосой и маской, отдельно проверить влияние частоты исходника и хвоста с нулями.

## 03. Самообучение

[SSL_Homework.ipynb](https://github.com/DeepLearningSchool/Speech/blob/3bd6ad5fb11e4b936fa534e5bbe66462d816d831/week_03_speech_ssl/Homework/SSL_Homework.ipynb) · [SSL.pdf](https://github.com/DeepLearningSchool/Speech/blob/3bd6ad5fb11e4b936fa534e5bbe66462d816d831/week_03_speech_ssl/Lecture/SSL.pdf) · [SSL_Seminar.ipynb](https://github.com/DeepLearningSchool/Speech/blob/3bd6ad5fb11e4b936fa534e5bbe66462d816d831/week_03_speech_ssl/Practice/SSL_Seminar.ipynb)

Лекция (с. 6, 11, 14) сопоставляет предсказание скрытых единиц и контрастное обучение, wav2vec 2.0 и HuBERT. В семинаре AudioMNIST есть split_indices_by_speaker, ResNet1D/2D, ContrastiveLoss и EvaluationHead. Задание рассматривает NCL. Для начала сравнить линейную голову и небольшой MLP на одном замороженном XLS-R. Затем отдельно разморозить верхние блоки с меньшим шагом и пересчитать признаки. Старый кэш при этом непригоден. Из семинарских преобразований отдельно проверить белый шум, плавное изменение амплитуды и маскирование по времени только на train, с равными вероятностями для обоих классов. Изменение высоты тона может само оставлять следы преобразования. Проверять это отдельным опытом. t-SNE полезна для поиска групп по корпусу, но качество считать на отложенных записях.

## 07. Генерация речи и длительности

[tts_lecture1.pdf](https://github.com/DeepLearningSchool/Speech/blob/3bd6ad5fb11e4b936fa534e5bbe66462d816d831/week_07_speech_tts_1/Lecture/tts_lecture1.pdf) · [seminar.ipynb](https://github.com/DeepLearningSchool/Speech/blob/3bd6ad5fb11e4b936fa534e5bbe66462d816d831/week_07_speech_tts_1/Practice/seminar.ipynb)

Лекция (с. 20–25, 40) разделяет синтез по тексту, преобразование голоса и клонирование, разбирает Tacotron. В практике DurationPredictor и RangePredictor управляют GaussianUpsampling до декодера и Postnet. Возможная подсказка детектору — темп и паузы. Сравнить ошибки в одинаковых диапазонах длительности внутри каждого корпуса. Высокая точность по длительности без сигнала будет поводом пересмотреть состав данных.

## 08. Генерализация на голоса и кодеки

[hw.ipynb](https://github.com/DeepLearningSchool/Speech/blob/3bd6ad5fb11e4b936fa534e5bbe66462d816d831/week_08_speech_tts_2/Homework/hw.ipynb) · [tts_lecture2.pdf](https://github.com/DeepLearningSchool/Speech/blob/3bd6ad5fb11e4b936fa534e5bbe66462d816d831/week_08_speech_tts_2/Lecture/tts_lecture2.pdf) · [seminar2.ipynb](https://github.com/DeepLearningSchool/Speech/blob/3bd6ad5fb11e4b936fa534e5bbe66462d816d831/week_08_speech_tts_2/Practice/seminar2.ipynb)

На с. 6, 23, 38–39 обсуждаются VALL-E, Voicebox, E2 и F5-TTS. Практика с VQ-VAE и косинусным сходством эмбеддингов, задание по адаптации XTTS на минуте и полном материале иллюстрируют различие между сходством с диктором и происхождением сигнала. Проверять подделки новых генераторов отдельно. Для контроля следов кодека применить одно перекодирование к обеим меткам парной выборки разработки и сравнить с исходными файлами.

## 09. Обнаружение подделок

[antispoofing.ipynb](https://github.com/DeepLearningSchool/Speech/blob/3bd6ad5fb11e4b936fa534e5bbe66462d816d831/week_09_speech_deepfakes/Homework/antispoofing.ipynb) · [DLS 2025 _ Deepfakes and How to Detect Them.pdf](https://github.com/DeepLearningSchool/Speech/blob/3bd6ad5fb11e4b936fa534e5bbe66462d816d831/week_09_speech_deepfakes/Lecture/DLS%202025%20_%20Deepfakes%20and%20How%20to%20Detect%20Them.pdf) · [Seminar_Deepfakes_and_XAI.ipynb](https://github.com/DeepLearningSchool/Speech/blob/3bd6ad5fb11e4b936fa534e5bbe66462d816d831/week_09_speech_deepfakes/Practice/Seminar_Deepfakes_and_XAI.ipynb)

На с. 49 показано объединение среднего и стандартного отклонения с вниманием в задаче диктора. На с. 69–76, 82–83 рассматриваются LightCNN, RawNet2, SincLayer и перенос SSL. В семинаре A19 относится к VC, A14 сочетает TTS и VC. В задании LCNN, cross entropy, EER и Grad-CAM. Порядок [spoof_proba, bona_proba] противоположен нашему REAL=0, FAKE=1. Проверять направление score на известных примерах. Для XLS-R сравнить masked mean с объединением среднего и стандартного отклонения только валидных кадров. RawNet2 имеет смысл как отдельная проверка потери информации при переходе к Mel. Карты внимания проверять контролируемой заменой тишины, они не доказывают причину ошибки.

## 11. Малоресурсные языки

[dz.ipynb](https://github.com/DeepLearningSchool/Speech/blob/3bd6ad5fb11e4b936fa534e5bbe66462d816d831/week_11_speech_low_resource_languages/Homework/dz.ipynb) · [DLS_low_resource_ASR.pdf](https://github.com/DeepLearningSchool/Speech/blob/3bd6ad5fb11e4b936fa534e5bbe66462d816d831/week_11_speech_low_resource_languages/Lecture/DLS_low_resource_ASR.pdf) · [dls.ipynb](https://github.com/DeepLearningSchool/Speech/blob/3bd6ad5fb11e4b936fa534e5bbe66462d816d831/week_11_speech_low_resource_languages/Practice/dls.ipynb)

Лекция (с. 6, 31, 35, 37) рассматривает перенос и несовпадение доменов в ASR. В dls.ipynb разобраны мультиязычный Whisper, подготовка батча и ограничение нормы градиента. В dz.ipynb используются взвешивание кыргызского и русского материала, псевдоэпохи и накопление градиентов. Переносим идею контроля вклада корпусов. WER для бинарной задачи неприменим.

## Порядок будущих экспериментов

1. На фиксированной validation сравнить естественные частоты и веса №24 при одной голове. Проверить простую модель по длительности и тишине как контроль. Русская TTS и арабская RVC связаны с языком и корпусом. Даже равные веса не разделяют эти факторы.
2. Менять по одному фактору из разделов 03 и 09 на одинаковых seed. Усреднять FAKE-score по исходным записям. Для выбора заранее зафиксировать среднее F1 двух корпусов, показывать также FP, FN, ROC-AUC и EER каждого. №23 показал, почему ROC-AUC не заменяет полноту при пороге 0,5.
3. Порог калибровать только на данных разработки. MLAAD и знакомые голоса оставить для диагностики. Для итоговой проверки нужны новые русские RVC и естественная речь с сопоставимыми каналами, известными дикторами и разделением по исходной записи и голосу.
