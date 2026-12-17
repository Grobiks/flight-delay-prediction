# Ноутбуки Kaggle

Grobiks готовит исходные таблицы BTS и публикует версию Parquet. Ridavio7 может параллельно проверять запросы и признаки на небольшом примере. Названия полей согласованы в [columns.py](../src/flight_delay/columns.py).

Для повторного запуска указываем в начале ноутбука версию входного набора, период и тип устройства. Перед публикацией проверяем вывод ячеек на наличие ключей и личных данных.

## Проверка среды

### Результаты 17 декабря 2026 года

Оба запуска прочитали [версию 1 тестового набора](https://www.kaggle.com/datasets/grobikso/flight-delay-team-13-sample/versions/1). SHA256 входного файла в обоих отчётах совпал с локальным файлом `c06a8a3cc03de048aa0443f433b3ceddcbc839104774f2f9c130d0a1791ba329`.

| Запуск | Среда | Результат |
| --- | --- | --- |
| [CPU, версия 1](https://www.kaggle.com/code/grobikso/flight-delay-team-13-cpu) | Python 3.13.18, Java 17.0.9, Spark 3.5.5, local[2] | После чтения Parquet все 8 строк и 10 полей совпали с исходными данными. Все столбцы сжаты Snappy. В каждом классе по 4 рейса. |
| [GPU, версия 1](https://www.kaggle.com/code/grobikso/flight-delay-team-13-gpu) | Python 3.13.16, CatBoost 1.2.10 | Среда обнаружила два GPU. На устройстве 0 модель прошла три итерации и выдала 8 прогнозов. |

Набор закрытый. Второму участнику предоставлен доступ на чтение. Для проверки со стороны получателя нужно скачать файл под его учётной записью и сравнить хеш.

### Как повторить проверку

В [checks/fixture](checks/fixture) лежат восемь вымышленных рейсов. В каждой группе по четыре примера с одинаковым значением `ArrDel15`. По датам получается три строки для обучения, две для валидации и три для теста. Это данные для проверки кода. Оценивать качество прогноза на них нельзя.

Команды выполняем из корня проекта. Владелец набора и обоих запусков в метаданных указан как `grobikso`. Перед созданием проверьте, что это ваш активный аккаунт. В папке fixture должны быть только dataset-metadata.json и flights_sample.json.

В PowerShell на Windows используйте обратную косую черту в локальных путях. При загрузке через Kaggle CLI 2.2.5 прямые слеши попадают в имя временного файла и вызывают ошибку `Errno 2`. В идентификаторах Kaggle сохраняйте прямой слеш.

```powershell
kaggle datasets list --mine
kaggle datasets create -p .\notebooks\checks\fixture
kaggle datasets files grobikso/flight-delay-team-13-sample
```

Создаём закрытый набор один раз. В настройках доступа Kaggle добавляем второго участника. Он запускает команду просмотра файлов под своей учётной записью и проверяет, что видит `flights_sample.json`. Для независимой проверки содержимого можно скачать файл и посчитать его SHA256.

```powershell
kaggle datasets download grobikso/flight-delay-team-13-sample -p .\runs\sample --unzip
Get-FileHash .\runs\sample\flights_sample.json
```

После появления файла запускаем проверки по отдельности. Для CPU требуется интернет, чтобы установить PySpark и Java. Проверка GPU использует CatBoost из образа Kaggle и расходует квоту ускорителя.

```powershell
kaggle kernels push -p .\notebooks\checks\cpu
kaggle kernels push -p .\notebooks\checks\gpu
kaggle kernels status grobikso/flight-delay-team-13-cpu
kaggle kernels status grobikso/flight-delay-team-13-gpu
```

Когда оба запуска завершатся успешно, скачиваем результаты в отдельные каталоги. Для повторного эксперимента меняем имя папки v1 на номер нового запуска.

```powershell
kaggle kernels output grobikso/flight-delay-team-13-cpu -p .\runs\v1\cpu
kaggle kernels output grobikso/flight-delay-team-13-gpu -p .\runs\v1\gpu
Get-Content .\runs\v1\cpu\cpu.json, .\runs\v1\gpu\gpu.json
```

В `cpu.json` сверяем число рейсов каждого класса после записи и чтения Parquet. В `gpu.json` ожидаем хотя бы одно устройство и восемь прогнозов после обучения. Сравниваем `input_sha256` обоих отчётов с хешем скачанного файла без учёта регистра.

В журнал задачи записываем ссылку на версию набора в Kaggle, версии обоих запусков, хеш, версии библиотек и подтверждение доступа второго участника. Путь к набору в метаданных сам по себе не фиксирует версию. Перед повтором выбираем тот же снимок данных и сверяем хеш.
