# Хранение рейсов в Parquet

Исходную таблицу берём из [результата очистки](cleaning.md). Для анализа по месяцам делим её по году и месяцу вылета. Например, для января 2023 года Spark может прочитать только каталог `flights/year=2023/month=1`. При фильтрации указывайте оба поля, иначе в расчёт попадёт январь обоих годов.

При записи используем Snappy и один файл на месяц. Так в каждом разделе лежит примерно полмиллиона рейсов, а число файлов не зависит от числа исходных частей. В задаче №7 сравним время чтения и размер данных на одной и той же выборке.

## Результат первой выгрузки

В [первом запуске Spark 3.5.5](https://www.kaggle.com/code/grobikso/flight-delay-team-13-storage) записал 24 файла Parquet со сжатием Snappy. Через 184 секунды после старта скрипт вывел итог проверки. В [манифесте](storage.json) есть размер, число рейсов и SHA256 каждого файла.

| Показатель | Результат |
| --- | ---: |
| Рейсы за 2023 год | 6 743 402 |
| Рейсы за 2024 год | 6 965 247 |
| Всего рейсов | 13 708 649 |
| Опоздания минимум на 15 минут | 2 836 664 |
| Размер файлов Parquet | 83 230 639 байт |
| Самый маленький файл, февраль 2023 года | 2 933 724 байта |
| Самый большой файл, июль 2024 года | 4 344 976 байт |

После чтения Spark подтвердил совпадение всех строк по 13 исходным полям с учётом повторов. Для скачанных файлов дополнительно проверили SHA256, кодек каждого столбца, типы, даты и распределение меток за каждый месяц. Отменённых и перенаправленных рейсов в таблице нет.

Исходные CSV занимали 6,30 ГБ и содержали полную запись BTS. В итоговой таблице остались 13 полей и только рейсы, прошедшие очистку. Для оценки вклада формата и сжатия в задаче №7 используем одинаковые строки и столбцы.

## Запуск в Kaggle

Выполните из корня проекта в PowerShell

```powershell
kaggle kernels push -p .\notebooks\storage
kaggle kernels status grobikso/flight-delay-team-13-storage
```

Скрипт на CPU подключает выходные файлы задачи №5 через kernel_sources. После успешного запуска для просмотра результатов достаточно скачать манифест.

```powershell
kaggle kernels output grobikso/flight-delay-team-13-storage -p .\runs\storage --page-size 200 --file-pattern '.*storage\.json$'
$storage = Get-Content -Raw .\runs\storage\storage.json | ConvertFrom-Json
$storage | Select-Object rows, partitions, parquet_bytes, row_comparison
$storage.files | Format-Table period, rows, delayed, bytes
```

## Что проверяем

Ожидаем 24 раздела с января 2023 по декабрь 2024 года. В каждом проверяем дату вылета, количество рейсов обоих классов и сжатие всех столбцов. В результате должно быть 13 708 649 записей, включая 2 836 664 опоздания. Эти числа получены на этапе очистки.

После чтения сравниваем типы 13 исходных столбцов, их порядок при сравнении и состав строк с учётом повторов. Spark дополнительно восстанавливает year и month из имён каталогов. Манифест storage.json появляется только после успешных проверок. В нём перечислены пути, объёмы в байтах и SHA256 отдельных файлов.

## Передача набора

Владелец создаёт закрытый Kaggle Dataset из каталога flights и файла storage.json. При загрузке через CLI используйте новую пустую папку для каждой версии. В примере ниже предполагается первая версия запуска. Перед скачиванием сверьте её номер в Kaggle.

```powershell
kaggle kernels output grobikso/flight-delay-team-13-storage/1 -p .\runs\storage-v1 --page-size 200 --file-pattern '.*(storage\.json|\.snappy\.parquet)$'
Copy-Item .\notebooks\storage\dataset-metadata.json .\runs\storage-v1\
Get-ChildItem .\runs\storage-v1\flights -Recurse -Filter *.parquet | Measure-Object
```

Проверьте, что загружены все 24 файла и структура каталогов сохранена. Журнал запуска остаётся локально.

```powershell
kaggle datasets create -p .\runs\storage-v1 -r zip -t --ignore-patterns "*.log"
```

Владелец выдаёт Ridavio7 роль Viewer и передаёт ссылку на конкретную версию. Перед общей работой нужно проверить под вторым аккаунтом, что Kaggle сохранил оба уровня каталогов. В журнале эксперимента укажите версию набора и ссылку на исходный запуск.

## Проверка для Ridavio7

Подключите набор к Kaggle Notebook с запущенной сессией PySpark. Код ищет каталог по имени манифеста. В ноутбуке должна быть подключена одна версия набора.

```python
import json
from pathlib import Path

(manifest,) = Path("/kaggle/input").rglob("storage.json")
info = json.loads(manifest.read_text())
root = manifest.parent / "flights"
flights = spark.read.parquet(str(root))
assert dict(flights.dtypes) == info["schema"]

january = flights.where("year = 2023 AND month = 1")
assert january.count() == 527_197
assert january.where("ArrDel15 = 1").count() == 116_713
assert flights.count() == info["rows"] == 13_708_649
flights.createOrReplaceTempView("flights")
```

Для #9 используйте таблицу flights. Для #10 и #11 берите признаки из [columns.py](../src/flight_delay/columns.py). Поля year и month помогают читать нужный период. Границы выборок проверяйте по FlightDate. Числа для сверки приведены в [отчёте об очистке](cleaning.md).
