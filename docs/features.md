# Подготовка признаков

`transform_features(df)` принимает очищенный Spark DataFrame и возвращает `(X, y)`.
Функция не обучает кодировщики и не вычисляет статистики: это делается только после
временного разделения данных, причём `fit` выполняется исключительно на train.

## Выходные признаки

| Поле | Тип / смысл |
|---|---|
| `departure_hour` | Целый местный час планового вылета; `2400` трактуется как `0` |
| `month` | Месяц из `FlightDate`, 1–12 |
| `day_of_week` | День недели BTS: понедельник=1, воскресенье=7 |
| `is_weekend` | 1 для субботы и воскресенья, иначе 0 |
| `season` | `winter` (12,1,2), `spring` (3–5), `summer` (6–8), `autumn` (9–11) |
| `route` | Направленный маршрут `OriginAirportID->DestAirportID` |
| `Reporting_Airline` | Категория перевозчика |
| `OriginAirportID` | Категория аэропорта отправления |
| `DestAirportID` | Категория аэропорта назначения |
| `Distance` | Расстояние BTS |
| `CRSElapsedTime` | Плановая длительность; не вычисляется из местных часов |

`ArrDel15` возвращается отдельно как `y`. `FlightDate`, `CRSArrTime`, `Cancelled`,
`Diverted` и `Flight_Number_Reporting_Airline` не входят в `X`. Последний остаётся
аудиторским идентификатором в исходном наборе.

Пропущенные строковые категории получают `__UNKNOWN__`. Неизвестные при обучении
категории в test сохраняются как собственные значения; используемый далее кодировщик
должен иметь явную политику `handle_unknown`/unknown bucket. Числовые признаки не
масштабируются и не импутируются этой функцией.

## Пример одной записи

Вход:

| Поле | Значение |
|---|---|
| `FlightDate` | `2023-01-02` |
| `DayOfWeek` | `1` |
| `Reporting_Airline` | `AA` |
| `OriginAirportID` | `12478` |
| `DestAirportID` | `12892` |
| `CRSDepTime` | `0800` |
| `CRSArrTime` | `1000` |
| `CRSElapsedTime` | `120.0` |
| `Distance` | `500.0` |
| `ArrDel15` | `1` |

Выход `X`:

| Признак | Значение |
|---|---|
| `departure_hour` | `8` |
| `month` | `1` |
| `day_of_week` | `1` |
| `is_weekend` | `0` |
| `season` | `winter` |
| `route` | `12478->12892` |
| `Reporting_Airline` | `AA` |
| `OriginAirportID` | `12478` |
| `DestAirportID` | `12892` |
| `Distance` | `500.0` |
| `CRSElapsedTime` | `120.0` |

Выход `y`: `ArrDel15 = 1`.

## Проверки

Обычные тесты используют только искусственные строки и не читают `runs/`.
Полный тест на контрольных 17 100 рейсах запускается отдельно через переменную
`FLIGHT_DELAY_SCHEMA_SAMPLE`; см. команду в `tests/test_features_integration.py`.
