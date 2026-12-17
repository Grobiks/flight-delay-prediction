"""Общие поля для подготовки выборок и обучения."""

TARGET = "ArrDel15"

SCHEDULE_COLUMNS = (
    "FlightDate",
    "DayOfWeek",
    "Reporting_Airline",
    "OriginAirportID",
    "DestAirportID",
    "CRSDepTime",
    "CRSArrTime",
    "CRSElapsedTime",
    "Distance",
)
