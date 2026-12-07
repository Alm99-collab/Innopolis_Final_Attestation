"""Формат входных данных: таблицы, столбцы, типы и ключи.

Формат совпадает с базой ремонтной службы из промежуточных аттестаций. Организация
выгружает те же таблицы из своих систем (учёт производства, мониторинг, журнал УЧПУ,
журнал заявок и нарядов) и загружает их в приложение архивом ZIP с CSV или книгой XLSX.
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Column:
    name: str
    kind: str              # int, float, str, date, datetime, bool
    title: str             # подпись для пользователя
    required: bool = True  # столбец обязателен в загружаемом файле


@dataclass(frozen=True)
class Table:
    name: str
    title: str
    columns: tuple
    key: tuple = ()
    required: bool = True
    refs: tuple = ()       # (столбец, таблица, столбец)
    note: str = ""

    def column(self, name):
        for c in self.columns:
            if c.name == name:
                return c
        raise KeyError(name)

    @property
    def names(self):
        return [c.name for c in self.columns]


def _c(name, kind, title, required=True):
    return Column(name, kind, title, required)


TABLES = {t.name: t for t in [
    Table("workshops", "Цеха", (
        _c("workshop_id", "int", "Код цеха"),
        _c("workshop_name", "str", "Название цеха"),
        _c("building", "str", "Корпус", False),
        _c("climate_control", "bool", "Поддержание температуры в цехе", False),
    ), key=("workshop_id",)),
    Table("machine_types", "Типы станков", (
        _c("type_id", "int", "Код типа"),
        _c("type_name", "str", "Тип станка"),
    ), key=("type_id",)),
    Table("machine_models", "Модели станков", (
        _c("model_id", "int", "Код модели"),
        _c("model_code", "str", "Модель"),
        _c("type_id", "int", "Код типа"),
        _c("cnc_origin", "str", "Система ЧПУ (отечественная, импортная)", False),
        _c("spindle_max_rpm", "float", "Наибольшая частота вращения шпинделя, об/мин", False),
        _c("spindle_power_kw", "float", "Мощность шпинделя, кВт", False),
        _c("tool_changer", "bool", "Автоматическая смена инструмента", False),
    ), key=("model_id",), refs=(("type_id", "machine_types", "type_id"),)),
    Table("machines", "Станочный парк", (
        _c("machine_id", "int", "Код станка"),
        _c("inventory_no", "str", "Инвентарный номер"),
        _c("model_id", "int", "Код модели"),
        _c("workshop_id", "int", "Код цеха", False),
        _c("manufacture_year", "int", "Год выпуска", False),
        _c("commissioning_date", "date", "Дата ввода в эксплуатацию"),
        _c("decommissioning_date", "date", "Дата списания", False),
        _c("criticality", "str", "Категория важности (A, B, C)", False),
        _c("shifts_planned", "int", "Плановое число смен", False),
        _c("status", "str", "Состояние на дату выгрузки", False),
        _c("last_overhaul_date", "date", "Дата последнего капитального ремонта", False),
    ), key=("machine_id",), refs=(("model_id", "machine_models", "model_id"),
                                   ("workshop_id", "workshops", "workshop_id"))),
    Table("operators", "Операторы", (
        _c("operator_id", "int", "Код оператора"),
        _c("tab_no", "str", "Табельный номер", False),
        _c("workshop_id", "int", "Код цеха", False),
        _c("hire_date", "date", "Дата приёма", False),
        _c("grade", "int", "Разряд", False),
    ), key=("operator_id",), required=False),
    Table("materials", "Материалы", (
        _c("material_id", "int", "Код материала"),
        _c("material_grade", "str", "Марка"),
        _c("material_group", "str", "Группа", False),
        _c("machinability", "float", "Обрабатываемость относительно стали 45", False),
    ), key=("material_id",), required=False),
    Table("production_daily", "Суточные сводки по станкам", (
        _c("record_id", "int", "Код записи", False),
        _c("machine_id", "int", "Код станка"),
        _c("work_date", "date", "Дата"),
        _c("operator_id", "int", "Код оператора первой смены", False),
        _c("shifts", "int", "Смен в работе", False),
        _c("run_hours", "float", "Время работы по программе, ч"),
        _c("spindle_load_pct", "float", "Средняя нагрузка шпинделя, %", False),
        _c("material_id", "int", "Код материала", False),
        _c("parts_produced", "float", "Выпущено деталей", False),
        _c("parts_rejected", "float", "Забраковано деталей", False),
    ), key=("record_id",), refs=(("machine_id", "machines", "machine_id"),)),
    Table("sensors", "Датчики мониторинга", (
        _c("sensor_id", "int", "Код датчика"),
        _c("machine_id", "int", "Код станка"),
        _c("installed_on", "date", "Дата установки", False),
        _c("removed_on", "date", "Дата снятия", False),
        _c("vib_unit", "str", "Единица вибрации (мм/с или 0,1 мм/с)", False),
        _c("gateway", "str", "Шлюз", False),
    ), key=("sensor_id",), required=False, refs=(("machine_id", "machines", "machine_id"),)),
    Table("sensor_daily", "Суточные данные мониторинга", (
        _c("reading_id", "int", "Код записи", False),
        _c("sensor_id", "int", "Код датчика"),
        _c("reading_date", "date", "Дата"),
        _c("vibration_rms", "float", "СКЗ виброскорости за сутки"),
        _c("spindle_temp_max", "float", "Наибольшая температура шпинделя, °C", False),
        _c("ambient_temp", "float", "Температура воздуха у станка, °C", False),
    ), key=("reading_id",), required=False, refs=(("sensor_id", "sensors", "sensor_id"),)),
    Table("alarm_codes", "Справочник сообщений УЧПУ", (
        _c("alarm_code", "str", "Код сообщения"),
        _c("alarm_text", "str", "Текст сообщения"),
        _c("severity", "str", "Важность (информация, предупреждение, авария)"),
        _c("component_id", "int", "Узел, к которому относится сообщение", False),
    ), key=("alarm_code",)),
    Table("alarms", "Сообщения УЧПУ", (
        _c("alarm_id", "int", "Код записи", False),
        _c("machine_id", "int", "Код станка"),
        _c("alarm_ts", "datetime", "Время сообщения"),
        _c("alarm_code", "str", "Код сообщения"),
    ), key=("alarm_id",), refs=(("machine_id", "machines", "machine_id"),
                                ("alarm_code", "alarm_codes", "alarm_code"))),
    Table("components", "Узлы станка", (
        _c("component_id", "int", "Код узла"),
        _c("component_name", "str", "Узел"),
        _c("specialist", "str", "Специалист ремонтной службы"),
    ), key=("component_id",)),
    Table("order_types", "Виды нарядов", (
        _c("order_type_id", "int", "Код вида"),
        _c("order_type_name", "str", "Вид наряда"),
        _c("is_planned", "bool", "Плановый", False),
    ), key=("order_type_id",)),
    Table("repair_requests", "Заявки операторов", (
        _c("request_id", "int", "Код заявки"),
        _c("machine_id", "int", "Код станка"),
        _c("operator_id", "int", "Код оператора", False),
        _c("created_at", "datetime", "Время подачи"),
        _c("urgency", "str", "Срочность", False),
        _c("request_text", "str", "Текст заявки"),
    ), key=("request_id",), refs=(("machine_id", "machines", "machine_id"),)),
    Table("maintenance_orders", "Наряды на ТО и ремонт", (
        _c("order_id", "int", "Код наряда"),
        _c("machine_id", "int", "Код станка"),
        _c("order_type_id", "int", "Код вида наряда"),
        _c("request_id", "int", "Код заявки", False),
        _c("opened_at", "datetime", "Открыт"),
        _c("closed_at", "datetime", "Закрыт", False),
        _c("downtime_hours", "float", "Простой, ч", False),
        _c("labor_hours", "float", "Трудозатраты, чел.-ч", False),
        _c("cost_rub", "float", "Затраты, руб.", False),
        _c("component_id", "int", "Узел", False),
        _c("work_text", "str", "Выполненные работы", False),
    ), key=("order_id",), refs=(("machine_id", "machines", "machine_id"),
                                ("order_type_id", "order_types", "order_type_id"),
                                ("component_id", "components", "component_id"))),
]}

# Виды нарядов, которые важны для расчёта. Коды берутся по названию, чтобы своя нумерация
# организации не мешала.
ORDER_KIND_NAMES = {
    "pm": ("плановое то", "то", "техническое обслуживание", "плановое техническое обслуживание"),
    "emergency": ("аварийный ремонт", "внеплановый ремонт", "аварийно-восстановительный ремонт"),
    "overhaul": ("капитальный ремонт",),
    "inspection": ("осмотр", "внеплановый осмотр"),
    "current": ("текущий ремонт",),
}

SEVERITY_NAMES = {
    "info": ("информация",),
    "warning": ("предупреждение",),
    "critical": ("авария",),
}

# Сообщение, которое оператор вызывает сам; о состоянии станка оно не говорит.
OPERATOR_ALARMS = {"E901"}


def table_titles():
    return {name: t.title for name, t in TABLES.items()}
