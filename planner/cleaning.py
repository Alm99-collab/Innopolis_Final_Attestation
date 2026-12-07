"""Проверка и очистка данных.

Правила взяты из разбора базы в промежуточной аттестации 1. Каждое правило пишет в журнал,
сколько записей оно затронуло и что сделано, журнал показывается в разделе «Данные».
Исходные таблицы не меняются, очищенные копии собираются в объект Clean.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .schema import OPERATOR_ALARMS, ORDER_KIND_NAMES, SEVERITY_NAMES, TABLES

VIB_SENSOR_FAULT = 20.0     # мм/с, выше этого показание считается сбоем датчика
TEMP_NO_LINK = -100.0       # °C, ниже этого значение считается кодом «нет связи» (в выгрузке -999)
MAX_DAY_HOURS = 24.0


@dataclass
class Clean:
    machines: pd.DataFrame
    production: pd.DataFrame
    sensor: pd.DataFrame        # станок x день: вибрация в мм/с, температура шпинделя, воздух
    alarms: pd.DataFrame
    requests: pd.DataFrame
    orders: pd.DataFrame
    components: pd.DataFrame
    log: list = field(default_factory=list)
    data_end: pd.Timestamp = None
    data_start: pd.Timestamp = None

    def log_table(self):
        cols = ["правило", "таблица", "записей", "действие"]
        return pd.DataFrame(self.log, columns=cols)


def _norm(s):
    return s.astype(object).map(lambda v: "" if v is None or (isinstance(v, float) and np.isnan(v))
                                else str(v).strip().lower())


def order_kind(order_types):
    """Вид наряда по названию: pm, emergency, overhaul, inspection, current, other."""
    names = _norm(order_types["order_type_name"])
    kind = pd.Series("other", index=order_types.index, dtype=object)
    for k, variants in ORDER_KIND_NAMES.items():
        kind[names.isin(variants)] = k
    return dict(zip(order_types["order_type_id"].astype(int), kind))


def severity_class(alarm_codes):
    sev = _norm(alarm_codes["severity"])
    out = pd.Series("info", index=alarm_codes.index, dtype=object)
    for k, variants in SEVERITY_NAMES.items():
        out[sev.isin(variants)] = k
    out[alarm_codes["alarm_code"].isin(OPERATOR_ALARMS)] = "operator"
    return dict(zip(alarm_codes["alarm_code"], out))


def clean(tables):
    log = []

    def note(rule, table, n, action):
        if n:
            log.append((rule, TABLES[table].title, int(n), action))

    t = {k: v.copy() for k, v in tables.items()}

    # --- станки -------------------------------------------------------------------------------
    m = t["machines"]
    models = t["machine_models"].merge(t["machine_types"], on="type_id", how="left")
    m = m.merge(models[["model_id", "model_code", "type_name", "cnc_origin"]], on="model_id", how="left")
    m = m.merge(t["workshops"][["workshop_id", "workshop_name", "climate_control"]], on="workshop_id", how="left")
    bad_year = m["manufacture_year"].notna() & ((m["manufacture_year"] < 1950) |
                                                (m["manufacture_year"] > m["commissioning_date"].dt.year + 1))
    note("Год выпуска раньше 1950 года или позже ввода в эксплуатацию", "machines", bad_year.sum(),
         "год выпуска считается неизвестным")
    m.loc[bad_year, "manufacture_year"] = pd.NA
    no_ws = m["workshop_name"].isna()
    note("Станок без цеха", "machines", no_ws.sum(), "цех «не указан»")
    m["workshop_name"] = m["workshop_name"].astype(object).where(~no_ws, "не указан")
    m["climate_control"] = m["climate_control"].map({True: "да", False: "нет"}).astype(object)
    m["climate_control"] = m["climate_control"].where(m["climate_control"].notna(), "не указан")
    for col, fill in [("type_name", "не указан"), ("model_code", "не указана"), ("cnc_origin", "не указана"),
                      ("criticality", "не указана")]:
        m[col] = m[col].astype(object).where(m[col].notna(), fill)
    no_comm = m["commissioning_date"].isna()
    note("Нет даты ввода в эксплуатацию", "machines", no_comm.sum(), "станок не участвует в расчёте")
    m = m[~no_comm].reset_index(drop=True)
    known = set(m["machine_id"].astype(int))

    def known_machine(df, table):
        ok = df["machine_id"].isin(known)
        note("Запись по станку, которого нет в справочнике", table, (~ok).sum(), "запись не учитывается")
        return df[ok].copy()

    # --- суточные сводки ------------------------------------------------------------------------
    p = known_machine(t["production_daily"], "production_daily")
    p = p[p["work_date"].notna()]
    dup = p.duplicated(["machine_id", "work_date"], keep="last")
    note("Повторная сводка за один день", "production_daily", dup.sum(), "оставлена последняя")
    p = p[~dup]
    bad_h = (p["run_hours"] > MAX_DAY_HOURS) | (p["run_hours"] < 0)
    note("Наработка за сутки больше 24 ч или меньше нуля (сбой счётчика)", "production_daily", bad_h.sum(),
         "наработка за этот день считается неизвестной")
    p.loc[bad_h, "run_hours"] = np.nan
    for col in ["parts_produced", "parts_rejected"]:
        neg = p[col] < 0
        p.loc[neg, col] = np.nan
    over = p["parts_rejected"] > p["parts_produced"]
    note("Брака больше, чем выпуска", "production_daily", over.sum(), "брак за этот день считается неизвестным")
    p.loc[over, "parts_rejected"] = np.nan
    if len(t["materials"]):
        p = p.merge(t["materials"][["material_id", "machinability"]], on="material_id", how="left")
    else:
        p["machinability"] = np.nan
    if len(t["operators"]):
        p = p.merge(t["operators"][["operator_id", "hire_date"]], on="operator_id", how="left")
    else:
        p["hire_date"] = pd.NaT
    p["novice"] = ((p["work_date"] - p["hire_date"]).dt.days < 365).astype(float)
    p.loc[p["hire_date"].isna(), "novice"] = np.nan
    p = p.reset_index(drop=True)

    # --- мониторинг -----------------------------------------------------------------------------
    sd, sn = t["sensor_daily"], t["sensors"]
    if len(sd) and len(sn):
        sd = sd.merge(sn[["sensor_id", "machine_id", "vib_unit"]], on="sensor_id", how="left")
        sd = known_machine(sd, "sensor_daily")
        sd = sd.sort_values(["sensor_id", "reading_date", "reading_id"])
        dup = sd.duplicated(["sensor_id", "reading_date"], keep="last")
        note("Повторная запись мониторинга за один день", "sensor_daily", dup.sum(), "оставлена последняя")
        sd = sd[~dup]
        unit = _norm(sd["vib_unit"])
        tenth = unit.str.replace(" ", "").isin(["0,1мм/с", "0.1мм/с"])
        note("Шлюз передаёт вибрацию в единицах 0,1 мм/с", "sensor_daily", tenth.sum(), "переведено в мм/с")
        sd["vib"] = np.where(tenth, sd["vibration_rms"] * 0.1, sd["vibration_rms"])
        fault = sd["vib"] > VIB_SENSOR_FAULT
        note(f"Вибрация выше {VIB_SENSOR_FAULT:.0f} мм/с (сбой датчика)", "sensor_daily", fault.sum(),
             "показание исключено")
        sd.loc[fault | (sd["vib"] <= 0), "vib"] = np.nan
        nolink = sd["spindle_temp_max"] < TEMP_NO_LINK
        note("Код «нет связи» вместо температуры шпинделя (-999)", "sensor_daily", nolink.sum(),
             "температура считается неизвестной")
        sd.loc[nolink, "spindle_temp_max"] = np.nan
        sensor = (sd.groupby(["machine_id", "reading_date"], as_index=False)
                  .agg(vib=("vib", "median"), temp=("spindle_temp_max", "max"), ambient=("ambient_temp", "mean")))
    else:
        sensor = pd.DataFrame({"machine_id": pd.Series(dtype="Int64"), "reading_date": pd.Series(dtype="datetime64[ns]"),
                               "vib": pd.Series(dtype=float), "temp": pd.Series(dtype=float),
                               "ambient": pd.Series(dtype=float)})

    # --- сообщения УЧПУ -------------------------------------------------------------------------
    a = known_machine(t["alarms"], "alarms")
    a = a[a["alarm_ts"].notna()]
    dup = a.duplicated(["machine_id", "alarm_ts", "alarm_code"], keep="last")
    note("Повторное сообщение УЧПУ с тем же временем", "alarms", dup.sum(), "оставлено одно")
    a = a[~dup]
    codes = t["alarm_codes"]
    sev = severity_class(codes)
    a["sev"] = a["alarm_code"].map(sev).fillna("info")
    unknown = ~a["alarm_code"].isin(set(codes["alarm_code"]))
    note("Код сообщения, которого нет в справочнике", "alarms", unknown.sum(), "считается информационным")
    a = a.merge(codes[["alarm_code", "component_id"]], on="alarm_code", how="left")
    a = a.reset_index(drop=True)

    # --- заявки и наряды ------------------------------------------------------------------------
    r = known_machine(t["repair_requests"], "repair_requests")
    r = r[r["created_at"].notna()].copy()
    empty = r["request_text"].isna() | (r["request_text"].astype(object).map(lambda v: len(str(v or "")) < 5))
    note("Заявка без содержательного текста", "repair_requests", empty.sum(), "в обучение сети не идёт")
    r["text_ok"] = ~empty

    o = known_machine(t["maintenance_orders"], "maintenance_orders")
    o = o[o["opened_at"].notna()].copy()
    swapped = o["closed_at"].notna() & (o["closed_at"] < o["opened_at"])
    note("Дата закрытия наряда раньше даты открытия", "maintenance_orders", swapped.sum(),
         "началом считается меньшая дата, окончанием большая")
    o["started_at"] = o[["opened_at", "closed_at"]].min(axis=1)
    o["finished_at"] = o[["opened_at", "closed_at"]].max(axis=1)
    o.loc[o["closed_at"].isna(), "finished_at"] = pd.NaT
    kinds = order_kind(t["order_types"])
    o["kind"] = o["order_type_id"].astype("Int64").map(kinds).fillna("other")
    no_comp = (o["kind"] == "emergency") & o["component_id"].isna() & o["closed_at"].notna()
    note("Аварийный ремонт без указания узла", "maintenance_orders", no_comp.sum(),
         "отказ учитывается, узел неизвестен")
    if not (o["kind"] == "emergency").any():
        log.append(("Не найден вид наряда «аварийный ремонт»", TABLES["order_types"].title, 0,
                    "прогноз отказов невозможен, проверьте справочник видов нарядов"))
    comps = t["components"].copy()
    o = o.merge(comps[["component_id", "component_name"]], on="component_id", how="left").reset_index(drop=True)

    ends = [p["work_date"].max(), a["alarm_ts"].max(), o["opened_at"].max(), r["created_at"].max()]
    data_end = max(x for x in ends if pd.notna(x)).normalize()
    data_start = p["work_date"].min() if len(p) else o["opened_at"].min()
    return Clean(machines=m, production=p, sensor=sensor, alarms=a, requests=r.reset_index(drop=True), orders=o,
                 components=comps, log=log, data_end=data_end, data_start=data_start)


SOURCES = [("production", "work_date", "сменные отчёты"), ("sensor", "reading_date", "показания датчиков"),
           ("alarms", "alarm_ts", "сообщения УЧПУ"), ("requests", "created_at", "заявки на ремонт"),
           ("orders", "opened_at", "наряды на работы")]


def stale_sources(clean, date, min_days=7, window=180):
    """Источники, по которым к дате плана давно нет записей.

    Допустимый перерыв равен большему из min_days и четырёх средних интервалов между днями с записями
    за window дней до даты плана. Источник, в котором нет ни одной записи, не проверяется: на заводе
    его может не быть вовсе, и модель это уже учитывает.
    """
    date = pd.Timestamp(date).normalize()
    out = []
    for attr, col, name in SOURCES:
        days = getattr(clean, attr)[col].dropna().dt.normalize()
        days = days[days < date]
        if days.empty:
            continue
        last = days.max()
        gap = int((date - last).days)
        active = days[days >= date - pd.Timedelta(days=window)].nunique()
        allowed = int(np.ceil(max(min_days, 4 * window / active))) if active else window
        if gap > allowed:
            out.append({"источник": name, "последняя запись": last, "дней без записей": gap, "допустимо": allowed})
    return out


def stale_text(stale):
    """Одна фраза для плана и печатных форм, пустая строка, если всё свежее."""
    if not stale:
        return ""
    parts = [f"{s['источник']} последний раз {s['последняя запись']:%d.%m.%Y}" for s in stale]
    return ("Данные к дате плана неполные (" + "; ".join(parts) + "). Прогноз может быть занижен, "
            "проверьте выгрузку.")
