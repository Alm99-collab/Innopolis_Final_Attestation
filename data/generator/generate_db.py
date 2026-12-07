#!/usr/bin/env python3
"""Генератор учебной базы данных machine_shop.

База описывает работу ремонтной службы механического производства: станочный парк,
суточные сводки по станкам, данные мониторинга, сообщения ЧПУ, заявки операторов и
наряды на ремонт. Все данные синтетические.

Модель, по которой получены данные:
- износ станка копится от наработки, нагрузки на шпиндель и обрабатываемого материала;
  плановое ТО снижает износ, аварийный ремонт узла снижает его сильнее;
- дефект зарождается тем чаще, чем больше износ, возраст станка, жара в цехе и чем
  ближе ввод в эксплуатацию или прошлый ремонт;
- от зарождения дефекта до отказа проходит время, своё для каждого узла; в это время
  дефект заметен по вибрации, температуре, сообщениям ЧПУ, заявкам и браку;
- плановое ТО, осмотр или мелкий ремонт могут найти дефект раньше отказа;
- операторы-новички иногда допускают столкновения.
В данные внесены типичные ошибки учёта: дубликаты, коды «нет связи», выбросы датчиков,
сбои счётчика наработки, незаполненные поля.

Запуск: python3 generate_db.py --out ../db/csv --seed 20261130
"""
import argparse
import csv
import datetime as dt
import json
import math
import pathlib

import numpy as np

import texts

SIM_START = dt.date(2023, 7, 1)     # начало журнала ремонтов
MON_START = dt.date(2024, 1, 1)     # запуск мониторинга, сменных сводок и сбора сообщений ЧПУ
END = dt.date(2026, 10, 31)         # последний день в базе
UNIT_CHANGE = dt.date(2025, 9, 15)  # замена шлюза мониторинга в опытном производстве

WORKSHOPS = [
    # id, название, корпус, кондиционирование
    (1, "Механический цех № 1", "Корпус А", False),
    (2, "Механический цех № 2", "Корпус А", False),
    (3, "Цех точной обработки", "Корпус Б", True),
    (4, "Инструментальный цех", "Корпус Б", True),
    (5, "Опытное производство", "Корпус В", False),
]
CLIMATE = {w[0]: w[3] for w in WORKSHOPS}

TYPES = [(1, "Токарный с ЧПУ"), (2, "Фрезерный с ЧПУ"), (3, "Обрабатывающий центр"), (4, "Шлифовальный с ЧПУ")]
TYPE_MULT = {1: 1.0, 2: 0.9, 3: 1.2, 4: 0.8}
PARTS_PER_HOUR = {1: 3.5, 2: 2.2, 3: 1.8, 4: 5.0}
BASE_LOAD = {1: 0.60, 2: 0.56, 3: 0.64, 4: 0.48}

MODELS = [
    # id, код, тип, система ЧПУ, обороты, мощность, магазин, годы выпуска, базовая вибрация мм/с
    (1, "ТВ-320Ф3", 1, "отечественная", 2000, 11.0, False, (1988, 2006), 1.55),
    (2, "ТВ-400Ф4", 1, "отечественная", 3000, 15.0, False, (2004, 2016), 1.35),
    (3, "LT-52", 1, "импортная", 4500, 15.0, False, (2011, 2025), 1.05),
    (4, "ФВ-450Ф3", 2, "отечественная", 3150, 7.5, False, (1990, 2009), 1.65),
    (5, "VM-6", 2, "импортная", 8000, 11.0, False, (2010, 2024), 1.15),
    (6, "ОЦ-500", 3, "отечественная", 8000, 15.0, True, (2007, 2019), 1.45),
    (7, "VC-850", 3, "импортная", 12000, 18.5, True, (2013, 2025), 1.10),
    (8, "VC-1100", 3, "импортная", 10000, 22.0, True, (2017, 2025), 1.25),
    (9, "ШК-200Ф2", 4, "отечественная", 2500, 5.5, False, (1993, 2011), 1.25),
    (10, "GS-310", 4, "импортная", 3000, 7.5, False, (2014, 2025), 0.95),
]
MODEL = {m[0]: m for m in MODELS}

FLEET = {  # цех: [(модель, число станков)]
    1: [(1, 8), (2, 9), (3, 9), (9, 2)],
    2: [(4, 8), (5, 8), (6, 8)],
    3: [(7, 8), (8, 5), (10, 5), (3, 3)],
    4: [(9, 7), (10, 4), (4, 4), (6, 3), (2, 3)],
    5: [(7, 5), (5, 4), (3, 4), (1, 4), (6, 3)],
}
NEW_MACHINES = [  # станки, введённые за период: цех, модель, дата ввода
    (3, 8, dt.date(2024, 3, 18)), (1, 3, dt.date(2024, 6, 3)), (5, 7, dt.date(2024, 9, 9)),
    (3, 10, dt.date(2024, 11, 25)), (2, 5, dt.date(2025, 2, 10)), (3, 7, dt.date(2025, 4, 21)),
    (1, 3, dt.date(2025, 7, 7)), (5, 8, dt.date(2025, 9, 29)), (2, 5, dt.date(2025, 12, 1)),
    (3, 8, dt.date(2026, 2, 16)), (1, 3, dt.date(2026, 4, 13)), (5, 7, dt.date(2026, 5, 25)),
]

MATERIALS = [
    # id, марка, группа, обрабатываемость относительно стали 45
    (1, "Сталь 45", "конструкционная сталь", 1.00), (2, "40Х", "легированная сталь", 0.85),
    (3, "12Х18Н10Т", "нержавеющая сталь", 0.50), (4, "ВТ6", "титановый сплав", 0.35),
    (5, "Д16Т", "алюминиевый сплав", 3.00), (6, "СЧ20", "серый чугун", 1.10),
    (7, "ЛС59-1", "латунь", 2.50), (8, "Х12МФ", "инструментальная сталь", 0.55),
    (9, "Р6М5", "быстрорежущая сталь", 0.45),
]
MACHINABILITY = {m[0]: m[3] for m in MATERIALS}
MAT_MIX = {
    1: {1: 0.45, 2: 0.25, 3: 0.12, 5: 0.10, 7: 0.08},
    2: {1: 0.35, 2: 0.20, 6: 0.20, 5: 0.20, 3: 0.05},
    3: {2: 0.25, 3: 0.30, 4: 0.20, 5: 0.25},
    4: {8: 0.35, 9: 0.25, 2: 0.25, 1: 0.15},
    5: {4: 0.15, 3: 0.20, 5: 0.25, 1: 0.20, 2: 0.20},
}

COMPONENTS = [
    # id, ключ, название, специалист
    (1, "spindle", "Шпиндельный узел", "механик"),
    (2, "axes", "ШВП и направляющие", "механик"),
    (3, "hydraulics", "Гидросистема", "гидравлик"),
    (4, "coolant", "Система СОЖ", "гидравлик"),
    (5, "electrical", "Электрооборудование и приводы", "электрик"),
    (6, "cnc", "УЧПУ и датчики", "электроник"),
    (7, "atc", "Устройство смены инструмента", "механик"),
    (8, "lube", "Система смазки", "механик"),
]
COMP_ID = {c[1]: c[0] for c in COMPONENTS}

ORDER_TYPES = [(1, "плановое ТО", True), (2, "текущий ремонт", False), (3, "аварийный ремонт", False),
               (4, "капитальный ремонт", True), (5, "осмотр", False)]

ALARM_CODES = [
    ("E101", "Открыта дверь рабочей зоны", "информация"), ("E115", "Ресурс инструмента исчерпан", "информация"),
    ("E203", "Перегрузка привода оси", "предупреждение"), ("E210", "Превышение рассогласования оси", "предупреждение"),
    ("E305", "Перегрев шпинделя", "авария"), ("E402", "Низкое давление в гидросистеме", "предупреждение"),
    ("E410", "Низкий уровень СОЖ", "информация"), ("E412", "Нет давления СОЖ", "предупреждение"),
    ("E501", "Перегрев сервоусилителя", "авария"), ("E507", "Ошибка преобразователя частоты шпинделя", "авария"),
    ("E601", "Ошибка связи с УЧПУ", "авария"), ("E605", "Ошибка датчика положения", "авария"),
    ("E701", "Ошибка смены инструмента", "предупреждение"), ("E705", "Магазин инструментов не в позиции", "предупреждение"),
    ("E801", "Низкий уровень смазки", "информация"), ("E802", "Нет давления в системе смазки", "предупреждение"),
    ("E901", "Аварийный останов кнопкой", "авария"),
]
BASE_ALARM_MIX = {"E101": 0.34, "E115": 0.28, "E410": 0.07, "E203": 0.06, "E210": 0.03, "E901": 0.05,
                  "E801": 0.05, "E402": 0.03, "E701": 0.04, "E305": 0.01, "E501": 0.01, "E601": 0.01,
                  "E605": 0.01, "E507": 0.01}
CRITICAL = {c for c, _, s in ALARM_CODES if s == "авария"}

# Как развивающийся дефект проявляет себя (p — доля пройденного пути до отказа)
DEV = {
    "spindle": dict(vib=1.3, temp=12.0, alarms={"E305": 0.22}, req=0.06, scrap=0.030, pf=(20, 60), det=0.55),
    "axes": dict(vib=0.8, temp=0.0, alarms={"E203": 0.30, "E210": 0.20}, req=0.05, scrap=0.050, pf=(15, 50), det=0.50),
    "hydraulics": dict(vib=0.1, temp=2.0, alarms={"E402": 0.35}, req=0.06, scrap=0.010, pf=(10, 35), det=0.50),
    "coolant": dict(vib=0.0, temp=4.0, alarms={"E410": 0.30, "E412": 0.30}, req=0.05, scrap=0.010, pf=(7, 25), det=0.60),
    "electrical": dict(vib=0.0, temp=1.0, alarms={"E501": 0.40, "E507": 0.30}, req=0.05, scrap=0.000, pf=(0, 7), det=0.15),
    "cnc": dict(vib=0.0, temp=0.0, alarms={"E601": 0.40, "E605": 0.30}, req=0.04, scrap=0.010, pf=(0, 5), det=0.10),
    "atc": dict(vib=0.1, temp=0.0, alarms={"E701": 0.40, "E705": 0.30}, req=0.08, scrap=0.000, pf=(3, 15), det=0.30),
    "lube": dict(vib=0.25, temp=3.0, alarms={"E801": 0.50, "E802": 0.30}, req=0.04, scrap=0.010, pf=(7, 25), det=0.80),
}
REPAIR_HOURS = {"spindle": 70, "axes": 30, "hydraulics": 14, "coolant": 8, "electrical": 10, "cnc": 7, "atc": 16, "lube": 6}
REPAIR_COST = {"spindle": (150e3, 600e3), "axes": (60e3, 250e3), "hydraulics": (20e3, 80e3), "coolant": (8e3, 30e3),
               "electrical": (15e3, 120e3), "cnc": (10e3, 150e3), "atc": (30e3, 150e3), "lube": (5e3, 25e3)}
WEAR_AFTER_REPAIR = {"spindle": 0.45, "axes": 0.55, "lube": 0.75}

P = dict(h0=0.0047, wear_k=0.0009, wear_beta=1.2, age_k=0.05, infant=3.0, infant_tau=90.0,
         post_rep=1.0, post_tau=15.0, heat_k=0.6, crash=0.008, req0=0.03, req_w=0.8,
         frail_sd=0.55, novice_wear=1.3, vib_w=1.0, dev_alarm=6.0, dev_req=3.5, pf_el=(5, 25), pf_cnc=(3, 20))


def holidays():
    out = set()
    for y in range(2023, 2027):
        out |= {dt.date(y, 1, d) for d in range(1, 9)}
        out |= {dt.date(y, 2, 23), dt.date(y, 3, 8), dt.date(y, 5, 1), dt.date(y, 5, 9),
                dt.date(y, 6, 12), dt.date(y, 11, 4), dt.date(y, 12, 31)}
    return out


HOLIDAYS = holidays()


def season(day):
    doy = day.timetuple().tm_yday
    return 0.5 - 0.5 * math.cos(2 * math.pi * (doy - 20) / 365.25)  # 0 в январе, 1 в конце июля


class Gen:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.rows = {k: [] for k in ["machines", "operators", "production_daily", "sensors", "sensor_daily",
                                     "alarms", "repair_requests", "maintenance_orders"]}
        self.ids = dict(record=0, reading=0, alarm=0, request=0, order=0, sensor=0)
        self.truth = []  # для настройки генератора, в базу не идёт

    # --- вспомогательные ---------------------------------------------------------------
    def nid(self, key):
        self.ids[key] += 1
        return self.ids[key]

    def pick(self, mix):
        keys = list(mix)
        w = np.array([mix[k] for k in keys], float)
        return keys[self.rng.choice(len(keys), p=w / w.sum())]

    def typo(self, s):
        r = self.rng
        if r.random() > 0.16:
            return s
        words = s.split(" ")
        idx = [i for i, w in enumerate(words) if len(w) > 4 and w.isalpha()]
        if not idx:
            return s
        i = idx[r.integers(len(idx))]
        w = words[i]
        k = int(r.integers(1, len(w) - 1))
        op = r.integers(3)
        if op == 0:
            w = w[:k] + w[k + 1:]
        elif op == 1:
            w = w[:k - 1] + w[k] + w[k - 1] + w[k + 1:]
        else:
            w = w[:k] + w[k] + w[k:]
        words[i] = w
        return " ".join(words)

    def fill(self, s, rpm=3000):
        r = self.rng
        return (s.replace("{ax}", texts.AXES[r.integers(3)])
                 .replace("{rpm}", str(int(rpm * r.choice([0.5, 0.6, 0.7, 0.8]) // 100 * 100)))
                 .replace("{mm}", str(round(float(r.choice([0.02, 0.03, 0.05, 0.08, 0.1, 0.15])), 2)).replace(".", ",")))

    def request_text(self, comp, rpm, vague_share=0.08, crash=False):
        r = self.rng
        if r.random() < 0.012:
            return r.choice(["", "-", "см. журнал"])
        if crash:
            pool = texts.CRASH[comp] if comp in texts.CRASH else texts.CRASH["spindle"]
            core = self.fill(pool[r.integers(len(pool))], rpm)
        elif r.random() < vague_share:
            core = texts.VAGUE[r.integers(len(texts.VAGUE))]
        else:
            pool = texts.REQUEST[comp]
            parts = [self.fill(pool[r.integers(len(pool))], rpm)]
            if r.random() < 0.30:
                second = self.fill(pool[r.integers(len(pool))], rpm)
                if second != parts[0]:
                    parts.append(second)
            if r.random() < 0.07:  # оператор упоминает соседний узел
                other = list(texts.REQUEST)[r.integers(len(texts.REQUEST))]
                parts.append(self.fill(texts.REQUEST[other][r.integers(len(texts.REQUEST[other]))], rpm))
            core = ", ".join(parts)
        text = (texts.CONTEXT_BEFORE[r.integers(len(texts.CONTEXT_BEFORE))] + core
                + texts.CONTEXT_AFTER[r.integers(len(texts.CONTEXT_AFTER))])
        text = self.typo(text)
        if r.random() < 0.5:
            text = text[0].upper() + text[1:]
        return text

    def work_text(self, comp):
        r = self.rng
        pool = texts.WORK[comp]
        return self.fill(pool[r.integers(len(pool))])

    # --- справочники и станки ------------------------------------------------------------
    def build_fleet(self):
        r = self.rng
        machines = []
        mid = 0
        for ws, lst in FLEET.items():
            for model_id, n in lst:
                for _ in range(n):
                    mid += 1
                    lo, hi = MODEL[model_id][7]
                    year = int(r.integers(lo, min(hi, 2023) + 1))
                    comm = dt.date(min(year + int(r.integers(0, 2)), 2023), int(r.integers(1, 13)), int(r.integers(1, 28)))
                    if MODEL[model_id][3] == "отечественная" and r.random() < 0.2:
                        comm = dt.date(int(r.integers(2010, 2021)), int(r.integers(1, 13)), int(r.integers(1, 28)))
                    if comm >= SIM_START:
                        comm = SIM_START - dt.timedelta(days=int(r.integers(30, 400)))
                    machines.append(dict(id=mid, model=model_id, ws=ws, year=year, comm=comm, decomm=None))
        for ws, model_id, comm in NEW_MACHINES:
            mid += 1
            machines.append(dict(id=mid, model=model_id, ws=ws, year=comm.year - int(r.random() < 0.3),
                                 comm=comm, decomm=None))
        # списание старых станков
        old = [m for m in machines if m["year"] < 2000]
        for m, d in zip([old[i] for i in r.choice(len(old), 5, replace=False)],
                        [dt.date(2025, 2, 3), dt.date(2025, 6, 30), dt.date(2025, 11, 17),
                         dt.date(2026, 3, 2), dt.date(2026, 7, 20)]):
            m["decomm"] = d
        for m in machines:
            t = MODEL[m["model"]][2]
            m["type"] = t
            m["crit"] = self.pick({"A": 0.2, "B": 0.5, "C": 0.3})
            base_sh = {1: 2, 2: 2, 3: 2, 4: 1, 5: 1}[m["ws"]]
            m["shifts"] = int(min(3, base_sh + (m["crit"] == "A") * int(r.random() < 0.6)))
            m["frailty"] = float(np.exp(r.normal(0, P["frail_sd"])))
            m["base_vib"] = MODEL[m["model"]][8] * float(np.exp(r.normal(0, 0.15)))
            m["alarm_rate"] = float(np.exp(r.normal(math.log(0.22), 0.6)))
            m["util"] = float(r.uniform(0.72, 0.95))
            m["pph"] = PARTS_PER_HOUR[t] * float(r.uniform(0.7, 1.3))
            m["lax_pm"] = r.random() < 0.15
            # датчики: у старых отечественных станков ставили в 2024 году
            if m["comm"] >= MON_START:
                m["sensor_on"] = m["comm"] + dt.timedelta(days=int(r.integers(0, 21)))
            elif MODEL[m["model"]][3] == "отечественная" and m["year"] < 2008:
                m["sensor_on"] = dt.date(2024, 2, 1) + dt.timedelta(days=int(r.integers(0, 270)))
            else:
                m["sensor_on"] = MON_START
        # капитальные ремонты за период
        cand = [m for m in machines if m["year"] < 2005 and m["decomm"] is None]
        for m, d in zip([cand[i] for i in r.choice(len(cand), 4, replace=False)],
                        [dt.date(2024, 2, 12), dt.date(2024, 10, 7), dt.date(2025, 5, 19), dt.date(2026, 1, 26)]):
            m["overhaul"] = d
        return machines

    def build_operators(self, machines):
        r = self.rng
        ops = []
        oid = 0
        pools = {}
        for ws in FLEET:
            n_m = sum(1 for m in machines if m["ws"] == ws)
            pools[ws] = []
            for _ in range(int(n_m * 1.3) + 2):
                oid += 1
                hire = dt.date(int(r.integers(1992, 2023)), int(r.integers(1, 13)), int(r.integers(1, 28)))
                ops.append(dict(id=oid, ws=ws, hire=hire, leave=None))
                pools[ws].append(oid)
        # текучесть: часть уходит, на их место приходят новички
        for o in list(ops):
            if r.random() < 0.22:
                leave = SIM_START + dt.timedelta(days=int(r.integers(30, (END - SIM_START).days - 30)))
                o["leave"] = leave
                oid += 1
                hire = leave + dt.timedelta(days=int(r.integers(0, 25)))
                ops.append(dict(id=oid, ws=o["ws"], hire=hire, leave=None))
                pools[o["ws"]].append(oid)
        return ops, pools

    # --- моделирование одного станка -----------------------------------------------------
    def simulate_machine(self, m, ops_by_id, pools):
        r = self.rng
        model = MODEL[m["model"]]
        rpm = model[4]
        t = m["type"]
        W = float(r.uniform(0.3, 1.3)) if m["comm"] < SIM_START else 0.05
        fault = None
        down_until = dt.datetime.combine(SIM_START, dt.time(0))
        last_fail = None
        last_pm = SIM_START - dt.timedelta(days=int(r.integers(0, 100))) if m["comm"] < SIM_START else m["comm"]
        next_pm = self.plan_pm(m, last_pm)
        age_shift = 0.0
        regulars = self.pick_regulars(m, pools, ops_by_id, max(m["comm"], SIM_START))
        mat, mat_until = None, SIM_START
        pending_inspection = None
        sensor_ok_until = None
        outage_left = 0
        day = max(SIM_START, m["comm"])
        stop = m["decomm"] or (END + dt.timedelta(days=1))
        while day < stop:
            weekday = day.weekday()
            if day in HOLIDAYS:
                planned = 0
            elif weekday == 5:
                planned = max(0, m["shifts"] - 1) if r.random() < 0.5 else 0
            elif weekday == 6:
                planned = 1 if r.random() < 0.08 else 0
            else:
                planned = m["shifts"]
            age = (day.year - m["year"]) + (day.timetuple().tm_yday / 365.25) - age_shift
            days_in_service = (day - m["comm"]).days
            amb = self.ambient(m["ws"], day)
            heat = max(0.0, (amb - 21.0) / 5.0)
            # капремонт
            if m.get("overhaul") == day:
                hours = float(r.uniform(25, 40)) * 24
                o_start = dt.datetime.combine(day, dt.time(8))
                self.add_order(m, 4, None, o_start, hours, float(r.uniform(1.2e6, 2.5e6)), None, texts.OVERHAUL)
                down_until = o_start + dt.timedelta(hours=hours)
                W = 0.05
                age_shift += 10.0
                m["frailty"] *= 0.85
                fault = None
                m["last_overhaul"] = day
            # рабочее окно дня
            w_start = dt.datetime.combine(day, dt.time(7))
            w_end = w_start + dt.timedelta(hours=8 * planned)
            down_overlap = max(0.0, (min(w_end, down_until) - w_start).total_seconds() / 3600) if planned else 0.0
            avail = max(0.0, 8 * planned - down_overlap)
            run = avail * m["util"] * float(r.uniform(0.85, 1.0))
            # плановое ТО
            pm_today = False
            if planned and day >= next_pm and down_until <= w_start:
                pm_hours = float(r.uniform(4, 10))
                pm_today = True
                found = None
                if fault is not None:
                    p = fault["p"]
                    if r.random() < DEV[fault["c"]]["det"] * (0.3 + 0.7 * p):
                        found = fault["c"]
                text = r.choice(texts.PM_WORK) if found is None else self.fill(texts.PM_FOUND[found])
                comp_id = COMP_ID[found] if found else None
                self.add_order(m, 1, None, w_start + dt.timedelta(hours=1), pm_hours,
                               float(r.uniform(8e3, 25e3)) + (40e3 if found else 0), comp_id, text)
                run = max(0.0, run - pm_hours)
                good = r.random() > 0.25
                W *= float(r.uniform(0.35, 0.55)) if good else float(r.uniform(0.6, 0.8))
                if found:
                    fault = None
                    W *= 0.8
                last_pm = day
                next_pm = self.plan_pm(m, day)
            # осмотр после аварийного сообщения
            if pending_inspection == day and planned and down_until <= w_start:
                found = fault is not None and r.random() < 0.3 * (0.3 + 0.7 * fault["p"])
                comp = fault["c"] if found else None
                txt = r.choice(texts.INSPECTION) if not found else self.fill(texts.PM_FOUND[comp]).replace("при ТО", "при осмотре")
                hrs = float(r.uniform(1, 2.5))
                self.add_order(m, 5, None, w_start + dt.timedelta(hours=float(r.uniform(0.5, 6))), hrs,
                               float(r.uniform(1e3, 4e3)) + (25e3 if found else 0), COMP_ID[comp] if comp else None, txt)
                run = max(0.0, run - hrs)
                if found:
                    fault = None
                pending_inspection = None
            elif pending_inspection is not None and pending_inspection < day:
                pending_inspection = None
            # материал и нагрузка
            if day >= mat_until:
                mat = self.pick(MAT_MIX[m["ws"]])
                mat_until = day + dt.timedelta(days=int(r.integers(2, 13)))
            mach = MACHINABILITY[mat]
            load = BASE_LOAD[t] + 0.12 * (mach < 0.6) - 0.10 * (mach > 2) + float(r.normal(0, 0.05))
            load = float(min(0.97, max(0.2, load)))
            # оператор
            op = None
            if planned:
                regulars = [o for o in regulars if ops_by_id[o]["leave"] is None or ops_by_id[o]["leave"] > day]
                while len(regulars) < max(1, min(2, m["shifts"])):
                    regulars.append(self.new_regular(m, pools, ops_by_id, day, regulars))
                if r.random() < 0.8:
                    op = regulars[int(r.integers(len(regulars)))]
                else:
                    cand = [o for o in pools[m["ws"]] if ops_by_id[o]["hire"] <= day
                            and (ops_by_id[o]["leave"] is None or ops_by_id[o]["leave"] > day)]
                    op = cand[int(r.integers(len(cand)))]
            novice = op is not None and (day - ops_by_id[op]["hire"]).days < 365
            # износ
            W += P["wear_k"] * run * (0.4 + load) * mach ** -0.5 * (P["novice_wear"] if novice else 1.0)
            # развитие дефекта
            failure = None
            if fault is not None:
                fault["p"] = min(1.0, (day - fault["onset"]).days / max(fault["L"], 1))
                if day >= fault["fail_day"] and run > 0:
                    failure = (fault["c"], False)
            elif run > 0:
                age_mult = 1 + P["age_k"] * max(0.0, age - 8)
                infant = 1 + P["infant"] * math.exp(-days_in_service / P["infant_tau"])
                post = 1 + P["post_rep"] * math.exp(-((day - last_fail).days if last_fail else 999) / P["post_tau"])
                lam = (P["h0"] * TYPE_MULT[t] * m["frailty"] * age_mult * infant * post
                       * math.exp(P["wear_beta"] * W) * (1 + P["heat_k"] * heat) * (0.15 + run / 16))
                if r.random() < lam:
                    c = self.choose_component(m, age, heat, (day - last_pm).days, W)
                    lo, hi = P["pf_el"] if c == "electrical" else P["pf_cnc"] if c == "cnc" else DEV[c]["pf"]
                    L = int(r.integers(lo, hi + 1))
                    fault = dict(c=c, onset=day, L=L, fail_day=day + dt.timedelta(days=L), p=0.0)
                    if L == 0 and run > 0:
                        failure = (c, False)
            if failure is None and novice and run > 0:
                pc = P["crash"] * (2.0 if t == 3 else 1.0) * run / 16
                if r.random() < pc:
                    if t == 3:
                        c = "atc" if r.random() < 0.5 else "spindle"
                    else:
                        c = "spindle" if r.random() < 0.6 else "axes"
                    failure = (c, True)
            pdev = fault["p"] if fault is not None else 0.0
            dev = DEV[fault["c"]] if fault is not None else None
            # мелкие заявки
            if run > 0 and failure is None:
                lam_req = P["req0"] * (1 + P["req_w"] * W) * (0.3 + run / 16) + (dev["req"] * P["dev_req"] * pdev if dev else 0)
                for _ in range(int(r.poisson(lam_req))):
                    from_fault = dev is not None and r.random() < (dev["req"] * P["dev_req"] * pdev) / lam_req
                    comp = fault["c"] if from_fault else self.choose_component(m, age, heat, (day - last_pm).days, W)
                    ts = w_start + dt.timedelta(hours=float(r.uniform(0.2, max(0.5, 8 * planned - 0.5))))
                    req_id = self.add_request(m, op, ts, "обычная" if r.random() < 0.8 else "срочная",
                                              self.request_text(comp, rpm))
                    hrs = float(r.uniform(0.5, 3.0))
                    txt = self.work_text(comp) if r.random() > 0.15 else r.choice(texts.VAGUE_WORK)
                    self.add_order(m, 2, req_id, ts + dt.timedelta(hours=float(r.uniform(0.1, 1.5))), hrs,
                                   float(r.uniform(1e3, 12e3)), self.maybe_null(COMP_ID[comp]), txt)
                    run = max(0.0, run - hrs * 0.6)
                    W *= 0.97
                    if from_fault and r.random() < 0.3 * (0.5 + 0.5 * pdev):
                        fault = None
                        dev = None
                        pdev = 0.0
            # отказ
            if failure is not None:
                c, crash = failure
                ts = w_start + dt.timedelta(hours=float(r.uniform(0.3, max(0.6, 8 * max(planned, 1) - 0.5))))
                req_id = self.add_request(m, op, ts, "авария", self.request_text(c, rpm, crash=crash))
                hours = REPAIR_HOURS[c] * float(np.exp(r.normal(0, 0.55)))
                hours = max(4.0, hours)
                lo, hi = REPAIR_COST[c]
                cost = float(r.uniform(lo, hi))
                o_start = ts + dt.timedelta(hours=float(r.uniform(0.2, 2.0)))
                self.add_order(m, 3, req_id, o_start, hours, cost, self.maybe_null(COMP_ID[c]),
                               self.work_text(c), crash=crash)
                self.truth.append(dict(machine=m["id"], day=day.isoformat(), comp=c, crash=crash))
                down_until = o_start + dt.timedelta(hours=hours)
                run = max(0.0, (o_start - w_start).total_seconds() / 3600 * m["util"])
                W *= WEAR_AFTER_REPAIR.get(c, 0.95)
                last_fail = day
                fault = None
                dev = None
                pdev = 0.0
            # сообщения ЧПУ
            if day >= MON_START and run > 0:
                lam_a = m["alarm_rate"] * (0.3 + run / 16)
                n_base = int(r.poisson(lam_a))
                codes = [self.pick(self.alarm_mix(t)) for _ in range(n_base)]
                if dev is not None:
                    for code, rate in dev["alarms"].items():
                        codes += [code] * int(r.poisson(rate * pdev * P["dev_alarm"]))
                for code in codes:
                    ts = w_start + dt.timedelta(hours=float(r.uniform(0, max(0.3, 8 * planned))))
                    self.rows["alarms"].append([self.nid("alarm"), m["id"], ts.strftime("%Y-%m-%d %H:%M:%S"), code])
                    if code in CRITICAL and code != "E901" and pending_inspection is None and r.random() < 0.25:
                        pending_inspection = day + dt.timedelta(days=1)
            # сменная сводка
            if day >= MON_START and planned:
                parts = int(r.poisson(m["pph"] * run))
                p_scrap = 0.006 + 0.004 * W + (dev["scrap"] * pdev if dev else 0) + 0.012 * novice
                rej = int(r.binomial(parts, min(0.5, p_scrap))) if parts else 0
                hours_out = round(run, 2)
                if r.random() < 0.0004:
                    hours_out = float(r.choice([999.9, 168.0]))
                self.rows["production_daily"].append([self.nid("record"), m["id"], day.isoformat(), op, planned,
                                                      hours_out, round(load * 100, 1), mat, parts, rej])
            # мониторинг
            if day >= m["sensor_on"]:
                if outage_left == 0 and r.random() < 1 / 160:
                    outage_left = int(r.integers(1, 11)) if r.random() < 0.85 else int(r.integers(25, 60))
                if outage_left > 0:
                    outage_left -= 1
                else:
                    self.add_reading(m, day, run, load, W, dev, pdev, amb)
            day += dt.timedelta(days=1)
        m["state_end"] = dict(down=down_until > dt.datetime.combine(END, dt.time(23, 59)))

    # --- события ---------------------------------------------------------------------------
    def plan_pm(self, m, last):
        r = self.rng
        base = 75 if m["crit"] == "A" else 90
        nxt = last + dt.timedelta(days=int(base + r.normal(0, 5)))
        p_delay = 0.15 if m["crit"] == "A" else (0.55 if m["lax_pm"] else 0.30)
        p_delay = min(0.8, p_delay + 0.12 * (m["shifts"] - 1))  # загруженный станок труднее остановить на ТО
        if r.random() < p_delay:
            nxt += dt.timedelta(days=int(r.integers(10, 95)))
        return nxt

    def choose_component(self, m, age, heat, days_since_pm, W):
        t = m["type"]
        w = {
            "spindle": 1.0 * (1 + 0.3 * W),
            "axes": 0.9 * (1 + 0.3 * W),
            "hydraulics": 0.6 * (2.0 if t == 1 else 1.0) * (1.3 if age > 20 else 1.0),
            "coolant": 0.45 * (3.0 if m["ws"] == 2 else 1.0) * (1.6 if t == 4 else 1.0),
            "electrical": 0.7 * (1 + age / 20) * (1 + 0.5 * heat),
            "cnc": 0.5 * (1 + age / 25),
            "atc": 0.9 if t == 3 else 0.0,
            "lube": 0.35 * (1 + max(0, days_since_pm) / 120),
        }
        return self.pick(w)

    def alarm_mix(self, t):
        mix = dict(BASE_ALARM_MIX)
        if t != 3:
            mix.pop("E701")
        if t != 1:
            mix["E402"] = 0.01
        return mix

    def maybe_null(self, comp_id):
        return None if self.rng.random() < 0.12 else comp_id

    def pick_regulars(self, m, pools, ops_by_id, day):
        r = self.rng
        cand = [o for o in pools[m["ws"]] if ops_by_id[o]["hire"] <= day]
        k = max(1, min(2, m["shifts"]))
        return [cand[i] for i in r.choice(len(cand), k, replace=False)]

    def new_regular(self, m, pools, ops_by_id, day, current):
        r = self.rng
        cand = [o for o in pools[m["ws"]] if ops_by_id[o]["hire"] <= day and o not in current
                and (ops_by_id[o]["leave"] is None or ops_by_id[o]["leave"] > day)]
        fresh = [o for o in cand if (day - ops_by_id[o]["hire"]).days < 120]
        if fresh and r.random() < 0.7:
            return fresh[int(r.integers(len(fresh)))]
        return cand[int(r.integers(len(cand)))]

    def ambient(self, ws, day):
        r = self.rng
        if CLIMATE[ws]:
            return 20.5 + float(r.normal(0, 0.6))
        return 15.0 + 10.0 * season(day) + float(r.normal(0, 1.4))

    def add_request(self, m, op, ts, urgency, text):
        rid = self.nid("request")
        self.rows["repair_requests"].append([rid, m["id"], op, ts.strftime("%Y-%m-%d %H:%M:%S"), urgency, text])
        return rid

    def add_order(self, m, otype, req_id, start, hours, cost, comp_id, text, crash=False):
        r = self.rng
        oid = self.nid("order")
        end = start + dt.timedelta(hours=hours)
        opened, closed = start, end
        if r.random() < 0.003:  # перепутаны даты открытия и закрытия
            opened, closed = end, start
        down = round(hours, 2) if r.random() > 0.01 else None
        labor = round(hours * float(r.uniform(0.6, 1.4)) if otype != 4 else hours * 0.5, 2)
        if crash and text:
            text = text + ", причина: столкновение"
        self.rows["maintenance_orders"].append([oid, m["id"], otype, req_id, opened.strftime("%Y-%m-%d %H:%M:%S"),
                                                closed.strftime("%Y-%m-%d %H:%M:%S"), down, labor, round(cost, 2),
                                                comp_id, text])
        return oid

    def add_reading(self, m, day, run, load, W, dev, pdev, amb):
        r = self.rng
        sensor, unit_k = None, 1.0
        for sid, start, stop, k in m["sensor_periods"]:
            if start <= day and (stop is None or day <= stop):
                sensor, unit_k = sid, k
        if sensor is None:
            return
        if run > 1.0:
            age = max(0.0, day.year - m["year"])
            vib = (m["base_vib"] * (1 + 0.006 * age) * (1 + P["vib_w"] * W) * (0.85 + 0.3 * load)
                   * (1 + (dev["vib"] * pdev ** 1.5 if dev else 0)) * float(np.exp(r.normal(0, 0.07))))
            temp = amb + 12 + 18 * load + 4 * W + (dev["temp"] * pdev ** 2 if dev else 0) + float(r.normal(0, 1.5))
        else:
            vib = float(r.uniform(0.15, 0.4))
            temp = amb + float(r.uniform(1, 4))
        if r.random() < 0.0015:
            vib *= float(r.uniform(6, 15))  # датчик плохо закреплён
        vib_out = round(vib * unit_k, 2) if r.random() > 0.01 else None
        temp_out = round(temp, 1) if r.random() > 0.003 else -999.0
        row = [None, sensor, day.isoformat(), vib_out, temp_out, round(amb, 1)]
        row[0] = self.nid("reading")
        self.rows["sensor_daily"].append(row)
        if r.random() < 0.005:  # шлюз прислал запись повторно
            dup = list(row)
            dup[0] = self.nid("reading")
            self.rows["sensor_daily"].append(dup)

    # --- сборка --------------------------------------------------------------------------
    def run(self):
        r = self.rng
        machines = self.build_fleet()
        ops, pools = self.build_operators(machines)
        ops_by_id = {o["id"]: o for o in ops}
        for m in machines:
            # периоды работы датчиков: в опытном производстве после замены шлюза вибрация идёт в 0,1 мм/с
            m["sensor_periods"] = []
            end = m["decomm"]
            if m["ws"] == 5 and m["sensor_on"] < UNIT_CHANGE and (end is None or end > UNIT_CHANGE):
                spans = [(m["sensor_on"], UNIT_CHANGE - dt.timedelta(days=1), "мм/с", "ШС-1", 1.0),
                         (UNIT_CHANGE, end, "0,1 мм/с", "ШС-2", 10.0)]
            elif m["ws"] == 5 and m["sensor_on"] >= UNIT_CHANGE:
                spans = [(m["sensor_on"], end, "0,1 мм/с", "ШС-2", 10.0)]
            else:
                spans = [(m["sensor_on"], end, "мм/с", "ШС-1", 1.0)]
            for start, stop, unit, gw, k in spans:
                sid = self.nid("sensor")
                m["sensor_periods"].append((sid, start, stop, k))
                self.rows["sensors"].append([sid, m["id"], start.isoformat(), stop.isoformat() if stop else None, unit, gw])
        for m in machines:
            self.simulate_machine(m, ops_by_id, pools)
        # станки: текущее состояние на дату выгрузки
        for m in machines:
            if m["decomm"] is not None:
                status = "списан"
            elif m["state_end"]["down"]:
                status = "в ремонте"
            else:
                status = "в работе"
            overhaul = m.get("last_overhaul")
            if overhaul is None and m["year"] < 2008 and r.random() < 0.4:
                overhaul = dt.date(int(r.integers(2012, 2022)), int(r.integers(1, 13)), int(r.integers(1, 28)))
            self.rows["machines"].append([m["id"], f"ИН-{1000 + m['id']}", m["model"], m["ws"], m["year"],
                                          m["comm"].isoformat(), m["decomm"].isoformat() if m["decomm"] else None,
                                          m["crit"], m["shifts"], status,
                                          overhaul.isoformat() if overhaul else None])
        # ошибки ввода в справочнике станков
        rows = self.rows["machines"]
        rows[int(r.integers(len(rows)))][4] = 1900
        for i in r.choice(len(rows), 2, replace=False):
            rows[int(i)][3] = None
        for o in ops:
            grade_exp = (END - o["hire"]).days / 365.25
            grade = 3 if grade_exp < 1 else 4 if grade_exp < 3 else 5 if grade_exp < 10 else 6
            grade = int(min(6, max(2, grade + (1 if r.random() < 0.1 else 0) - (1 if r.random() < 0.1 else 0))))
            self.rows["operators"].append([o["id"], f"Т-{2000 + o['id']}", o["ws"], o["hire"].isoformat(),
                                           grade if r.random() > 0.03 else None])
        return machines

    def write(self, out):
        out = pathlib.Path(out)
        out.mkdir(parents=True, exist_ok=True)
        tables = {
            "workshops": (["workshop_id", "workshop_name", "building", "climate_control"],
                          [list(w) for w in WORKSHOPS]),
            "machine_types": (["type_id", "type_name"], [list(t) for t in TYPES]),
            "machine_models": (["model_id", "model_code", "type_id", "cnc_origin", "spindle_max_rpm",
                                "spindle_power_kw", "tool_changer"], [list(m[:7]) for m in MODELS]),
            "machines": (["machine_id", "inventory_no", "model_id", "workshop_id", "manufacture_year",
                          "commissioning_date", "decommissioning_date", "criticality", "shifts_planned",
                          "status", "last_overhaul_date"], self.rows["machines"]),
            "operators": (["operator_id", "tab_no", "workshop_id", "hire_date", "grade"], self.rows["operators"]),
            "materials": (["material_id", "material_grade", "material_group", "machinability"],
                          [list(m) for m in MATERIALS]),
            "production_daily": (["record_id", "machine_id", "work_date", "operator_id", "shifts", "run_hours",
                                  "spindle_load_pct", "material_id", "parts_produced", "parts_rejected"],
                                 self.rows["production_daily"]),
            "sensors": (["sensor_id", "machine_id", "installed_on", "removed_on", "vib_unit", "gateway"],
                        self.rows["sensors"]),
            "sensor_daily": (["reading_id", "sensor_id", "reading_date", "vibration_rms", "spindle_temp_max",
                              "ambient_temp"], self.rows["sensor_daily"]),
            "alarm_codes": (["alarm_code", "alarm_text", "severity"], [list(a) for a in ALARM_CODES]),
            "alarms": (["alarm_id", "machine_id", "alarm_ts", "alarm_code"], self.rows["alarms"]),
            "components": (["component_id", "component_name", "specialist"],
                           [[c[0], c[2], c[3]] for c in COMPONENTS]),
            "order_types": (["order_type_id", "order_type_name", "is_planned"], [list(o) for o in ORDER_TYPES]),
            "repair_requests": (["request_id", "machine_id", "operator_id", "created_at", "urgency", "request_text"],
                                self.rows["repair_requests"]),
            "maintenance_orders": (["order_id", "machine_id", "order_type_id", "request_id", "opened_at",
                                    "closed_at", "downtime_hours", "labor_hours", "cost_rub", "component_id",
                                    "work_text"], self.rows["maintenance_orders"]),
        }
        counts = {}
        for name, (header, rows) in tables.items():
            if name in ("alarms",):
                rows.sort(key=lambda x: (x[2], x[1]))
                for i, row in enumerate(rows, 1):
                    row[0] = i
            if name in ("repair_requests",):
                rows.sort(key=lambda x: (x[3], x[1]))
                remap = {}
                for i, row in enumerate(rows, 1):
                    remap[row[0]] = i
                    row[0] = i
                for o in self.rows["maintenance_orders"]:
                    if o[3] is not None:
                        o[3] = remap[o[3]]
            if name in ("maintenance_orders", "production_daily", "sensor_daily"):
                key = {"maintenance_orders": lambda x: (min(x[4], x[5]), x[1]),
                       "production_daily": lambda x: (x[2], x[1]),
                       "sensor_daily": lambda x: (x[2], x[1], x[0])}[name]
                rows.sort(key=key)
                for i, row in enumerate(rows, 1):
                    row[0] = i
            with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(header)
                for row in rows:
                    w.writerow(["" if v is None else ("true" if v is True else "false" if v is False else v)
                                for v in row])
            counts[name] = len(rows)
        return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--truth", default=None, help="файл с истинными отказами для настройки")
    ap.add_argument("--params", default=None, help="JSON с изменёнными параметрами модели")
    a = ap.parse_args()
    if a.params:
        P.update(json.loads(a.params))
    g = Gen(a.seed)
    g.run()
    counts = g.write(a.out)
    for k, v in counts.items():
        print(f"{k:20s} {v:8d}")
    if a.truth:
        pathlib.Path(a.truth).write_text(json.dumps(g.truth, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
