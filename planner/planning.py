"""Слой решений: план осмотров, объяснение причин, узел для проверки, ожидаемый эффект.

План: на дату плана все допущенные станки получают вероятность отказа в ближайшие 30 дней,
в список осмотра входят K станков с наибольшим риском (K задаёт начальник ремонтной службы
по числу бригад). Для каждого станка указываются главные сигналы (что сильнее всего подняло риск),
узел для проверки и исполнитель.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from . import evaluation as ev
from .risk import feature_lists, make_pipeline

def _n(x, digits=0, sign=False):
    """Число с десятичной запятой для подписей."""
    return (f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}").replace(".", ",").replace("-", "\u2212")


# группы признаков для объяснения: подпись, признаки, как показать значение
SIGNALS = [
    ("warn", "предупреждения УЧПУ", ["warning_alarms_7d", "warning_alarms_30d", "alarms_30d"],
     lambda r: f"{_n(r['warning_alarms_7d'])} за 7 дней, {_n(r['warning_alarms_30d'])} за 30 дней"),
    ("open", "сообщения УЧПУ без наряда", ["open_alarms_7d"],
     lambda r: f"{_n(r['open_alarms_7d'])} за 7 дней"),
    ("crit", "аварийные сообщения УЧПУ", ["critical_alarms_7d", "critical_alarms_30d"],
     lambda r: f"{_n(r['critical_alarms_7d'])} за 7 дней, {_n(r['critical_alarms_30d'])} за 30 дней"),
    ("vib", "вибрация шпинделя", ["vib_median_30d", "vib_trend", "vib_rise_7d"],
     lambda r: "нет данных" if pd.isna(r["vib_median_30d"]) else
     f"{_n(r['vib_median_30d'], 2)} мм/с" + ("" if pd.isna(r["vib_rise_7d"]) else
                                            f", за неделю {_n(r['vib_rise_7d'], 2, sign=True)}")),
    ("temp", "нагрев шпинделя", ["temp_rise_30d", "temp_rise_7d"],
     lambda r: "нет данных" if pd.isna(r["temp_rise_30d"]) else f"{_n(r['temp_rise_30d'], 1)} °C над воздухом"),
    ("req", "заявки оператора", ["requests_30d", "urgent_requests_30d"],
     lambda r: f"{_n(r['requests_30d'])} за 30 дней, срочных {_n(r['urgent_requests_30d'])}"),
    ("fail", "повторные отказы", ["failures_180d", "days_since_failure"],
     lambda r: f"{_n(r['failures_180d'])} за 180 дней"),
    ("pm", "наработка после ТО", ["run_hours_since_pm", "days_since_pm"],
     lambda r: ("нет данных" if pd.isna(r["run_hours_since_pm"]) else f"{_n(r['run_hours_since_pm'])} ч") +
     ("" if pd.isna(r["days_since_pm"]) else f", {_n(r['days_since_pm'])} дн.")),
    ("scrap", "брак", ["scrap_rate_30d"],
     lambda r: "нет данных" if pd.isna(r["scrap_rate_30d"]) else f"{_n(100 * r['scrap_rate_30d'], 1)} %"),
    ("load", "загрузка станка", ["run_hours_30d", "avg_load_30d", "hard_material_share"],
     lambda r: "нет данных" if pd.isna(r["run_hours_30d"]) else f"{_n(r['run_hours_30d'])} ч за 30 дней"),
    ("new", "новый станок", ["new_machine", "days_in_service"],
     lambda r: f"{_n(r['days_in_service'])} дн. в эксплуатации"),
]
SIGNAL_TITLE = {k: t for k, t, _, _ in SIGNALS}

ACTION = {
    "Шпиндельный узел": "вибродиагностика шпинделя, проверка подшипников и нагрева",
    "ШВП и направляющие": "проверка люфтов ШВП, смазки направляющих, рассогласования осей",
    "Гидросистема": "проверка давления, утечек и фильтров гидростанции",
    "Система СОЖ": "проверка насоса, фильтров и уровня СОЖ",
    "Электрооборудование и приводы": "проверка сервоусилителей, охлаждения шкафа, контактов",
    "УЧПУ и датчики": "проверка связи, датчиков положения и кабелей",
    "Устройство смены инструмента": "проверка магазина и механизма смены инструмента",
    "Система смазки": "проверка уровня, насоса и дозаторов смазки",
}
SIGNAL_ACTION = {
    "warn": "разобрать коды предупреждений и проверить указанные узлы",
    "open": "осмотреть узлы, по которым есть сообщения УЧПУ без наряда",
    "crit": "проверить электрооборудование, приводы и УЧПУ по кодам аварий",
    "vib": "провести вибродиагностику шпинделя и ШВП",
    "temp": "проверить смазку и охлаждение шпинделя",
    "req": "разобрать заявки оператора за месяц и осмотреть указанные узлы",
    "fail": "найти корневую причину повторных отказов",
    "pm": "провести плановое ТО досрочно",
    "scrap": "проверить геометрию и люфты",
    "load": "проверить режимы и состояние станка после интенсивной загрузки",
    "new": "проверить монтаж и наладку с поставщиком",
}


def typical_values(frame, columns):
    """Типичные значения признаков по парку (медиана, для категорий самое частое)."""
    t = {}
    for c in columns:
        s = frame[c]
        if s.dtype == object or isinstance(s.dtype, pd.StringDtype) or str(s.dtype) == "str":
            mode = s.dropna().mode()
            t[c] = mode.iloc[0] if len(mode) else None
        else:
            t[c] = float(s.median()) if s.notna().any() else np.nan
    return t


def explain(model, frame, typical, top=2, min_effect=0.02):
    """Вклад групп сигналов: насколько снизится вероятность, если сигнал вернётся к типичному уровню парка."""
    base = model.predict_proba(frame)[:, 1]
    effects = {}
    for key, title, cols, _ in SIGNALS:
        cols = [c for c in cols if c in frame.columns]
        if not cols:
            continue
        X = frame.copy()
        for c in cols:
            X[c] = typical.get(c, np.nan)
        effects[key] = base - model.predict_proba(X)[:, 1]
    eff = pd.DataFrame(effects, index=frame.index)
    main, detail = [], []
    for i in frame.index:
        row = eff.loc[i].sort_values(ascending=False)
        keys = [k for k, v in row.items() if v >= min_effect][:top]
        main.append(keys)
        detail.append({k: float(row[k]) for k in keys})
    return base, eff, main, detail


class ComponentModel:
    """Какой узел вероятнее откажет у станка, если отказ случится: модель обучается на строках с отказом."""

    def __init__(self):
        self.pipe = None
        self.classes = []
        self.columns = []
        self.report = {}

    @staticmethod
    def columns_for(frame):
        cols = [c for c in frame.columns if c.startswith("alarms_c") and c.endswith("_30d")]
        cols += ["warning_alarms_7d", "critical_alarms_7d", "vib_median_30d", "vib_trend", "vib_rise_7d",
                 "temp_rise_30d", "temp_rise_7d", "scrap_rate_30d", "requests_30d", "type_name", "cnc_origin",
                 "machine_age_years", "new_machine"]
        return [c for c in cols if c in frame.columns]

    def fit(self, frame):
        d = frame[(frame["failure_30d"] == 1) & frame["failure_component"].notna()]
        self.columns = self.columns_for(frame)
        num, cnt, cat = feature_lists(self.columns)
        self.pipe = make_pipeline(LogisticRegression(C=0.3, max_iter=5000), num, cnt, cat)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.pipe.fit(d[self.columns], d["failure_component"].astype(str))
        self.classes = list(self.pipe.classes_)
        return self

    def predict_proba(self, frame):
        return self.pipe.predict_proba(frame[self.columns])

    def top(self, frame, k=2):
        p = self.predict_proba(frame)
        order = np.argsort(-p, axis=1)[:, :k]
        return [[(self.classes[j], float(p[i, j])) for j in order[i]] for i in range(len(frame))]


def evaluate_components(train_frame, test_frame):
    """Точность подсказки узла на тестовых отказах против подсказки «самый частый узел у этого типа станка»."""
    cm = ComponentModel().fit(train_frame)
    te = test_frame[(test_frame["failure_30d"] == 1) & test_frame["failure_component"].notna()]
    if len(te) == 0:
        return cm, {}
    tops = cm.top(te, k=3)
    truth = te["failure_component"].astype(str).to_numpy()
    acc1 = np.mean([t[0][0] == y for t, y in zip(tops, truth)])
    acc2 = np.mean([y in (t[0][0], t[1][0]) for t, y in zip(tops, truth)])
    tr = train_frame[(train_frame["failure_30d"] == 1) & train_frame["failure_component"].notna()]
    prior = tr.groupby("type_name")["failure_component"].agg(lambda s: list(s.value_counts().index[:2]))
    overall = list(tr["failure_component"].value_counts().index[:2])
    pr = [prior.get(t, overall) for t in te["type_name"]]
    p1 = np.mean([p[0] == y for p, y in zip(pr, truth)])
    p2 = np.mean([y in p[:2] for p, y in zip(pr, truth)])
    return cm, {"отказов в тесте": int(len(te)), "модель, верный узел первым": float(acc1),
                "модель, верный узел среди двух": float(acc2), "по типу станка, первым": float(p1),
                "по типу станка, среди двух": float(p2)}


def make_plan(snapshot, model, component_model, specialist, capacity, typical, order="risk", cost_by_criticality=None):
    """План осмотров на дату. snapshot: признаки допущенных станков на дату плана."""
    f = snapshot.reset_index(drop=True).copy()
    p, eff, main, detail = explain(model, f, typical)
    f["вероятность"] = p
    if order == "loss" and cost_by_criticality:
        weight = f["criticality"].map(cost_by_criticality).fillna(1.0)
        f["приоритет"] = p * weight
    else:
        f["приоритет"] = p
    f["ранг"] = f["приоритет"].rank(ascending=False, method="first").astype(int)
    f["в плане"] = f["ранг"] <= capacity
    tops = component_model.top(f, k=2) if component_model is not None else [[("", 0.0), ("", 0.0)]] * len(f)
    f["узел"] = [t[0][0] for t in tops]
    f["узел, вероятность"] = [t[0][1] for t in tops]
    f["второй узел"] = [t[1][0] if len(t) > 1 else "" for t in tops]
    f["исполнитель"] = f["узел"].map(specialist).fillna("")
    f["сигналы"] = [", ".join(SIGNAL_TITLE[k] for k in keys) if keys else "явного сигнала нет" for keys in main]
    f["сигналы_ключи"] = main
    f["вклады"] = detail
    rec = []
    for i in range(len(f)):
        comp = f.at[i, "узел"]
        keys = main[i]
        if comp in ACTION:
            rec.append(ACTION[comp])
        elif keys:
            rec.append(SIGNAL_ACTION[keys[0]])
        else:
            rec.append("осмотр по общему перечню")
    f["что проверить"] = rec
    return f.sort_values("ранг").reset_index(drop=True), eff


# ---------------------------------------------------------------------------------------------
# экономика по журналу нарядов

def order_statistics(clean):
    """Средние простои и затраты по журналу: аварийный ремонт по узлам, осмотр, найденная неисправность."""
    o = clean.orders
    em = o[o["kind"] == "emergency"]
    ins = o[o["kind"] == "inspection"]
    pm = o[o["kind"] == "pm"]
    years = max((clean.data_end - o["started_at"].min()).days / 365.25, 0.1)
    by_comp = em.groupby(em["component_name"].fillna("узел не указан")).agg(
        отказов=("order_id", "size"), простой_ч=("downtime_hours", "mean"), затраты_руб=("cost_rub", "mean"))
    found = pd.concat([ins[ins["component_id"].notna()], pm[pm["component_id"].notna()]])

    def find_rate(kind_orders):
        k = kind_orders
        if len(k) == 0:
            return np.nan, 0, 0
        foundn = int(k["component_id"].notna().sum())
        missed = 0
        em_by_m = {m: g["started_at"].to_numpy() for m, g in em.groupby("machine_id")}
        for _, r in k[k["component_id"].isna()].iterrows():
            st = em_by_m.get(r["machine_id"])
            if st is None:
                continue
            dtt = (st - np.datetime64(r["started_at"])) / np.timedelta64(1, "D")
            missed += bool(((dtt > 0) & (dtt <= 30)).any())
        return (foundn / (foundn + missed) if foundn + missed else np.nan), foundn, missed

    fr_ins, f_ins, m_ins = find_rate(ins)
    fr_pm, f_pm, m_pm = find_rate(pm)
    return {
        "лет в журнале": years,
        "аварийных ремонтов в год": len(em) / years,
        "аварийный ремонт, простой ч": float(em["downtime_hours"].mean()),
        "аварийный ремонт, затраты руб": float(em["cost_rub"].mean()),
        "осмотр, простой ч": float(ins.loc[ins["component_id"].isna(), "downtime_hours"].mean()) if len(ins) else 2.0,
        "осмотр, затраты руб": float(ins.loc[ins["component_id"].isna(), "cost_rub"].mean()) if len(ins) else 3000.0,
        "плановое устранение, простой ч": float(found["downtime_hours"].mean()) if len(found) else 4.0,
        "плановое устранение, затраты руб": float(found["cost_rub"].mean()) if len(found) else 30000.0,
        "осмотр находит неисправность": fr_ins, "осмотр, найдено": f_ins, "осмотр, пропущено": m_ins,
        "ТО находит неисправность": fr_pm, "ТО, найдено": f_pm, "ТО, пропущено": m_pm,
        "по узлам": by_comp.reset_index().rename(columns={"component_name": "узел"}),
    }


def effect(stats, capture, fleet, k, find_rate, hour_value=0.0, period_days=30):
    """Годовой эффект списка осмотра ёмкостью k станков за период при доле пойманных отказов capture."""
    periods = 365.0 / period_days
    failures = stats["аварийных ремонтов в год"]
    prevented = failures * capture * find_rate
    d_hours = stats["аварийный ремонт, простой ч"] - stats["плановое устранение, простой ч"]
    d_cost = stats["аварийный ремонт, затраты руб"] - stats["плановое устранение, затраты руб"]
    inspections = k * periods
    ins_cost = inspections * stats["осмотр, затраты руб"]
    ins_hours = inspections * stats["осмотр, простой ч"]
    saved_hours = prevented * d_hours
    saved_cost = prevented * d_cost
    net = saved_cost + hour_value * saved_hours - ins_cost - hour_value * ins_hours
    return {"осмотров в год": inspections, "предотвращено отказов в год": prevented,
            "меньше аварийного простоя, ч": saved_hours, "экономия на ремонтах, руб": saved_cost,
            "затраты на осмотры, руб": ins_cost, "простой на осмотрах, ч": ins_hours, "итог, руб в год": net}


def capture_interval(test_frame, share, n=500, seed=42):
    """95-процентный интервал доли отказов в плане на тестовой части, бутстреп по станкам.
    Список на каждую дату тот же, что у планировщика, меняются только веса станков."""
    y = test_frame["failure_30d"].to_numpy(float)
    flags = ev.in_list(test_frame["вероятность"], test_frame["snapshot_date"], share)
    uniq, inv = np.unique(test_frame["machine_id"].to_numpy(), return_inverse=True)
    rng = np.random.default_rng(seed)
    caps = []
    for _ in range(n):
        w = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)))[inv].astype(float)
        caps.append(ev.list_metrics(y, flags, w)["capture"])
    return float(np.nanpercentile(caps, 2.5)), float(np.nanpercentile(caps, 97.5))


def wilson(found, total, z=1.96):
    """95-процентный интервал Уилсона для доли found из total."""
    if not total:
        return np.nan, np.nan
    p = found / total
    d = 1 + z * z / total
    mid = (p + z * z / (2 * total)) / d
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / d
    return float(mid - half), float(mid + half)


def effect_range(stats, cap_bounds, find_bounds, fleet, k, hour_value=0.0):
    """Итог в год при нижних и при верхних границах обоих интервалов. Итог растёт с долей отказов в плане
    и с долей находок осмотра, поэтому это оценка снизу и сверху, она шире совместного интервала."""
    lo = effect(stats, cap_bounds[0], fleet, k, find_bounds[0], hour_value)["итог, руб в год"]
    hi = effect(stats, cap_bounds[1], fleet, k, find_bounds[1], hour_value)["итог, руб в год"]
    return lo, hi


RULE_LABEL = {"Правило по сообщениям УЧПУ без наряда": "правило по сообщениям УЧПУ без наряда",
              "Правило по предупреждениям УЧПУ": "правило по предупреждениям УЧПУ",
              "Правило по вибрации": "правило по вибрации",
              "Правило по наработке после ТО": "правило по наработке после ТО"}


def rule_label(name):
    """Подпись лучшего правила без модели для графиков."""
    return RULE_LABEL.get(name, "правило без модели")


def capacity_table(stats, test_frame, find_rate, hour_value=0.0, shares=None, rule_name=None, fleet=None):
    """Годовой эффект при разной ёмкости плана на тестовом периоде: модель, правило без модели и случайный выбор.
    Доля пойманных отказов берётся из фактических исходов теста, а не из прогноза. Число станков в плане
    считается от fleet (допущенные станки на дату плана), как на странице плана."""
    shares = shares if shares is not None else np.round(np.arange(0.05, 0.41, 0.05), 2)
    if fleet is None:
        fleet = test_frame.groupby("snapshot_date").size().mean()
    y, dates = test_frame["failure_30d"], test_frame["snapshot_date"]
    methods = [("модель", test_frame["вероятность"])]
    if "правило" in test_frame.columns:
        methods.append((rule_label(rule_name), test_frame["правило"]))
    rows = []
    for sh in shares:
        k = max(1, int(np.ceil(sh * fleet - 1e-6)))
        for name, score in methods:
            cap = ev.list_metrics(y, ev.in_list(score, dates, sh))["capture"]
            r = {"способ": name, "доля парка": float(sh), "станков в плане": k, "доля отказов в плане": cap}
            r.update(effect(stats, cap, fleet, k, find_rate, hour_value))
            rows.append(r)
        r = {"способ": "случайный выбор", "доля парка": float(sh), "станков в плане": k, "доля отказов в плане": float(sh)}
        r.update(effect(stats, float(sh), fleet, k, find_rate, hour_value))
        rows.append(r)
    return pd.DataFrame(rows)
