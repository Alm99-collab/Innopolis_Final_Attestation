"""Признаки станка на дату среза и целевая переменная.

Признаки на дату t считаются только по данным до t (окна [t - N дней, t)). Данные с t и позже
нужны только для целевой переменной: был ли открыт наряд «аварийный ремонт» в [t, t + 30 дней).
Расчёт идёт через суточные матрицы «станок x день» и накопленные суммы, поэтому любые даты среза
считаются за секунды.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

HORIZON = 30          # дней, на сколько вперёд оценивается риск
WORKING_HOURS = 2.0   # день считается рабочим для мониторинга, если станок работал не меньше 2 ч
FIRST_SNAPSHOT_LAG = 112  # первый срез не раньше чем через 16 недель после начала сводок
OPEN_REPAIR = 10 ** 9    # день окончания ремонта, который ещё не закрыт


@dataclass(frozen=True)
class Feature:
    name: str
    group: str
    title: str
    kind: str = "num"      # num, count, cat
    unit: str = ""


FEATURES = [
    Feature("type_name", "станок", "тип станка", "cat"),
    Feature("model_code", "станок", "модель", "cat"),
    Feature("cnc_origin", "станок", "система ЧПУ", "cat"),
    Feature("workshop_name", "станок", "цех", "cat"),
    Feature("climate_control", "станок", "климат-контроль в цехе", "cat"),
    Feature("criticality", "станок", "категория важности", "cat"),
    Feature("shifts_planned", "станок", "плановое число смен", "num"),
    Feature("machine_age_years", "станок", "возраст станка", "num", "лет"),
    Feature("days_in_service", "станок", "дней в эксплуатации", "num", "дн."),
    Feature("new_machine", "станок", "первый год в эксплуатации", "num"),
    Feature("run_hours_30d", "работа", "наработка за 30 дней", "num", "ч"),
    Feature("avg_load_30d", "работа", "средняя нагрузка шпинделя", "num", "%"),
    Feature("hard_material_share", "работа", "доля труднообрабатываемых материалов", "num"),
    Feature("scrap_rate_30d", "работа", "доля брака за 30 дней", "num"),
    Feature("novice_share_30d", "работа", "доля смен операторов со стажем до года", "num"),
    Feature("vib_median_30d", "мониторинг", "вибрация, медиана за 30 дней", "num", "мм/с"),
    Feature("vib_trend", "мониторинг", "рост вибрации к прошлому месяцу", "num", "раз"),
    Feature("vib_rise_7d", "мониторинг", "рост вибрации за неделю к фону", "num", "мм/с"),
    Feature("temp_rise_30d", "мониторинг", "нагрев шпинделя над воздухом", "num", "°C"),
    Feature("temp_rise_7d", "мониторинг", "рост нагрева шпинделя за неделю", "num", "°C"),
    Feature("ambient_mean_30d", "мониторинг", "температура воздуха у станка", "num", "°C"),
    Feature("no_sensor_data", "мониторинг", "нет данных мониторинга", "num"),
    Feature("alarms_30d", "сигналы", "сообщений УЧПУ за 30 дней", "count"),
    Feature("warning_alarms_30d", "сигналы", "предупреждений УЧПУ за 30 дней", "count"),
    Feature("critical_alarms_30d", "сигналы", "аварийных сообщений УЧПУ за 30 дней", "count"),
    Feature("warning_alarms_7d", "сигналы", "предупреждений УЧПУ за 7 дней", "count"),
    Feature("critical_alarms_7d", "сигналы", "аварийных сообщений УЧПУ за 7 дней", "count"),
    Feature("open_alarms_7d", "сигналы", "сообщений УЧПУ без наряда за 7 дней", "count"),
    Feature("requests_30d", "сигналы", "заявок оператора за 30 дней", "count"),
    Feature("urgent_requests_30d", "сигналы", "срочных заявок за 30 дней", "count"),
    Feature("days_since_pm", "обслуживание", "дней после планового ТО", "num", "дн."),
    Feature("run_hours_since_pm", "обслуживание", "наработка после планового ТО", "num", "ч"),
    Feature("failures_180d", "обслуживание", "аварийных ремонтов за 180 дней", "count"),
    Feature("days_since_failure", "обслуживание", "дней после последнего отказа", "num", "дн."),
]
FEATURE_BY_NAME = {f.name: f for f in FEATURES}


def component_alarm_features(component_ids, names):
    """Счётчики сообщений УЧПУ по узлам за 30 дней: по одному признаку на узел."""
    out = []
    for cid in component_ids:
        nm = names.get(cid, f"узел {cid}")
        out.append(Feature(f"alarms_c{cid}_30d", "сигналы", f"сообщения УЧПУ по узлу «{nm}» за 30 дней", "count"))
    return out


def snapshot_grid(start, end, freq="W-MON"):
    """Даты срезов: по понедельникам (W-MON) или первым числам месяцев (MS)."""
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    return list(pd.date_range(start, end, freq=freq))


class DailyPanel:
    """Суточные матрицы «станок x день» и события станков. Строится один раз на набор данных."""

    def __init__(self, c, horizon=HORIZON):
        self.c = c
        self.horizon = horizon
        m = c.machines.sort_values("machine_id").reset_index(drop=True)
        self.machines = m
        self.ids = m["machine_id"].astype(int).to_numpy()
        self.pos = {mid: i for i, mid in enumerate(self.ids)}
        starts = [c.orders["started_at"].min(), c.production["work_date"].min(), c.alarms["alarm_ts"].min(),
                  c.requests["created_at"].min()]
        self.day0 = min(s for s in starts if pd.notna(s)).normalize()
        self.data_end = c.data_end
        self.nd = int((self.data_end - self.day0).days) + 2 + horizon + 400
        self.prod_start = int((c.data_start - self.day0).days)
        self._build()

    def day(self, ts):
        return ((pd.to_datetime(ts).to_numpy().astype("datetime64[D]") -
                 np.datetime64(self.day0.date(), "D")).astype(np.int64))

    def _matrix(self, df, date_col, value=None, mask=None):
        out = np.zeros((len(self.ids), self.nd))
        if df is None or len(df) == 0:
            return out
        d = df if mask is None else df[mask]
        if len(d) == 0:
            return out
        rows = d["machine_id"].astype(int).map(self.pos)
        ok = rows.notna().to_numpy().copy()
        cols = self.day(d[date_col])
        ok &= (cols >= 0) & (cols < self.nd)
        if value is None:
            vals = np.ones(len(d))
        else:
            vals = np.asarray(value, float)
            if mask is not None:
                vals = vals[np.asarray(mask, bool)]
            vals = np.nan_to_num(vals)
        np.add.at(out, (rows.to_numpy()[ok].astype(int), cols[ok]), vals[ok])
        return out

    def _build(self):
        c = self.c
        p = c.production
        run = p["run_hours"].astype(float)
        self.run = self._matrix(p, "work_date", run.fillna(0.0))
        self.prod_days = self._matrix(p, "work_date")
        working = (run.fillna(0.0) > 0).to_numpy()
        self.work_days = self._matrix(p, "work_date", working.astype(float))
        self.load = self._matrix(p, "work_date", p["spindle_load_pct"].astype(float).fillna(0.0) * working)
        self.load_days = self._matrix(p, "work_date", (working & p["spindle_load_pct"].notna().to_numpy()).astype(float))
        hard = (p["machinability"].astype(float) < 0.6).to_numpy()
        self.hard_run = self._matrix(p, "work_date", run.fillna(0.0) * hard)
        self.parts = self._matrix(p, "work_date", p["parts_produced"].astype(float).fillna(0.0))
        self.rejects = self._matrix(p, "work_date", p["parts_rejected"].astype(float).fillna(0.0)
                                    * p["parts_produced"].notna())
        nov_known = (working & p["novice"].notna().to_numpy())
        self.novice = self._matrix(p, "work_date", p["novice"].fillna(0.0).to_numpy() * nov_known)
        self.novice_days = self._matrix(p, "work_date", nov_known.astype(float))

        # мониторинг только в дни, когда станок работал не меньше 2 ч: в простое датчик показывает фон
        self.vib = np.full((len(self.ids), self.nd), np.nan)
        self.trise = np.full((len(self.ids), self.nd), np.nan)
        self.amb = np.full((len(self.ids), self.nd), np.nan)
        s = c.sensor
        if len(s):
            day_run = p[["machine_id", "work_date", "run_hours"]].rename(columns={"work_date": "reading_date"})
            s = s.merge(day_run, on=["machine_id", "reading_date"], how="inner")
            s = s[s["run_hours"] >= WORKING_HOURS]
            rows = s["machine_id"].astype(int).map(self.pos).to_numpy()
            cols = self.day(s["reading_date"])
            ok = ~np.isnan(rows.astype(float)) & (cols >= 0) & (cols < self.nd)
            r_, c_ = rows[ok].astype(int), cols[ok]
            self.vib[r_, c_] = s["vib"].to_numpy(float)[ok]
            self.trise[r_, c_] = (s["temp"] - s["ambient"]).to_numpy(float)[ok]
            self.amb[r_, c_] = s["ambient"].to_numpy(float)[ok]

        a = c.alarms
        self.al_all = self._matrix(a, "alarm_ts", mask=a["sev"] != "operator")
        self.al_warn = self._matrix(a, "alarm_ts", mask=a["sev"] == "warning")
        self.al_crit = self._matrix(a, "alarm_ts", mask=a["sev"] == "critical")
        # предупреждение или авария по узлу, после которых по этому узлу ещё не открыт наряд: для каждого
        # сообщения ищется первый наряд того же станка по тому же узлу, начатый позже сообщения
        sig = a[a["sev"].isin(["warning", "critical"]) & a["component_id"].notna()][
            ["machine_id", "alarm_ts", "component_id"]].copy()
        oc = c.orders[c.orders["component_id"].notna()][["machine_id", "component_id", "started_at"]].copy()
        for df in (sig, oc):
            df["machine_id"] = df["machine_id"].astype("int64")
            df["component_id"] = df["component_id"].astype("int64")
        sig = sig.sort_values("alarm_ts")
        oc = oc.dropna(subset=["started_at"]).sort_values("started_at")
        if len(sig) and len(oc):
            sig = pd.merge_asof(sig, oc, left_on="alarm_ts", right_on="started_at", by=["machine_id", "component_id"],
                                direction="forward", allow_exact_matches=False)
        else:
            sig["started_at"] = pd.NaT
        rows = sig["machine_id"].map(self.pos).to_numpy(dtype=float)
        ok = ~np.isnan(rows)
        self.open_rows = rows[ok].astype(int)
        self.open_day = self.day(sig["alarm_ts"])[ok]
        cleared = self.day(sig["started_at"].fillna(pd.Timestamp("2200-01-01")))
        self.open_clear = np.asarray(cleared)[ok]
        self.component_ids = sorted(int(x) for x in c.components["component_id"].dropna().unique())
        self.al_comp = {}
        if "component_id" in a and a["component_id"].notna().any():
            for cid in self.component_ids:
                self.al_comp[cid] = self._matrix(a, "alarm_ts", mask=(a["component_id"] == cid).fillna(False))
        r = c.requests
        self.req = self._matrix(r, "created_at")
        urgent = r["urgency"].astype(object).map(lambda v: str(v).lower() in ("срочная", "авария", "срочно"))
        self.req_urgent = self._matrix(r, "created_at", mask=urgent.to_numpy())

        o = c.orders
        self.fail_starts = self._matrix(o, "started_at", mask=(o["kind"] == "emergency").to_numpy())
        # события по станкам: даты (в днях) плановых ТО и отказов, интервалы ремонтов
        self.pm_days, self.fail_days, self.fail_comp, self.fail_down, self.fail_cost = {}, {}, {}, {}, {}
        self.busy = {}
        for mid, g in o.groupby("machine_id"):
            mid = int(mid)
            pm = g[g["kind"].isin(["pm", "overhaul"])]
            self.pm_days[mid] = np.sort(self.day(pm["started_at"]))
            em = g[g["kind"] == "emergency"].sort_values("started_at")
            self.fail_days[mid] = self.day(em["started_at"])
            self.fail_comp[mid] = em["component_name"].astype(object).to_numpy()
            self.fail_down[mid] = em["downtime_hours"].astype(float).to_numpy()
            self.fail_cost[mid] = em["cost_rub"].astype(float).to_numpy()
            # ремонт без даты окончания ещё идёт: станок занят до конца данных и после него
            rep = g[g["kind"].isin(["emergency", "overhaul"])]
            open_ = rep["finished_at"].isna().to_numpy()
            fin = np.where(open_, OPEN_REPAIR, self.day(rep["finished_at"].fillna(rep["started_at"])))
            self.busy[mid] = (self.day(rep["started_at"]), fin)
        cum = lambda x: np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(x, axis=1)], axis=1)
        self.C = {k: cum(getattr(self, k)) for k in ["run", "prod_days", "work_days", "load", "load_days", "hard_run",
                                                      "parts", "rejects", "novice", "novice_days", "al_all", "al_warn",
                                                      "al_crit", "req", "req_urgent", "fail_starts"]}
        self.C_comp = {cid: cum(mat) for cid, mat in self.al_comp.items()}

    # ------------------------------------------------------------------------------------------
    def window(self, key, i, w, comp=None):
        C = self.C_comp[comp] if comp is not None else self.C[key]
        lo = max(i - w, 0)
        return C[:, i] - C[:, lo]

    def feature_names(self):
        names = [f.name for f in FEATURES]
        names += [f"alarms_c{cid}_30d" for cid in self.al_comp]
        return names

    def snapshot(self, t):
        """Признаки и цель для всех станков на дату t. Возвращает DataFrame без фильтра допуска."""
        t = pd.Timestamp(t).normalize()
        i = int((t - self.day0).days)
        m = self.machines
        f = pd.DataFrame({"machine_id": self.ids, "snapshot_date": t})
        for col in ["inventory_no", "type_name", "model_code", "cnc_origin", "workshop_name", "climate_control",
                    "criticality"]:
            f[col] = m[col].to_numpy()
        f["shifts_planned"] = m["shifts_planned"].astype(float).to_numpy()
        year = m["manufacture_year"].astype(float).to_numpy()
        f["machine_age_years"] = np.round((t.year + (t.day_of_year - 1) / 365.25) - year, 1)
        comm = m["commissioning_date"]
        f["days_in_service"] = (t - comm).dt.days.to_numpy().astype(float)
        f["new_machine"] = (f["days_in_service"] < 365).astype(float)

        run30 = self.window("run", i, 30)
        prod30 = self.window("prod_days", i, 30)
        f["run_hours_30d"] = np.where(prod30 > 0, run30, np.nan)
        ld = self.window("load_days", i, 30)
        f["avg_load_30d"] = np.where(ld > 0, self.window("load", i, 30) / np.maximum(ld, 1), np.nan)
        f["hard_material_share"] = np.where(run30 > 0, self.window("hard_run", i, 30) / np.maximum(run30, 1e-9), np.nan)
        parts = self.window("parts", i, 30)
        f["scrap_rate_30d"] = np.where(parts > 0, self.window("rejects", i, 30) / np.maximum(parts, 1), np.nan)
        nd = self.window("novice_days", i, 30)
        f["novice_share_30d"] = np.where(nd > 0, self.window("novice", i, 30) / np.maximum(nd, 1), np.nan)

        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                lo = max(i - 30, 0)
                v30 = np.nanmedian(self.vib[:, lo:i], axis=1) if i > 0 else np.full(len(self.ids), np.nan)
                vprev = np.nanmedian(self.vib[:, max(i - 60, 0):lo], axis=1) if lo > 0 else np.full(len(self.ids), np.nan)
                v7 = np.nanmedian(self.vib[:, max(i - 7, 0):i], axis=1)
                vbase = np.nanmedian(self.vib[:, max(i - 67, 0):max(i - 7, 0)], axis=1)
                t30 = np.nanmean(self.trise[:, lo:i], axis=1)
                t7 = np.nanmean(self.trise[:, max(i - 7, 0):i], axis=1)
                tbase = np.nanmean(self.trise[:, max(i - 67, 0):max(i - 7, 0)], axis=1)
                amb = np.nanmean(self.amb[:, lo:i], axis=1)
        f["vib_median_30d"] = np.round(v30, 3)
        f["vib_trend"] = np.round(v30 / np.where(vprev > 0, vprev, np.nan), 3)
        f["vib_rise_7d"] = np.round(v7 - vbase, 3)
        f["temp_rise_30d"] = np.round(t30, 2)
        f["temp_rise_7d"] = np.round(t7 - tbase, 2)
        f["ambient_mean_30d"] = np.round(amb, 2)
        f["no_sensor_data"] = np.isnan(v30).astype(float)

        f["alarms_30d"] = self.window("al_all", i, 30)
        f["warning_alarms_30d"] = self.window("al_warn", i, 30)
        f["critical_alarms_30d"] = self.window("al_crit", i, 30)
        f["warning_alarms_7d"] = self.window("al_warn", i, 7)
        f["critical_alarms_7d"] = self.window("al_crit", i, 7)
        sel = (self.open_day >= i - 7) & (self.open_day < i) & (self.open_clear >= i)
        f["open_alarms_7d"] = np.bincount(self.open_rows[sel], minlength=len(self.ids)).astype(float)
        f["requests_30d"] = self.window("req", i, 30)
        f["urgent_requests_30d"] = self.window("req_urgent", i, 30)
        for cid in self.al_comp:
            f[f"alarms_c{cid}_30d"] = self.window(None, i, 30, comp=cid)

        dsp, rhs, f180, dsf, busy, fail, fcomp, fdown, fcost, dtf = ([] for _ in range(10))
        C_run = self.C["run"]
        for k, mid in enumerate(self.ids):
            pm = self.pm_days.get(mid, np.array([], int))
            prev = pm[pm < i]
            if len(prev):
                last = int(prev[-1])
            else:
                # без ТО в данных отсчёт идёт от ввода в эксплуатацию, если он был в периоде данных до даты среза
                comm_day = int((comm.iloc[k] - self.day0).days) if pd.notna(comm.iloc[k]) else -10 ** 6
                last = comm_day if 0 <= comm_day <= i else None
            if last is None:
                dsp.append(np.nan)
                rhs.append(np.nan)
            else:
                dsp.append(float(i - last))
                rhs.append(float(C_run[k, i] - C_run[k, max(last, 0)]) if last >= self.prod_start else np.nan)
            fd = self.fail_days.get(mid, np.array([], int))
            past = fd[fd < i]
            f180.append(float(((past >= i - 180)).sum()))
            dsf.append(float(min(i - past[-1], 365)) if len(past) else 365.0)
            st, fin = self.busy.get(mid, (np.array([], int), np.array([], int)))
            busy.append(bool(((st < i) & (fin >= i)).any()))
            fut = np.where((fd >= i) & (fd < i + self.horizon))[0]
            fail.append(float(len(fut) > 0))
            fcomp.append(self.fail_comp[mid][fut[0]] if len(fut) else None)
            fdown.append(float(np.nansum(self.fail_down[mid][fut])) if len(fut) else 0.0)
            fcost.append(float(np.nansum(self.fail_cost[mid][fut])) if len(fut) else 0.0)
            dtf.append(float(fd[fut[0]] - i) if len(fut) else np.nan)
        f["days_since_pm"] = dsp
        f["run_hours_since_pm"] = rhs
        bad = f["run_hours_since_pm"] > 24 * f["days_since_pm"]
        f.loc[bad, "run_hours_since_pm"] = np.nan
        f["failures_180d"] = f180
        f["days_since_failure"] = dsf
        f["in_repair"] = busy
        f["failure_30d"] = fail
        f["failure_component"] = fcomp
        f["downtime_next_30d"] = fdown
        f["repair_cost_next_30d"] = fcost
        f["days_to_failure"] = dtf

        decomm = m["decommissioning_date"]
        f["commissioned_30d"] = (comm <= t - pd.Timedelta(days=30)).to_numpy()
        f["decommissioned"] = (decomm.notna() & (decomm <= t)).to_numpy()
        f["decommissioned_in_horizon"] = (decomm.notna() & (decomm > t)
                                          & (decomm <= t + pd.Timedelta(days=self.horizon))).to_numpy()
        f["target_known"] = t + pd.Timedelta(days=self.horizon) <= self.data_end + pd.Timedelta(days=1)
        return f

    def build(self, dates, training=True):
        """Строки допущенных станков на даты срезов. training=True оставляет только строки с известной целью."""
        frames = [self.snapshot(t) for t in dates]
        f = pd.concat(frames, ignore_index=True) if frames else self.snapshot(self.data_end)
        ok = f["commissioned_30d"] & ~f["decommissioned"] & ~f["in_repair"]
        if training:
            ok &= f["target_known"] & ~f["decommissioned_in_horizon"]
        out = f[ok].reset_index(drop=True)
        if not training:
            out.loc[~out["target_known"], ["failure_30d", "failure_component", "downtime_next_30d",
                                           "repair_cost_next_30d", "days_to_failure"]] = np.nan
        return out

    def training_dates(self, freq="W-MON"):
        first = self.c.data_start + pd.Timedelta(days=FIRST_SNAPSHOT_LAG)
        last = self.data_end + pd.Timedelta(days=1) - pd.Timedelta(days=self.horizon)
        return snapshot_grid(first, last, freq)

    def plan_date(self):
        """Дата плана по умолчанию: следующий день после последних данных."""
        return self.data_end + pd.Timedelta(days=1)
