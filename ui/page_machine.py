"""Карточка станка: паспорт, риск на дату плана, история риска, сигналы, наряды, заявки, расчёт по своим значениям."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from planner import features, planning
from ui import common as c

ds_id, family, ds, prep, bundle = c.current()
c.page_title("Карточка станка", c.status_line(ds, prep, bundle))
c.need_models(bundle)

date = prep.plan_date
cl = prep.clean
snap = c.snapshot_frame(ds.fingerprint, str(date.date()), prep).copy()
snap["вероятность"] = bundle.risk_model.predict_proba(snap)[:, 1]
snap = snap.sort_values("вероятность", ascending=False).reset_index(drop=True)
snap["место"] = np.arange(1, len(snap) + 1)

machines = cl.machines.copy()
order = list(snap["machine_id"]) + [m for m in machines["machine_id"] if m not in set(snap["machine_id"])]
machines = machines.set_index("machine_id").loc[order].reset_index()
labels = {int(r["machine_id"]): c.machine_label(r) for _, r in machines.iterrows()}
ids = list(labels)
chosen = st.session_state.get("machine_id", ids[0])
mid = st.selectbox("Станок", ids, index=ids.index(chosen) if chosen in ids else 0, format_func=lambda i: labels[i])
st.session_state["machine_id"] = mid
m = machines[machines["machine_id"] == mid].iloc[0]
row = snap[snap["machine_id"] == mid]

left, right = st.columns(2)
with left:
    st.subheader("Паспорт", anchor=False)
    state = "в эксплуатации"
    if pd.notna(m["decommissioning_date"]) and m["decommissioning_date"] <= date:
        state = f"списан {c.fdate(m['decommissioning_date'])}"
    elif row.empty:
        state = "в ремонте или введён недавно, в расчёт на дату плана не входит"
    c.kv([("Модель", m["model_code"]), ("Тип", m["type_name"]), ("Система ЧПУ", m["cnc_origin"]),
          ("Цех", m["workshop_name"]), ("Категория важности", m["criticality"]),
          ("Год выпуска", "" if pd.isna(m["manufacture_year"]) else int(m["manufacture_year"])),
          ("Ввод в эксплуатацию", c.fdate(m["commissioning_date"])), ("Состояние", state)])
with right:
    st.subheader(f"Прогноз на 30 дней с {c.fdate(date)}", anchor=False)
    if row.empty:
        c.note("Станок не допущен к расчёту на дату плана, прогноз для него не рассчитывается.")
    else:
        typical = planning.typical_values(snap, bundle.risk_model.columns)
        plan, _ = planning.make_plan(row, bundle.risk_model, bundle.component_model,
                                     bundle.textnet.specialist if bundle.textnet else {}, 1, typical)
        p = plan.iloc[0]
        r0 = row.iloc[0]
        details = [f"{planning.SIGNAL_TITLE[k]} {fmt(r0)}" for k, _, _, fmt in planning.SIGNALS if k in p["сигналы_ключи"]]
        c.kv([("Вероятность аварийного ремонта", c.fpct(p["вероятность"], 0)),
              ("Место в парке", f"{int(r0['место'])} из {len(snap)}"),
              ("Главные сигналы", "; ".join(details) if details else "явного сигнала нет"),
              ("Узел для проверки", f"{p['узел']} ({c.fpct(p['узел, вероятность'], 0)})" if p["узел"] else "—"),
              ("Что проверить", p["что проверить"]), ("Исполнитель", p["исполнитель"] or "—")])

tabs = st.tabs(["История риска", "Мониторинг", "Сообщения УЧПУ", "Наряды", "Заявки", "Расчёт по своим значениям"])
em = cl.orders[(cl.orders["machine_id"] == mid) & (cl.orders["kind"] == "emergency")]

with tabs[0]:
    hist = c.history_scores(ds.fingerprint, bundle.created, prep, bundle.risk_model)
    h = hist[hist["machine_id"] == mid]
    if h.empty:
        st.write("Нет срезов для этого станка.")
    else:
        names = ["вероятность отказа за 30 дней", "аварийный ремонт", "последний срез обучения"]
        colors = alt.Scale(domain=names, range=[c.INK, c.ACCENT, c.GRAY])
        base = alt.Chart(h.assign(ряд=names[0])).mark_line(strokeWidth=1.5, point=alt.OverlayMarkDef(size=12)).encode(
            x=alt.X("snapshot_date:T", title=None,
                    axis=alt.Axis(format="%m.%Y", tickCount={"interval": "month", "step": 1}, labelOverlap=True)),
            y=alt.Y("вероятность:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("ряд:N", title=None, scale=colors),
            tooltip=[alt.Tooltip("snapshot_date:T", title="Дата", format="%d.%m.%Y"),
                     alt.Tooltip("вероятность:Q", title="Вероятность", format=".0%")])
        layers = [base]
        if len(em):
            ev = pd.DataFrame({"дата": em["started_at"], "узел": em["component_name"].fillna("не указан"),
                               "ряд": names[1]})
            ev = ev[ev["дата"] >= h["snapshot_date"].min()]
            layers.append(alt.Chart(ev).mark_rule(strokeDash=[4, 3], strokeWidth=1.2).encode(
                x="дата:T", color=alt.Color("ряд:N", title=None, scale=colors),
                tooltip=[alt.Tooltip("дата:T", title="Аварийный ремонт", format="%d.%m.%Y"),
                         alt.Tooltip("узел:N", title="Узел")]))
        train_end = pd.Timestamp(bundle.risk_report["split"]["тест"][1])
        if train_end >= h["snapshot_date"].min():
            layers.append(alt.Chart(pd.DataFrame({"дата": [train_end], "ряд": [names[2]]})).mark_rule(
                strokeWidth=1).encode(x="дата:T", color=alt.Color("ряд:N", title=None, scale=colors),
                                      tooltip=[alt.Tooltip("дата:T", title="Последний срез обучения",
                                                           format="%d.%m.%Y")]))
        c.chart(alt.layer(*layers), height=300)

with tabs[1]:
    sd = cl.sensor[cl.sensor["machine_id"] == mid].copy()
    sd = sd[sd["reading_date"] >= date - pd.Timedelta(days=180)]
    work = cl.production.loc[cl.production["machine_id"] == mid, ["work_date", "run_hours"]]
    sd = sd.merge(work, left_on="reading_date", right_on="work_date", how="left")
    sd = sd[sd["run_hours"].fillna(0) >= features.WORKING_HOURS]
    if sd.empty:
        st.write("Нет данных мониторинга за последние 180 дней.")
    else:
        sd["нагрев"] = sd["temp"] - sd["ambient"]
        x = alt.X("reading_date:T", title=None, axis=alt.Axis(format="%d.%m"))
        v = alt.Chart(sd).mark_line(color=c.INK, strokeWidth=1.2).encode(
            x=x, y=alt.Y("vib:Q", title="Вибрация, мм/с"),
            tooltip=[alt.Tooltip("reading_date:T", title="Дата", format="%d.%m.%Y"),
                     alt.Tooltip("vib:Q", title="Вибрация, мм/с", format=".2f")])
        t = alt.Chart(sd).mark_line(color=c.GRAY, strokeWidth=1.2).encode(
            x=x, y=alt.Y("нагрев:Q", title="Нагрев над воздухом, °C"),
            tooltip=[alt.Tooltip("reading_date:T", title="Дата", format="%d.%m.%Y"),
                     alt.Tooltip("нагрев:Q", title="Нагрев, °C", format=".1f")])
        c.chart(alt.vconcat(v.properties(height=170), t.properties(height=170)), height=None)

with tabs[2]:
    al = cl.alarms[(cl.alarms["machine_id"] == mid) & (cl.alarms["alarm_ts"] >= date - pd.Timedelta(days=180))].copy()
    if al.empty:
        st.write("Сообщений УЧПУ за последние 180 дней нет.")
    else:
        codes = ds.tables["alarm_codes"].set_index("alarm_code")["alarm_text"].to_dict()
        comp = cl.components.set_index("component_id")["component_name"].to_dict()
        sev = {"info": "информация", "warning": "предупреждение", "critical": "авария", "operator": "вызов оператора"}
        al["неделя"] = al["alarm_ts"].dt.to_period("W-SUN").dt.start_time
        al["важность"] = al["sev"].map(sev).fillna("информация")
        weekly = al.groupby(["неделя", "важность"]).size().rename("сообщений").reset_index()
        chart = alt.Chart(weekly).mark_bar(width=6).encode(
            x=alt.X("неделя:T", title=None, axis=alt.Axis(format="%d.%m")),
            y=alt.Y("сообщений:Q", title="Сообщений за неделю"),
            color=alt.Color("важность:N", title=None, scale=alt.Scale(
                domain=["авария", "предупреждение", "информация", "вызов оператора"],
                range=[c.ACCENT, "#D9A54A", c.LIGHT, "#E6E6E1"])),
            tooltip=[alt.Tooltip("неделя:T", title="Неделя с", format="%d.%m.%Y"), "важность:N", "сообщений:Q"])
        c.chart(chart, height=220)
        last = al.sort_values("alarm_ts", ascending=False).head(50)
        st.dataframe(pd.DataFrame({"Время": last["alarm_ts"].dt.strftime("%d.%m.%Y %H:%M"), "Код": last["alarm_code"],
                                   "Сообщение": last["alarm_code"].map(codes), "Важность": last["важность"],
                                   "Узел": last["component_id"].map(comp).fillna("")}),
                     hide_index=True, width="stretch", height=300)

with tabs[3]:
    o = cl.orders[cl.orders["machine_id"] == mid].sort_values("started_at", ascending=False)
    kinds = {"emergency": "аварийный ремонт", "pm": "плановое ТО", "inspection": "осмотр", "current": "текущий ремонт",
             "overhaul": "капитальный ремонт"}
    if o.empty:
        st.write("Нарядов нет.")
    else:
        c.figures([("Аварийных ремонтов", c.fnum(len(em))), ("Простой по ним", f"{c.fnum(em['downtime_hours'].sum())} ч"),
                   ("Затраты", c.frub(em["cost_rub"].sum()))])
        ov = pd.DataFrame({"Начало": o["started_at"].dt.strftime("%d.%m.%Y"), "Вид": o["kind"].map(kinds),
                           "Узел": o["component_name"].fillna(""), "Простой, ч": o["downtime_hours"],
                           "Затраты, руб.": o["cost_rub"], "Работы": o["work_text"].fillna("")})
        st.dataframe(c.ru_table(ov, {"Простой, ч": 1, "Затраты, руб.": 0}), hide_index=True, width="stretch",
                     height=360)

with tabs[4]:
    rq = cl.requests[cl.requests["machine_id"] == mid].sort_values("created_at", ascending=False).head(100)
    if rq.empty:
        st.write("Заявок нет.")
    else:
        texts = rq["request_text"].fillna("").astype(str).tolist()
        routed = bundle.textnet.route(texts) if bundle.textnet else pd.DataFrame({"узел": [""] * len(texts)})
        st.dataframe(pd.DataFrame({"Время": rq["created_at"].dt.strftime("%d.%m.%Y %H:%M"),
                                   "Срочность": rq["urgency"].fillna(""), "Текст заявки": texts,
                                   "Узел по тексту": routed["узел"].to_numpy()}),
                     hide_index=True, width="stretch", height=360)

with tabs[5]:
    if row.empty:
        st.write("Расчёт доступен для станков, допущенных к расчёту на дату плана.")
    else:
        r0 = row.iloc[0]
        fields = [("warning_alarms_7d", "Предупреждений УЧПУ за 7 дней", 1.0, 0),
                  ("warning_alarms_30d", "Предупреждений УЧПУ за 30 дней", 1.0, 0),
                  ("critical_alarms_7d", "Аварийных сообщений УЧПУ за 7 дней", 1.0, 0),
                  ("vib_median_30d", "Вибрация, медиана за 30 дней, мм/с", 0.1, 2),
                  ("vib_rise_7d", "Рост вибрации за неделю, мм/с", 0.1, 2),
                  ("temp_rise_30d", "Нагрев шпинделя над воздухом, °C", 0.5, 1),
                  ("requests_30d", "Заявок оператора за 30 дней", 1.0, 0),
                  ("run_hours_since_pm", "Наработка после ТО, ч", 10.0, 0),
                  ("failures_180d", "Аварийных ремонтов за 180 дней", 1.0, 0)]
        with st.form("whatif"):
            cols = st.columns(3)
            values = {}
            for i, (name, title, step, digits) in enumerate(fields):
                cur = r0[name]
                cur = 0.0 if pd.isna(cur) else float(cur)
                with cols[i % 3]:
                    values[name] = st.number_input(title, value=round(cur, digits), step=step,
                                                   format=f"%.{digits}f", min_value=None if name == "vib_rise_7d" else 0.0)
            done = st.form_submit_button("Рассчитать", type="primary")
        x = row.copy()
        for name, v in values.items():
            x[name] = v
        p_new = float(bundle.risk_model.predict_proba(x)[:, 1][0])
        p_cur = float(bundle.risk_model.predict_proba(row)[:, 1][0])
        rank_new = int((snap["вероятность"] > p_new).sum()) + 1
        c.kv([("Вероятность по данным", c.fpct(p_cur, 0)), ("Вероятность по введённым значениям", c.fpct(p_new, 0)),
              ("Место в парке по введённым значениям", f"{rank_new} из {len(snap)}")])
