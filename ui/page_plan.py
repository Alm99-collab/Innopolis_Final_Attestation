"""План внеочередных осмотров на 30 дней."""
import math

import numpy as np
import pandas as pd
import streamlit as st

from planner import cleaning, features, planning, reports
from ui import common as c

ds_id, family, ds, prep, bundle = c.current()
c.page_title("План осмотров", c.status_line(ds, prep, bundle))
c.need_models(bundle)
if bundle.problem:
    c.note(bundle.problem, warn=True)

s = c.settings()
plan_default = prep.plan_date.date()
first = (prep.clean.data_start + pd.Timedelta(days=features.FIRST_SNAPSHOT_LAG)).date()
ORDERS = {"по вероятности отказа": "risk", "с учётом категории станка": "loss"}

col1, col2, col3, col4 = st.columns([1, 1, 1.4, 1.5])
with col1:
    date = st.date_input("Дата плана", value=plan_default, min_value=first, max_value=plan_default,
                         format="DD.MM.YYYY")
snap_all = c.snapshot_frame(ds.fingerprint, str(date), prep)
stale = cleaning.stale_text(cleaning.stale_sources(prep.clean, date))
train_end = pd.Timestamp(bundle.risk_report["split"]["тест"][1])
in_training = pd.Timestamp(date) <= train_end + pd.Timedelta(days=7)
with col3:
    ws = st.selectbox("Цех", ["все цеха"] + sorted(snap_all["workshop_name"].dropna().unique().tolist()))
snap = snap_all if ws == "все цеха" else snap_all[snap_all["workshop_name"] == ws]
fleet = len(snap)
if fleet == 0:
    c.note("На эту дату нет станков, допущенных к расчёту.", warn=True)
    st.stop()
with col2:
    default_k = min(fleet, max(1, math.ceil(s["capacity_share"] * fleet - 1e-6)))
    k = int(st.number_input("Станков в плане", min_value=1, max_value=fleet, value=default_k, step=1))
with col4:
    order = st.selectbox("Порядок", list(ORDERS))
if ws == "все цеха" and k != default_k:
    c.save_settings(capacity_share=k / fleet)

typical = planning.typical_values(snap, bundle.risk_model.columns)
plan, _ = planning.make_plan(snap, bundle.risk_model, bundle.component_model,
                             bundle.textnet.specialist if bundle.textnet else {}, k, typical, order=ORDERS[order],
                             cost_by_criticality={"A": 2.0, "B": 1.0, "C": 0.5})
listed = plan[plan["в плане"]].reset_index(drop=True)
known = bool(snap["target_known"].all())
status = c.fleet_status(ds.fingerprint, str(date), prep)
exp_all, exp_list = float(plan["вероятность"].sum()), float(listed["вероятность"].sum())

items = [("В плане", f"{k} из {fleet}"),
         ("Ожидается станков с аварийным ремонтом за 30 дней", c.fnum(exp_all, 1),
          f"из них в плане {c.fnum(exp_list, 1)}")]
if known:
    fact = plan["failure_30d"].fillna(0).to_numpy()
    items.append(("Фактически", c.fnum(fact.sum()), f"из них в плане {int((fact * plan['в плане']).sum())}"))
if status["в ремонте"]:
    items.append(("В ремонте", c.fnum(status["в ремонте"])))
c.figures(items)
if stale:
    c.note(stale, warn=True)
if in_training:
    c.note(f"Модель обучалась на данных по {c.fdate(train_end)}, поэтому на этой дате прогноз и факт совпадают "
           "лучше, чем будут совпадать на новых данных.")

view = pd.DataFrame({
    "№": listed["ранг"],
    "Инв. номер": listed["inventory_no"],
    "Модель": listed["model_code"],
    "Цех": listed["workshop_name"],
    "Кат.": listed["criticality"],
    "Вероятность, %": (100 * listed["вероятность"]).round().astype(int),
    "Главные сигналы": listed["сигналы"],
    "Узел для проверки": listed["узел"],
    "Исполнитель": listed["исполнитель"],
})
if known:
    view["Факт за 30 дней"] = np.where(listed["failure_30d"] == 1,
                                       "отказ (" + listed["failure_component"].fillna("узел не указан").astype(str) + ")",
                                       "без отказа")
cfg = {"№": st.column_config.NumberColumn(width=38), "Инв. номер": st.column_config.TextColumn(width=82),
       "Модель": st.column_config.TextColumn(width=78), "Цех": st.column_config.TextColumn(width=150),
       "Кат.": st.column_config.TextColumn(width=40), "Вероятность, %": st.column_config.NumberColumn(width=92),
       "Главные сигналы": st.column_config.TextColumn(width=330),
       "Узел для проверки": st.column_config.TextColumn(width=210),
       "Исполнитель": st.column_config.TextColumn(width=90)}
event = st.dataframe(c.risk_style(view, "Вероятность, %"), hide_index=True, width="stretch", column_config=cfg,
                     on_select="rerun", selection_mode="single-row", height=min(38 + 35 * len(view), 560),
                     key="plan_table")

meta = {"organization": s["organization"], "approver_title": s["approver_title"], "approver_name": s["approver_name"],
        "date": pd.Timestamp(date), "workshop": ws, "data_end": prep.clean.data_end, "model_created": bundle.created,
        "fleet": fleet, "expected_all": exp_all, "expected_list": exp_list, "stale": stale}


@st.cache_data(show_spinner=False, max_entries=6)
def exports(key, _listed, _meta):
    return reports.plan_xlsx(_listed, _meta), reports.plan_pdf(_listed, _meta)


key = (ds.fingerprint, str(date), ws, k, order, bundle.created, s["organization"], s["approver_title"],
       s["approver_name"])
xlsx, pdf = exports(key, listed, meta)
rows = event.selection.rows if event and event.selection else []
b1, b2, b3, _ = st.columns([1, 1, 1, 1.6])
with b1:
    st.download_button("План в Excel", data=xlsx, file_name=f"plan_osmotrov_{pd.Timestamp(date):%Y_%m_%d}.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       icon=":material/download:", width="stretch")
with b2:
    st.download_button("План в PDF", data=pdf, file_name=f"plan_osmotrov_{pd.Timestamp(date):%Y_%m_%d}.pdf",
                       mime="application/pdf", icon=":material/download:", width="stretch")
with b3:
    if st.button("Карточка станка", icon=":material/arrow_forward:", disabled=not rows, width="stretch"):
        st.session_state["machine_id"] = int(listed.loc[rows[0], "machine_id"])
        st.switch_page("ui/page_machine.py")

with st.expander("Все станки на дату плана"):
    rest = pd.DataFrame({"Место": plan["ранг"], "Инв. номер": plan["inventory_no"], "Модель": plan["model_code"],
                         "Цех": plan["workshop_name"], "Кат.": plan["criticality"],
                         "Вероятность, %": (100 * plan["вероятность"]).round().astype(int),
                         "В плане": np.where(plan["в плане"], "да", ""), "Главные сигналы": plan["сигналы"]})
    st.dataframe(c.risk_style(rest, "Вероятность, %"), hide_index=True, width="stretch", height=420)
