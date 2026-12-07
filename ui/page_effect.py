"""Ожидаемый годовой эффект плана осмотров по журналу нарядов и качеству модели на тестовом периоде."""
import math

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from planner import evaluation as ev
from planner import planning
from ui import common as c

ds_id, family, ds, prep, bundle = c.current()
c.page_title("Эффект")
c.need_models(bundle)


@st.cache_data(show_spinner=False, max_entries=4)
def stats_for(fingerprint, _clean):
    return planning.order_statistics(_clean)


stats = stats_for(ds.fingerprint, prep.clean)
test = bundle.risk_test
s = c.settings()
fleet_now = len(c.snapshot_frame(ds.fingerprint, str(prep.plan_date.date()), prep))
fleet_test = float(test.groupby("snapshot_date").size().mean())
find_log = stats["осмотр находит неисправность"]
find_default = float(s["find_rate"]) if s.get("find_rate") else (float(find_log) if pd.notna(find_log) else 0.4)

col1, col2, col3 = st.columns(3)
with col1:
    k = int(st.number_input("Станков в плане", min_value=1, max_value=max(fleet_now, 1),
                            value=min(fleet_now, max(1, math.ceil(s["capacity_share"] * fleet_now - 1e-6))), step=1))
with col2:
    find = st.number_input("Доля отказов, предотвращённых осмотром", min_value=0.05, max_value=1.0,
                           value=round(find_default, 2), step=0.05, format="%.2f")
with col3:
    hour = st.number_input("Стоимость часа простоя, руб.", min_value=0, max_value=1_000_000,
                           value=int(s.get("hour_value") or 0), step=500)
if hour != int(s.get("hour_value") or 0):
    c.save_settings(hour_value=int(hour))

share = k / fleet_now


def capture(col):
    return ev.list_metrics(test["failure_30d"], ev.in_list(test[col], test["snapshot_date"], share))["capture"]


@st.cache_data(show_spinner=False, max_entries=16)
def capture_bounds(created, share_key, _test):
    return planning.capture_interval(_test, share_key)


cap_model = capture("вероятность")
res = planning.effect(stats, cap_model, fleet_now, k, find, hour)
cap_b = capture_bounds(bundle.created, round(share, 6), test)
journal = pd.notna(find_log) and abs(find - find_log) < 0.005
find_b = (planning.wilson(stats["осмотр, найдено"], stats["осмотр, найдено"] + stats["осмотр, пропущено"])
          if journal else (find, find))
low, high = planning.effect_range(stats, cap_b, find_b, fleet_now, k, hour)
rows = [("Аварийных ремонтов в год по журналу", c.fnum(stats["аварийных ремонтов в год"], 0)),
        ("Доля отказов, попадающих в план (тестовый период)", c.fpct(cap_model, 1)),
        ("Осмотров в год", c.fnum(res["осмотров в год"], 0)),
        ("Предотвращается отказов в год", c.fnum(res["предотвращено отказов в год"], 0)),
        ("Сокращение аварийного простоя в год", f"{c.fnum(res['меньше аварийного простоя, ч'], 0)} ч"),
        ("Экономия на ремонтах в год", c.frub(res["экономия на ремонтах, руб"])),
        ("Затраты на осмотры в год", c.frub(res["затраты на осмотры, руб"]))]
if hour:
    rows.append(("Стоимость сокращённого простоя за вычетом простоя на осмотрах",
                 c.frub(hour * (res["меньше аварийного простоя, ч"] - res["простой на осмотрах, ч"]))))
rows.append(("Итог в год", c.frub(res["итог, руб в год"])))
rows.append(("Возможный диапазон итога", f"от {c.frub(low)} до {c.frub(high)}"))

left, right = st.columns([1, 1.25])
with left:
    st.subheader("Расчёт для плана", anchor=False)
    c.kv(rows)
with right:
    st.subheader("Итог в год при разном числе станков в плане", anchor=False)
    shares = np.round(np.arange(0.05, 0.41, 0.025), 3)
    rule_name = bundle.risk_report.get("rule")
    tab = planning.capacity_table(stats, test, find, hour, shares=shares, rule_name=rule_name, fleet=fleet_now)
    tab["итог_млн"] = tab["итог, руб в год"] / 1e6
    tab["способ"] = tab["способ"].replace({"модель": "по модели"})
    order = ["по модели", planning.rule_label(rule_name), "случайный выбор"]
    line = alt.Chart(tab).mark_line(point=alt.OverlayMarkDef(size=18), strokeWidth=1.5).encode(
        x=alt.X("станков в плане:Q", title="Станков в плане"),
        y=alt.Y("итог_млн:Q", title="Итог, млн руб. в год"),
        color=alt.Color("способ:N", title=None, sort=order,
                        scale=alt.Scale(domain=order, range=[c.INK, c.GRAY, c.LIGHT])),
        strokeDash=alt.StrokeDash("способ:N", sort=order, title=None,
                                  scale=alt.Scale(domain=order, range=[[1, 0], [6, 3], [2, 2]])),
        tooltip=[alt.Tooltip("способ:N", title="Способ"), alt.Tooltip("станков в плане:Q", title="Станков"),
                 alt.Tooltip("доля отказов в плане:Q", title="Доля отказов в плане", format=".0%"),
                 alt.Tooltip("итог_млн:Q", title="Итог, млн руб.", format=".2f")])
    rule = alt.Chart(pd.DataFrame({"x": [k]})).mark_rule(color=c.ACCENT, strokeWidth=1).encode(x="x:Q")
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=c.LIGHT, strokeWidth=0.8).encode(y="y:Q")
    c.chart(alt.layer(zero, line, rule), height=300)

with st.expander("Исходные данные журнала нарядов"):
    c.kv([("Период журнала", f"{c.fnum(stats['лет в журнале'], 1)} года"),
          ("Средний простой при аварийном ремонте", f"{c.fnum(stats['аварийный ремонт, простой ч'], 1)} ч"),
          ("Средние затраты на аварийный ремонт", c.frub(stats["аварийный ремонт, затраты руб"])),
          ("Средний простой при осмотре", f"{c.fnum(stats['осмотр, простой ч'], 1)} ч"),
          ("Средние затраты на осмотр", c.frub(stats["осмотр, затраты руб"])),
          ("Простой при устранении найденной неисправности", f"{c.fnum(stats['плановое устранение, простой ч'], 1)} ч"),
          ("Затраты на устранение найденной неисправности", c.frub(stats["плановое устранение, затраты руб"])),
          ("Осмотров с найденной неисправностью", c.fnum(stats["осмотр, найдено"])),
          ("Осмотров без находки, после которых отказ случился в 30 дней", c.fnum(stats["осмотр, пропущено"])),
          ("Доля отказов, предотвращённых осмотром, по журналу", c.fnum(find_log, 2))])
    bc = stats["по узлам"].copy()
    bc["отказов в год"] = bc["отказов"] / stats["лет в журнале"]
    tv = pd.DataFrame({"Узел": bc["узел"], "Отказов в год": bc["отказов в год"], "Средний простой, ч": bc["простой_ч"],
                       "Средние затраты, руб.": bc["затраты_руб"]}).sort_values("Отказов в год", ascending=False)
    st.dataframe(c.ru_table(tv, {"Отказов в год": 1, "Средний простой, ч": 1, "Средние затраты, руб.": 0}),
                 hide_index=True, width="stretch")
