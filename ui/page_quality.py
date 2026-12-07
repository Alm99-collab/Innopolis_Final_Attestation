"""Качество моделей на тестовом периоде: риск отказа, подсказка узла, нейронная сеть для заявок."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from planner import reports
from ui import common as c

ds_id, family, ds, prep, bundle = c.current()
c.page_title("Качество моделей")
c.need_models(bundle)
rep, tr = bundle.risk_report, bundle.text_report


@st.cache_data(show_spinner=False, max_entries=4)
def quality_pdf(created, folder, organization):
    return reports.quality_pdf(bundle, organization)


top_l, top_r = st.columns([3, 1])
with top_l:
    sp = rep["split"]
    c.figures([("Модель риска", rep["chosen"]), ("Тестовый период", f"{c.fdate(sp['тест'][0])} – {c.fdate(sp['тест'][1])}"),
               ("Строк", c.fnum(sp["тест"][2])), ("Отказов", c.fnum(sp["тест"][3]))])
with top_r:
    st.download_button("Отчёт в PDF", data=quality_pdf(bundle.created, str(bundle.folder), c.settings()["organization"]),
                       file_name="otchet_kachestvo_modeley.pdf", mime="application/pdf", icon=":material/download:",
                       width="stretch")

t1, t2, t3, t4 = st.tabs(["Риск отказа", "Узел для проверки", "Нейронная сеть для заявок", "Деление данных"])

with t1:
    test = rep["test"].copy()
    view = pd.DataFrame({
        "Способ": test["модель"] + np.where(test["итоговая"], " (итоговая)", ""),
        "Доля отказов в плане, %": (100 * test["доля отказов в списке"]).round(1),
        "Точность плана, %": (100 * test["точность списка"]).round(1),
        "Подъём к случайному выбору": test["подъём к случайному выбору"].round(2),
        "ROC-AUC": test["ROC-AUC"].round(3), "PR-AUC": test["PR-AUC"].round(3),
        "Оценка Брайера": test["Брайер"].round(3)})
    st.dataframe(c.ru_table(view, {"Доля отказов в плане, %": 1, "Точность плана, %": 1, "Подъём к случайному выбору": 2,
                                   "ROC-AUC": 3, "PR-AUC": 3, "Оценка Брайера": 3}), hide_index=True, width="stretch")

    a, b = st.columns(2)
    with a:
        st.subheader("Доля отказов, попавших в план", anchor=False)
        cur = rep["capture_curve"].copy()
        if "способ" not in cur.columns:
            cur["способ"] = "модель"
        cur["способ"] = cur["способ"].map(lambda v: "модель" if v.startswith("модель") else
                                          v[:1].lower() + v[1:])
        rnd = pd.DataFrame({"доля станков в списке": cur["доля станков в списке"].unique()})
        rnd["доля отказов в списке"] = rnd["доля станков в списке"]
        rnd["способ"] = "случайный выбор"
        cur = pd.concat([cur, rnd], ignore_index=True)
        names = list(cur["способ"].unique())
        ch = alt.Chart(cur).mark_line(point=alt.OverlayMarkDef(size=18), strokeWidth=1.5).encode(
            x=alt.X("доля станков в списке:Q", title="Доля парка в плане", axis=alt.Axis(format="%")),
            y=alt.Y("доля отказов в списке:Q", title="Доля отказов в плане", axis=alt.Axis(format="%"),
                    scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("способ:N", title=None, sort=names,
                            scale=alt.Scale(domain=names, range=[c.INK, c.GRAY, c.LIGHT])),
            strokeDash=alt.StrokeDash("способ:N", sort=names, title=None,
                                      scale=alt.Scale(domain=names, range=[[1, 0], [6, 3], [2, 2]])),
            tooltip=[alt.Tooltip("способ:N", title="Способ"),
                     alt.Tooltip("доля станков в списке:Q", title="Доля парка", format=".0%"),
                     alt.Tooltip("доля отказов в списке:Q", title="Доля отказов", format=".0%")])
        c.chart(ch, height=280)
    with b:
        st.subheader("Калибровка вероятностей", anchor=False)
        cal = rep["calibration"]
        hi = float(max(cal["прогноз"].max(), cal["факт"].max()) + 0.05)
        diag = pd.DataFrame({"прогноз": [0, hi], "факт": [0, hi]})
        ch = alt.layer(
            alt.Chart(diag).mark_line(color=c.LIGHT, strokeDash=[2, 2], clip=True).encode(
                x=alt.X("прогноз:Q", scale=alt.Scale(domain=[0, hi])), y=alt.Y("факт:Q", scale=alt.Scale(domain=[0, hi]))),
            alt.Chart(cal).mark_line(color=c.INK, point=alt.OverlayMarkDef(size=30)).encode(
                x=alt.X("прогноз:Q", title="Средняя вероятность в группе", scale=alt.Scale(domain=[0, hi])),
                y=alt.Y("факт:Q", title="Доля отказов в группе", scale=alt.Scale(domain=[0, hi])),
                tooltip=[alt.Tooltip("строк:Q", title="Строк"), alt.Tooltip("прогноз:Q", title="Прогноз", format=".3f"),
                         alt.Tooltip("факт:Q", title="Факт", format=".3f")]))
        c.chart(ch, height=280)

    a, b = st.columns(2)
    with a:
        st.subheader("Доля отказов в плане по датам", anchor=False)
        bd = rep["by_date"].copy()
        bd["дата плана"] = pd.to_datetime(bd["дата плана"])
        ch = alt.Chart(bd).mark_line(color=c.INK, point=alt.OverlayMarkDef(size=18)).encode(
            x=alt.X("дата плана:T", title=None, axis=alt.Axis(format="%d.%m")),
            y=alt.Y("доля отказов в списке:Q", title="Доля отказов в плане", axis=alt.Axis(format="%"),
                    scale=alt.Scale(domain=[0, 1])),
            tooltip=[alt.Tooltip("дата плана:T", title="Дата", format="%d.%m.%Y"),
                     alt.Tooltip("отказов:Q", title="Станков с отказом"),
                     alt.Tooltip("отказов в списке:Q", title="Из них в плане"),
                     alt.Tooltip("ожидалось отказов:Q", title="Ожидалось по прогнозу", format=".1f")])
        c.chart(ch, height=260)
    with b:
        st.subheader("Вклад групп признаков", anchor=False)
        imp = rep["importance"].head(10)
        ch = alt.Chart(imp).mark_bar(color=c.GRAY).encode(
            x=alt.X("падение ROC-AUC:Q", title="Снижение ROC-AUC при перемешивании"),
            y=alt.Y("признаки:N", title=None, sort="-x", axis=alt.Axis(labelLimit=260)),
            tooltip=[alt.Tooltip("признаки:N", title="Признаки"),
                     alt.Tooltip("падение ROC-AUC:Q", title="Снижение", format=".3f"),
                     alt.Tooltip("разброс:Q", title="Разброс", format=".3f")])
        c.chart(ch, height=260)

    with st.expander("Интервалы бутстрепа по станкам"):
        boot = pd.DataFrame([{"Способ": r["модель"],
                              "ROC-AUC, 95 % интервал": "{} – {}".format(*(c.fnum(v, 3) for v in r["ROC-AUC, 95% интервал"])),
                              "Доля отказов в плане, 95 % интервал": "{} – {}".format(
                                  *(c.fpct(v, 1) for v in r["доля отказов в списке, 95% интервал"]))}
                             for r in rep["bootstrap"]])
        st.dataframe(boot, hide_index=True, width="stretch")
    with st.expander("Сравнение на проверочной части (выбор модели)"):
        va = rep["validation"]
        vv = pd.DataFrame({"Способ": va["модель"], "Доля отказов в плане, %": 100 * va["доля отказов в списке"],
                           "ROC-AUC": va["ROC-AUC"], "PR-AUC": va["PR-AUC"]})
        st.dataframe(c.ru_table(vv, {"Доля отказов в плане, %": 1, "ROC-AUC": 3, "PR-AUC": 3}), hide_index=True,
                     width="stretch")
        for n in rep.get("notes") or []:
            st.write(n)

with t2:
    cr = rep.get("component_report") or {}
    if not cr:
        st.write("Нет отказов с указанным узлом в тестовом периоде.")
    else:
        cv = pd.DataFrame({
            "Способ": ["модель по сообщениям УЧПУ и мониторингу", "самый частый узел у типа станка"],
            "Верный узел первым, %": [100 * cr["модель, верный узел первым"], 100 * cr["по типу станка, первым"]],
            "Верный узел среди двух, %": [100 * cr["модель, верный узел среди двух"],
                                          100 * cr["по типу станка, среди двух"]]})
        st.dataframe(c.ru_table(cv, {"Верный узел первым, %": 1, "Верный узел среди двух, %": 1}), hide_index=True,
                     width="stretch")
        c.figures([("Отказов в тестовом периоде с указанным узлом", c.fnum(cr["отказов в тесте"]))])

with t3:
    if not tr:
        st.write("Нейронная сеть не обучена.")
    else:
        mt = tr["metrics"]
        nv = pd.DataFrame({"Модель": mt["модель"], "Точность по узлу, %": 100 * mt["точность (узел)"],
                           "macro-F1 по узлу": mt["macro-F1 (узел)"],
                           "Точность по исполнителю, %": 100 * mt["точность (специалист)"]})
        st.dataframe(c.ru_table(nv, {"Точность по узлу, %": 1, "macro-F1 по узлу": 3, "Точность по исполнителю, %": 1}),
                     hide_index=True, width="stretch")
        th = bundle.textnet.threshold
        cov = tr["coverage"]
        row = cov.iloc[(cov["порог уверенности"] - th).abs().argmin()]
        c.figures([("Порог уверенности", c.fnum(th, 2)),
                   ("Передаётся исполнителю", c.fpct(row["доля заявок автоматически"], 1)),
                   ("Точность передачи", c.fpct(row["точность автоматической передачи"], 1))])
        a, b = st.columns(2)
        with a:
            st.subheader("Порог уверенности", anchor=False)
            cv = cov.melt("порог уверенности", var_name="показатель", value_name="значение")
            names = ["доля заявок автоматически", "точность автоматической передачи"]
            ch = alt.Chart(cv).mark_line(point=alt.OverlayMarkDef(size=18), strokeWidth=1.5).encode(
                x=alt.X("порог уверенности:Q", title="Порог уверенности"),
                y=alt.Y("значение:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0.8, 1])),
                color=alt.Color("показатель:N", title=None, sort=names,
                                scale=alt.Scale(domain=names, range=[c.GRAY, c.INK])),
                strokeDash=alt.StrokeDash("показатель:N", sort=names, title=None,
                                          scale=alt.Scale(domain=names, range=[[6, 3], [1, 0]])),
                tooltip=[alt.Tooltip("порог уверенности:Q", title="Порог"), alt.Tooltip("показатель:N", title=" "),
                         alt.Tooltip("значение:Q", title="Значение", format=".1%")])
            rule = alt.Chart(pd.DataFrame({"x": [th]})).mark_rule(color=c.ACCENT, strokeWidth=1).encode(x="x:Q")
            c.chart(alt.layer(ch, rule), height=260)
        with b:
            st.subheader("Обучение по эпохам", anchor=False)
            hist = tr["history"]
            ch = alt.Chart(hist).mark_line(color=c.INK, point=alt.OverlayMarkDef(size=18)).encode(
                x=alt.X("эпоха:Q", title="Эпоха", axis=alt.Axis(tickMinStep=1)),
                y=alt.Y("macro-F1 на проверке:Q", title="macro-F1 на проверке", scale=alt.Scale(zero=False)))
            c.chart(ch, height=260)
        with st.expander("Матрица ошибок на тесте"):
            st.dataframe(tr["confusion"].rename(columns={"по наряду": "Узел по наряду \\ по сети"}), hide_index=True,
                         width="stretch")
        with st.expander("Примеры ошибок сети"):
            er = tr["errors"].head(40)
            st.dataframe(pd.DataFrame({"Текст заявки": er["text"], "Узел по наряду": er["component_name"],
                                       "Узел по сети": er["сеть"], "Уверенность": er["уверенность"]}),
                         hide_index=True, width="stretch")

with t4:
    sp = rep["split"]
    sv = pd.DataFrame([{"Часть": k, "С": c.fdate(v[0]), "По": c.fdate(v[1]), "Строк": v[2], "Отказов": v[3],
                        "Доля отказов, %": 100 * v[3] / v[2]} for k, v in sp.items()])
    st.dataframe(c.ru_table(sv, {"Строк": 0, "Отказов": 0, "Доля отказов, %": 1}), hide_index=True, width="stretch")
    if tr:
        s2 = tr["split"]
        st.subheader("Заявки для нейронной сети", anchor=False)
        st.dataframe(pd.DataFrame({"Часть": ["обучение", "проверка", "тест"],
                                   "Заявок": [s2["обучение"], s2["проверка"], s2["тест"]]}),
                     hide_index=True, width=360)
