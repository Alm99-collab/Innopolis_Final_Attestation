"""Заявки операторов: узел и исполнитель по тексту заявки (нейронная сеть)."""
import pandas as pd
import streamlit as st

from planner import loading, reports
from ui import common as c

ds_id, family, ds, prep, bundle = c.current()
c.page_title("Заявки")
c.need_models(bundle)
net = bundle.textnet
if net is None:
    c.note("Нейронная сеть для заявок не обучена. Обучение выполняется в разделе «Обучение».", warn=True)
    st.stop()
s = c.settings()
th = float(s["threshold"]) if s.get("threshold") else float(net.threshold)

tab1, tab2, tab3 = st.tabs(["Заявка", "Файл заявок", "Заявки за 30 дней"])

with tab1:
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        with st.form("one"):
            text = st.text_area("Текст заявки", height=110, max_chars=500,
                                placeholder="Например, стук в шпинделе на высоких оборотах")
            sent = st.form_submit_button("Определить узел", type="primary")
    with right:
        if sent and text.strip():
            r = net.route([text], th).iloc[0]
            c.kv([("Узел", r["узел"]), ("Исполнитель", r["специалист"]),
                  ("Уверенность сети", c.fpct(float(r["уверенность"]), 0)), ("Второй вариант", r["второй вариант"]),
                  ("Решение", r["решение"])])
        elif sent:
            c.note("Введите текст заявки.", warn=True)

with tab2:
    up = st.file_uploader("Файл CSV или XLSX со столбцом текста заявок", type=["csv", "xlsx"], key="req_file")
    if up is not None:
        try:
            data = up.getvalue()
            df = loading.read_csv_bytes(data) if up.name.lower().endswith(".csv") else pd.read_excel(up, dtype=str)
        except Exception as exc:  # файл пользователя может быть любым
            c.note(f"Файл не прочитан ({type(exc).__name__}). Нужен CSV (UTF-8 или Windows-1251) или XLSX.", warn=True)
            df = None
        if df is not None and len(df):
            text_cols = [col for col in df.columns if df[col].astype(str).str.len().mean() > 8] or list(df.columns)
            pref = [col for col in text_cols if str(col).lower() in ("request_text", "text", "текст", "текст заявки")]
            col = st.selectbox("Столбец с текстом", text_cols, index=text_cols.index(pref[0]) if pref else 0)
            if st.button("Распределить заявки", type="primary"):
                res = net.route(df[col].fillna("").astype(str).tolist(), th)
                st.session_state["routed"] = (up.name, pd.concat([df.reset_index(drop=True), res], axis=1))
        elif df is not None:
            c.note("В файле нет строк.", warn=True)
    if "routed" in st.session_state:
        name, out = st.session_state["routed"]
        auto = int((out["решение"] == "передать исполнителю").sum())
        c.figures([("Заявок", c.fnum(len(out))), ("Передаются исполнителю", c.fnum(auto)),
                   ("Передаются диспетчеру", c.fnum(len(out) - auto))])
        st.dataframe(c.ru_table(out, {"уверенность": 2}), hide_index=True, width="stretch", height=360)
        st.download_button("Результат в Excel", data=reports.table_xlsx({"Заявки": out}),
                           file_name="zayavki_raspredelenie.xlsx", icon=":material/download:",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

with tab3:
    end = prep.clean.data_end + pd.Timedelta(days=1)
    rq = prep.clean.requests[prep.clean.requests["created_at"] >= end - pd.Timedelta(days=30)]
    rq = rq.sort_values("created_at", ascending=False)
    if rq.empty:
        st.write("За последние 30 дней заявок нет.")
    else:
        res = net.route(rq["request_text"].fillna("").astype(str).tolist(), th)
        inv = prep.clean.machines.set_index("machine_id")["inventory_no"]
        table = pd.DataFrame({"Время": rq["created_at"].dt.strftime("%d.%m.%Y %H:%M").to_numpy(),
                              "Станок": rq["machine_id"].map(inv).to_numpy(),
                              "Срочность": rq["urgency"].fillna("").to_numpy(),
                              "Текст заявки": rq["request_text"].fillna("").to_numpy(),
                              "Узел": res["узел"].to_numpy(), "Исполнитель": res["специалист"].to_numpy(),
                              "Уверенность": res["уверенность"].to_numpy(),
                              "Передать": res["решение"].str.replace("передать ", "", regex=False).to_numpy()})
        auto = int((res["решение"] == "передать исполнителю").sum())
        c.figures([("Заявок", c.fnum(len(table))), ("Передаются исполнителю", c.fnum(auto)),
                   ("Передаются диспетчеру", c.fnum(len(table) - auto)), ("Порог уверенности", c.fnum(th, 2))])
        widths = {"Время": 122, "Станок": 70, "Срочность": 82, "Текст заявки": 360, "Узел": 222, "Исполнитель": 96,
                  "Уверенность": 92, "Передать": 100}
        st.dataframe(c.ru_table(table, {"Уверенность": 2}), hide_index=True, width="stretch", height=420,
                     column_config={k: st.column_config.Column(width=w) for k, w in widths.items()})
