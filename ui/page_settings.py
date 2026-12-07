"""Настройки: реквизиты для плана, ёмкость плана, порог уверенности сети, рабочая папка."""
import streamlit as st

from ui import common as c

ds_id, family, ds, prep, bundle = c.current()
c.page_title("Настройки")

flash = st.session_state.pop("settings_flash", None)
if flash:
    c.note(flash)

s = c.settings()
net_th = float(bundle.textnet.threshold) if bundle is not None and bundle.textnet is not None else 0.55
with st.form("settings"):
    a, b = st.columns(2)
    with a:
        org = st.text_input("Организация", value=s["organization"], max_chars=120)
        title = st.text_input("Должность утверждающего план", value=s["approver_title"], max_chars=80)
        name = st.text_input("Фамилия и инициалы утверждающего", value=s["approver_name"], max_chars=80)
    with b:
        share = st.number_input("Доля парка в плане по умолчанию, %", min_value=1, max_value=50,
                                value=int(round(100 * float(s["capacity_share"]))), step=1)
        own = st.checkbox(f"Свой порог уверенности нейронной сети (из обучения {c.fnum(net_th, 2)})",
                          value=s.get("threshold") is not None)
        th = st.slider("Порог уверенности", min_value=0.30, max_value=0.95, step=0.05,
                       value=float(s["threshold"]) if s.get("threshold") else net_th)
    saved = st.form_submit_button("Сохранить", type="primary")
if saved:
    c.save_settings(organization=org.strip(), approver_title=title.strip(), approver_name=name.strip(),
                    capacity_share=share / 100, threshold=float(th) if own else None)
    st.session_state["settings_flash"] = "Настройки сохранены."
    st.rerun()

c.kv([("Рабочая папка", str(c.workspace()))])
