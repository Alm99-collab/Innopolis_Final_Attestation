"""Веб-приложение «Прогноз отказов станков с ЧПУ». Запуск: python run.py (или streamlit run app.py)."""
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ui import common  # noqa: E402

st.set_page_config(page_title=common.APP_TITLE, page_icon=str(ROOT / "static" / "icon.png"), layout="wide",
                   initial_sidebar_state="collapsed")
common.style()
st.logo(str(ROOT / "static" / "logo.svg"), size="large")

pages = {
    "": [
        st.Page("ui/page_plan.py", title="План осмотров", default=True),
        st.Page("ui/page_machine.py", title="Карточка станка", url_path="machine"),
        st.Page("ui/page_requests.py", title="Заявки", url_path="requests"),
        st.Page("ui/page_effect.py", title="Эффект", url_path="effect"),
    ],
    "Сервис": [
        st.Page("ui/page_quality.py", title="Качество моделей", url_path="quality"),
        st.Page("ui/page_data.py", title="Данные", url_path="data"),
        st.Page("ui/page_models.py", title="Обучение", url_path="models"),
        st.Page("ui/page_settings.py", title="Настройки", url_path="settings"),
        st.Page("ui/page_help.py", title="Справка", url_path="help"),
    ],
}
try:
    st.navigation(pages, position="top").run()
except Exception as exc:      # st.stop, st.rerun и переход между страницами не перехватываются (BaseException)
    common.page_error(exc)
