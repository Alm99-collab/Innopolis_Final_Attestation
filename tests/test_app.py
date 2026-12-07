"""Все разделы приложения открываются без ошибок, основные действия пользователя работают."""
import datetime as dt

import pytest
from streamlit.testing.v1 import AppTest

from conftest import ROOT

PAGES = ["ui/page_plan.py", "ui/page_machine.py", "ui/page_requests.py", "ui/page_effect.py", "ui/page_quality.py",
         "ui/page_data.py", "ui/page_models.py", "ui/page_settings.py", "ui/page_help.py"]


@pytest.fixture(scope="module")
def app():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at.run()
    assert not at.exception
    return at


def page(at, path):
    at.switch_page(path)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert "Страница не открылась" not in text(at)
    return at


def text(at):
    return " ".join(m.value for m in at.markdown)


def widget(items, label):
    found = [w for w in items if w.label == label]
    assert found, f"нет элемента «{label}»"
    return found[0]


@pytest.mark.parametrize("path", PAGES)
def test_page_opens(app, path):
    page(app, path)
    assert not app.error


def test_plan_size(app):
    page(app, "ui/page_plan.py")
    widget(app.number_input, "Станков в плане").set_value(10).run()
    assert not app.exception
    assert "10 из" in text(app)


def test_request_routing(app):
    page(app, "ui/page_requests.py")
    widget(app.text_area, "Текст заявки").input("стук в шпинделе на высоких оборотах")
    widget(app.button, "Определить узел").click().run()
    assert not app.exception
    t = text(app)
    assert "Исполнитель" in t and "Уверенность сети" in t


def test_machine_card(app):
    page(app, "ui/page_machine.py")
    box = widget(app.selectbox, "Станок")
    box.select_index(3).run()
    assert not app.exception


def test_settings_saved(app):
    page(app, "ui/page_settings.py")
    widget(app.text_input, "Организация").input("Тестовое предприятие")
    widget(app.button, "Сохранить").click().run()
    assert not app.exception
    from ui import common
    assert common.settings()["organization"] == "Тестовое предприятие"


def test_october_update_recalculates_plan(app):
    page(app, "ui/page_data.py")
    widget(app.button, "Дополнить данными за октябрь 2026 года").click().run()
    assert not app.exception
    page(app, "ui/page_plan.py")
    assert widget(app.date_input, "Дата плана").value == dt.date(2026, 11, 1)


def test_page_error_is_shown_and_logged():
    def script():
        from ui import common
        try:
            raise ValueError("проверка журнала")
        except Exception as exc:
            common.page_error(exc)
    at = AppTest.from_function(script).run()
    assert not at.exception
    assert "Страница не открылась из-за ошибки ValueError" in text(at)
    from planner import paths
    assert "проверка журнала" in (paths.workspace() / "logs" / "errors.log").read_text(encoding="utf-8")
