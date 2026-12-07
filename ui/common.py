"""Общее для всех разделов: рабочая папка, настройки, набор данных и модели, оформление, форматы."""
import datetime as dt
import html
import json
import math
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from planner import features, loading, paths, pipeline, registry

APP_TITLE = "Прогноз отказов станков с ЧПУ"
DEFAULT_SETTINGS = {
    "active_dataset": "demo",
    "capacity_share": 0.15,
    "organization": "Демонстрационное предприятие",
    "approver_title": "Главный механик",
    "approver_name": "",
    "find_rate": None,          # None: брать из журнала нарядов
    "hour_value": 0,
    "threshold": None,          # None: порог нейронной сети из обучения
}
NBSP = "\u00a0"


# ---------------------------------------------------------------------------------------------
# рабочая папка и настройки

def workspace():
    return paths.workspace()


def settings():
    if "settings" not in st.session_state:
        f = workspace() / "settings.json"
        s = dict(DEFAULT_SETTINGS)
        if f.exists():
            try:
                s.update(json.loads(f.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                pass
        st.session_state["settings"] = s
    return st.session_state["settings"]


def save_settings(**changes):
    s = settings()
    s.update(changes)
    (workspace() / "settings.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")


def datasets():
    """Доступные наборы: встроенный и сохранённые в рабочей папке. Возвращает {код: (название, папка, семья)}."""
    out = {"demo": ("Демонстрационные данные", None, "demo")}
    root = workspace() / "datasets"
    if root.exists():
        for d in sorted(root.iterdir()):
            meta = d / "dataset.json"
            if meta.exists():
                try:
                    m = json.loads(meta.read_text(encoding="utf-8"))
                    out[d.name] = (m["name"], d, m.get("family", d.name))
                except (OSError, ValueError, KeyError):
                    continue
    return out


def active_id():
    s = settings()
    ds = datasets()
    return s["active_dataset"] if s["active_dataset"] in ds else "demo"


def models_folder(family):
    return workspace() / "models" / family / "current"


# ---------------------------------------------------------------------------------------------
# кэш: набор данных, подготовка, модели

def _folder_stamp(folder):
    if folder is None:
        return "builtin"
    f = Path(folder) / "dataset.json"
    return str(f.stat().st_mtime_ns) if f.exists() else "none"


@st.cache_resource(show_spinner=False, max_entries=3)
def _load_dataset(ds_id, stamp):
    info = datasets()[ds_id]
    if info[1] is None:
        return loading.load_demo()
    return loading.load_saved(info[1])


@st.cache_resource(show_spinner=False, max_entries=3)
def _prepare(fingerprint, _ds):
    return pipeline.prepare(_ds)


def _bundle_stamp(folder):
    m = Path(folder) / "meta.json"
    return str(m.stat().st_mtime_ns) if m.exists() else ""


@st.cache_resource(show_spinner=False, max_entries=4)
def _load_bundle(folder, stamp):
    return registry.load(folder)


def bundle_folder(family):
    own = models_folder(family)
    if (own / "meta.json").exists():
        return own
    if family == "demo" and (paths.MODELS_DIR / "demo" / "meta.json").exists():
        return paths.MODELS_DIR / "demo"
    return None


def current():
    """Активный набор данных, подготовленные данные и комплект моделей (или None, если моделей нет)."""
    ds_id = active_id()
    name, folder, family = datasets()[ds_id]
    with st.spinner("Загрузка данных"):
        ds = _load_dataset(ds_id, _folder_stamp(folder))
        prep = _prepare(ds.fingerprint, ds)
    bf = bundle_folder(family)
    bundle = _load_bundle(str(bf), _bundle_stamp(bf)) if bf is not None else None
    return ds_id, family, ds, prep, bundle


def need_models(bundle):
    if bundle is None or bundle.risk_model is None:
        note("Для этого набора данных модели не обучены.", warn=True)
        st.page_link("ui/page_models.py", label="Обучение моделей", icon=":material/arrow_forward:")
        st.stop()


@st.cache_data(show_spinner=False, max_entries=16)
def snapshot_frame(fingerprint, date_str, _prep):
    """Признаки допущенных станков на дату плана."""
    f = _prep.panel.build([pd.Timestamp(date_str)], training=False)
    return f


@st.cache_data(show_spinner=False, max_entries=16)
def fleet_status(fingerprint, date_str, _prep):
    """Состояние парка на дату: в эксплуатации, в ремонте, введены недавно."""
    f = _prep.panel.snapshot(pd.Timestamp(date_str))
    active = ~f["decommissioned"] & (f["days_in_service"] >= 0)
    return {"в эксплуатации": int(active.sum()), "в ремонте": int((active & f["in_repair"]).sum()),
            "введены менее 30 дней назад": int((active & ~f["commissioned_30d"]).sum())}


def machine_label(row):
    return f"{row['inventory_no']} · {row['model_code']} · {row['workshop_name']}"


@st.cache_data(show_spinner=False, max_entries=8)
def history_scores(fingerprint, bundle_stamp, _prep, _model):
    """Вероятность по всем станкам на каждый понедельник периода данных (для карточки станка)."""
    dates = features.snapshot_grid(_prep.clean.data_start + pd.Timedelta(days=features.FIRST_SNAPSHOT_LAG),
                                   _prep.plan_date, "W-MON")
    f = _prep.panel.build(dates, training=False)
    f["вероятность"] = _model.predict_proba(f)[:, 1]
    return f[["machine_id", "snapshot_date", "вероятность", "failure_30d", "target_known"]]


# ---------------------------------------------------------------------------------------------
# оформление

# цвета: нейтральная основа и один тёплый акцент для риска и отказов
INK = "#1C1C1A"
MUTED = "#6B6B66"
LINE = "#E3E3DF"
PANEL = "#F5F5F3"
ACCENT = "#C2410C"
GRAY = "#8C8C85"
LIGHT = "#C9C9C3"

CSS = """
<style>
  .block-container {padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1320px;}
  h1 {font-size: 1.55rem !important; margin-bottom: 0 !important; letter-spacing: -.005em;}
  h2, h3 {letter-spacing: -.005em;}
  .pm-sub {color: #6B6B66; font-size: .9rem; margin: .1rem 0 1rem 0;}
  .pm-kv {border-collapse: collapse; width: 100%; font-size: .95rem; margin: .1rem 0 .8rem 0;}
  .pm-kv td {padding: .34rem .8rem .34rem 0; vertical-align: top; border-bottom: 1px solid #ECECE8;}
  .pm-kv td.k {color: #6B6B66; width: 52%;}
  .pm-kv td.v {color: #1C1C1A;}
  .pm-row {display: flex; flex-wrap: wrap; gap: .25rem 2rem; margin: .2rem 0 .9rem 0; font-size: .95rem;}
  .pm-row .k {color: #6B6B66; margin-right: .4rem;}
  .pm-row .v {font-weight: 700; color: #1C1C1A; white-space: nowrap;}
  .pm-row .x {color: #6B6B66; margin-left: .4rem;}
  .pm-note {border-left: 3px solid #1C1C1A; background: #F5F5F3; padding: .55rem .9rem; margin: .3rem 0 .9rem 0;
            font-size: .93rem;}
  .pm-note.warn {border-left-color: #C2410C;}
  footer {visibility: hidden;}
  [data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p {font-size: 0;}
  [data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p::after {
      content: "Выбрать файлы"; font-size: .92rem;}
  [data-testid="stFileUploaderDropzoneInstructions"] span {font-size: 0;}
  [data-testid="stFileUploaderDropzoneInstructions"] span::after {content: "или перетащить сюда, до 500 МБ на файл";
      font-size: .85rem;}
  header[data-testid="stHeader"] {background: #FFFFFF; border-bottom: 1px solid #E3E3DF;}
  header[data-testid="stHeader"] [data-testid="stTopNavLink"],
  header[data-testid="stHeader"] [data-testid="stTopNavSection"] {background: transparent; border-radius: 0;}
  header[data-testid="stHeader"] [data-testid="stTopNavLink"] p,
  header[data-testid="stHeader"] [data-testid="stTopNavSection"] p {color: #55554F;}
  header[data-testid="stHeader"] [data-testid="stTopNavLink"]:hover p,
  header[data-testid="stHeader"] [data-testid="stTopNavSection"]:hover p {color: #1C1C1A;}
  header[data-testid="stHeader"] [data-testid="stTopNavLink"][aria-current="page"] {box-shadow: inset 0 -2px 0 #1C1C1A;}
  header[data-testid="stHeader"] [data-testid="stTopNavLink"][aria-current="page"] p {color: #1C1C1A; font-weight: 700;}
  [data-testid="InputInstructions"] {display: none;}
</style>
"""


def style():
    st.markdown(CSS, unsafe_allow_html=True)


def page_title(title, sub=None):
    st.title(title, anchor=False)
    if sub:
        st.markdown(f'<p class="pm-sub">{html.escape(sub)}</p>', unsafe_allow_html=True)


def kv(rows):
    """Таблица «название — значение»."""
    body = "".join(f'<tr><td class="k">{html.escape(str(k))}</td><td class="v">{html.escape(str(v))}</td></tr>'
                   for k, v in rows)
    st.markdown(f'<table class="pm-kv">{body}</table>', unsafe_allow_html=True)


def figures(items):
    """Строка сводки в одну линию: [(подпись, значение, пояснение)]."""
    cells = []
    for item in items:
        k, v = item[0], item[1]
        extra = f'<span class="x">{html.escape(str(item[2]))}</span>' if len(item) > 2 and item[2] else ""
        cells.append(f'<span><span class="k">{html.escape(str(k))}</span><span class="v">{html.escape(str(v))}</span>'
                     f'{extra}</span>')
    st.markdown(f'<div class="pm-row">{"".join(cells)}</div>', unsafe_allow_html=True)


def ru_table(df, digits):
    """Числа в таблице с десятичной запятой и пробелом между разрядами, пропуски как «—».
    digits: {столбец: знаков после запятой}. Значения остаются числами, сортировка работает."""
    df = df.copy()
    fmt = {}
    for col, d in digits.items():
        if df[col].isna().any():          # пустые ячейки Streamlit показывает как None, поэтому столбец в текст
            df[col] = [("—" if pd.isna(v) else fnum(float(v), d)) for v in df[col]]
        else:
            fmt[col] = (lambda dd: (lambda v: fnum(float(v), dd)))(d)
    return df.style.format(fmt)


def risk_style(df, col):
    """Подсветка вероятности тёплым фоном: чем выше риск, тем насыщеннее (как условное форматирование)."""
    def cell(v):
        if pd.isna(v):
            return ""
        a = 0.05 + 0.40 * min(max(float(v), 0.0), 100.0) / 100.0
        return f"background-color: rgba(194, 65, 12, {a:.2f})"
    return df.style.map(cell, subset=[col])


def note(text, warn=False):
    """Сообщение о результате действия или о проблеме с данными."""
    st.markdown(f'<div class="pm-note{" warn" if warn else ""}">{html.escape(text)}</div>', unsafe_allow_html=True)


def page_error(exc):
    """Сбой страницы: короткое сообщение на экране, подробности в журнале logs/errors.log рабочей папки."""
    import traceback
    log = paths.workspace() / "logs" / "errors.log"
    try:
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}\n"
                    f"{''.join(traceback.format_exception(type(exc), exc, exc.__traceback__))}\n")
        where = f" Подробности записаны в файл {log}."
    except OSError:
        where = ""
    note(f"Страница не открылась из-за ошибки {type(exc).__name__}.{where} Обновите страницу или откройте "
         "другой раздел, данные и модели не изменились.", warn=True)


def status_line(ds, prep, bundle):
    parts = [ds.name, f"данные по {fdate(prep.clean.data_end)}"]
    if bundle is not None:
        parts.append(f"модели от {fdate(bundle.created[:10])}")
    return " · ".join(parts)


# ---------------------------------------------------------------------------------------------
# форматы

def fnum(x, digits=0):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "нет данных"
    s = f"{x:,.{digits}f}".replace(",", NBSP).replace(".", ",")
    return s


def fpct(x, digits=1):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "нет данных"
    return f"{fnum(100 * x, digits)}{NBSP}%"


def fdate(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    return pd.Timestamp(x).strftime("%d.%m.%Y")


def fstamp(s):
    """Метка обучения «2026-12-07 12:27:05» в виде «07.12.2026 12:27»."""
    s = str(s or "")
    return f"{fdate(s[:10])} {s[11:16]}".strip() if len(s) >= 10 else s


def frub(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "нет данных"
    if abs(x) >= 1e6:
        return f"{fnum(x / 1e6, 2)}{NBSP}млн{NBSP}руб."
    return f"{fnum(x, 0)}{NBSP}руб."


# ---------------------------------------------------------------------------------------------
# графики

RU_LOCALE = {
    "number": {"decimal": ",", "thousands": NBSP, "grouping": [3], "currency": ["", f"{NBSP}руб."],
               "percent": f"{NBSP}%", "minus": "\u2212"},
    "time": {"dateTime": "%A, %e %B %Y г. %X", "date": "%d.%m.%Y", "time": "%H:%M:%S",
             "periods": ["AM", "PM"],
             "days": ["воскресенье", "понедельник", "вторник", "среда", "четверг", "пятница", "суббота"],
             "shortDays": ["вс", "пн", "вт", "ср", "чт", "пт", "сб"],
             "months": ["январь", "февраль", "март", "апрель", "май", "июнь", "июль", "август", "сентябрь",
                        "октябрь", "ноябрь", "декабрь"],
             "shortMonths": ["янв", "фев", "мар", "апр", "май", "июн", "июл", "авг", "сен", "окт", "ноя", "дек"]},
}


def chart(c, height=300):
    if height is not None:
        c = c.properties(height=height)
    c = c.configure(locale=RU_LOCALE, font="PT Sans").configure_axis(
        labelFontSize=12, titleFontSize=12, titleFontWeight="normal", titleColor=MUTED, labelColor="#3A3A36",
        grid=True, gridColor="#EFEFEB", domainColor=LIGHT, tickColor=LIGHT).configure_legend(
        labelFontSize=12, orient="bottom", labelColor="#3A3A36", labelLimit=320, symbolStrokeWidth=1.5).configure_view(
        stroke=None)
    st.altair_chart(c, width="stretch")


# ---------------------------------------------------------------------------------------------
# наборы данных в рабочей папке

def new_dataset_id():
    return "ds_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def store_dataset(ds, family=None):
    ds_id = new_dataset_id()
    folder = workspace() / "datasets" / ds_id
    loading.save_dataset(ds, folder)
    meta_f = folder / "dataset.json"
    meta = json.loads(meta_f.read_text(encoding="utf-8"))
    meta["family"] = family or ds_id
    meta_f.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return ds_id


def archive_dataset(ds_id):
    info = datasets().get(ds_id)
    if not info or info[1] is None:
        return
    target = workspace() / "archive" / "datasets" / ds_id
    target.parent.mkdir(parents=True, exist_ok=True)
    registry.safe_move(info[1], target)
