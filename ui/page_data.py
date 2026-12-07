"""Данные: текущий набор, загрузка и дополнение, проверка, просмотр таблиц, формат файлов."""
import datetime as dt

import pandas as pd
import streamlit as st

from planner import cleaning, loading, paths, reports, schema
from ui import common as c

ds_id, family, ds, prep, bundle = c.current()
c.page_title("Данные", c.status_line(ds, prep, bundle))

flash = st.session_state.pop("data_flash", None)
if flash:
    c.note(flash)

counts = ds.counts()
start, end = ds.period()
warn = sum(i.level == "замечание" for i in ds.issues)
cl = prep.clean
stale = cleaning.stale_sources(cl, prep.plan_date)
left, right = st.columns([1.3, 1])
with left:
    st.subheader("Текущий набор", anchor=False)
    c.kv([("Название", ds.name), ("Источник", ds.source),
          ("Суточные сводки", f"с {c.fdate(start)} по {c.fdate(end)}" if start else "нет"),
          ("Станков в парке", c.fnum(len(cl.machines))),
          ("Аварийных ремонтов", c.fnum(int((cl.orders["kind"] == "emergency").sum()))),
          ("Записей во всех таблицах", c.fnum(sum(counts.values()))),
          ("Проверка", "ошибок нет" + (f", замечаний {warn}" if warn else "")),
          ("Свежесть к дате плана", "пропусков нет" if not stale else
           "нет свежих записей в источниках " + ", ".join(x["источник"] for x in stale)),
          ("Контрольная сумма", ds.fingerprint)])
    if stale:
        c.note(cleaning.stale_text(stale), warn=True)
with right:
    st.subheader("Наборы данных", anchor=False)
    sets = c.datasets()
    ids = list(sets)
    pick = st.selectbox("Набор", ids, index=ids.index(ds_id), format_func=lambda i: sets[i][0])
    b1, b2 = st.columns(2)
    with b1:
        if st.button("Сделать текущим", disabled=pick == ds_id, width="stretch"):
            c.save_settings(active_dataset=pick)
            st.session_state["data_flash"] = f"Текущим сделан набор «{sets[pick][0]}»."
            st.rerun()
    with b2:
        if st.button("Перенести в архив", disabled=pick in ("demo", ds_id), width="stretch"):
            c.archive_dataset(pick)
            st.session_state["data_flash"] = f"Набор «{sets[pick][0]}» перенесён в архив."
            st.rerun()
    if family == "demo" and cl.data_end < pd.Timestamp("2026-10-31"):
        st.write("")
        if st.button("Дополнить данными за октябрь 2026 года", icon=":material/upload:", width="stretch"):
            upd = paths.DEMO_UPDATE_DIR / "update_2026_10.zip"
            with st.spinner("Загрузка и проверка"):
                new = loading.build_dataset([(upd.name, upd.read_bytes())], "Демонстрационные данные с октябрём 2026",
                                            base=ds)
            if new.errors:
                st.session_state["data_flash"] = "Обновление не загружено. " + new.errors[0].message
            else:
                new_id = c.store_dataset(new, family="demo")
                c.save_settings(active_dataset=new_id)
                st.session_state["data_flash"] = ("Данные за октябрь 2026 года добавлены. План, карточки станков "
                                                  "и эффект пересчитаны по новым данным.")
            st.rerun()

st.subheader("Загрузка данных", anchor=False)
with st.form("upload", clear_on_submit=False):
    files = st.file_uploader("Архив ZIP с файлами CSV, книга XLSX или отдельные CSV", type=["zip", "xlsx", "csv"],
                             accept_multiple_files=True)
    f1, f2 = st.columns([1, 1])
    with f1:
        mode = st.radio("Способ", ["Дополнить текущий набор", "Новый набор"], horizontal=True)
    with f2:
        name = st.text_input("Название набора", value=f"Данные от {dt.date.today():%d.%m.%Y}", max_chars=80)
    go = st.form_submit_button("Загрузить и проверить", type="primary")
if go:
    if not files:
        c.note("Выберите файлы для загрузки.", warn=True)
    else:
        with st.spinner("Чтение и проверка файлов"):
            payload = [(f.name, f.getvalue()) for f in files]
            new = loading.build_dataset(payload, name.strip() or "Загруженные данные",
                                        base=ds if mode == "Дополнить текущий набор" else None)
        issues = pd.DataFrame([i.as_row() for i in new.issues])
        if new.errors:
            c.note("Набор не сохранён, в файлах есть ошибки. Исправьте их и загрузите файлы снова.", warn=True)
            st.dataframe(issues, hide_index=True, width="stretch")
        else:
            try:
                with st.spinner("Подготовка набора"):
                    from planner import pipeline
                    pipeline.prepare(new)
            except Exception as exc:  # данные пользователя могут не подойти к расчёту
                why = str(exc) if isinstance(exc, ValueError) else f"Ошибка {type(exc).__name__} ({exc})."
                c.note(f"Набор не сохранён, данные не подходят для расчёта признаков. {why}", warn=True)
                st.stop()
            fam = family if mode == "Дополнить текущий набор" else None
            new_id = c.store_dataset(new, family=fam)
            c.save_settings(active_dataset=new_id)
            msg = f"Набор «{new.name}» сохранён и сделан текущим."
            if fam is None:
                msg += " Для нового набора нужно обучить модели в разделе «Обучение»."
            st.session_state["data_flash"] = msg
            st.rerun()

with st.expander("Журнал проверки и очистки"):
    if ds.issues:
        st.dataframe(pd.DataFrame([i.as_row() for i in ds.issues]), hide_index=True, width="stretch")
    st.dataframe(cl.log_table(), hide_index=True, width="stretch")

with st.expander("Просмотр таблиц"):
    titles = schema.table_titles()
    tname = st.selectbox("Таблица", list(ds.tables),
                         format_func=lambda n: f"{titles.get(n, n)} ({n}), записей {c.fnum(len(ds.tables[n]))}")
    st.dataframe(ds.tables[tname].head(500), hide_index=True, width="stretch", height=320)

with st.expander("Формат данных"):
    st.download_button("Шаблон данных в Excel", data=reports.template_xlsx(), file_name="shablon_dannyh.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       icon=":material/download:")
    st.dataframe(pd.DataFrame([{"Таблица": t.name, "Содержание": t.title, "Обязательная": "да" if t.required else "нет",
                                "Столбцов": len(t.columns)} for t in schema.TABLES.values()]),
                 hide_index=True, width="stretch")
