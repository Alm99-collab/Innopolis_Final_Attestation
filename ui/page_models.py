"""Обучение моделей на текущем наборе данных, приёмка новой версии, возврат прежней."""
import time

import pandas as pd
import streamlit as st

from planner import pipeline, registry, textnet
from ui import common as c

ds_id, family, ds, prep, bundle = c.current()
c.page_title("Обучение")

flash = st.session_state.pop("models_flash", None)
if flash:
    c.note(flash)

current = c.models_folder(family)
candidate = current.parent / "candidate"


def summary(b):
    if b is None:
        return {}
    m = b.meta
    rt, tt = m.get("risk_test") or {}, m.get("text_test") or {}
    return {"Дата обучения": c.fstamp(m["created"]),
            "Набор данных": m.get("dataset", ""),
            "Период данных": f"{c.fdate(m['data_period'][0])} – {c.fdate(m['data_period'][1])}",
            "Модель риска": m.get("risk_model", ""),
            "Доля отказов в плане (тест)": c.fpct(rt.get("доля отказов в списке"), 1),
            "Точность плана (тест)": c.fpct(rt.get("точность списка"), 1),
            "ROC-AUC (тест)": c.fnum(rt.get("ROC-AUC"), 3),
            "Точность нейронной сети по узлу (тест)": c.fpct(tt.get("точность (узел)"), 1) if tt else "не обучена"}


left, right = st.columns([1.2, 1])
with left:
    st.subheader("Рабочие модели", anchor=False)
    if bundle is None:
        c.note("Для текущего набора данных модели не обучены.", warn=True)
    else:
        src = "встроенный комплект" if str(bundle.folder).startswith(str(c.paths.MODELS_DIR)) else "рабочая папка"
        c.kv(list(summary(bundle).items()) + [("Хранение", src), ("Версии библиотек", ", ".join(
            f"{k} {v}" for k, v in bundle.meta.get("versions", {}).items()))])

with right:
    st.subheader("Обучение на текущих данных", anchor=False)
    has_torch = textnet.torch_available()
    c.kv([("Набор данных", ds.name), ("Данные по", c.fdate(prep.clean.data_end))])
    train_nn = st.checkbox("Переобучить нейронную сеть для заявок" + ("" if has_torch else " (нужен PyTorch)"),
                           value=has_torch, disabled=not has_torch)
    if st.button("Обучить модели", type="primary", icon=":material/model_training:"):
        registry.discard(candidate)
        t0 = time.time()
        with st.status("Обучение моделей", expanded=True) as status:
            box = st.empty()
            lines = []

            def say(msg):
                lines.append(f"{time.time() - t0:5.0f} с   {msg}")
                box.code("\n".join(lines[-14:]), language=None)

            try:
                rr, tr, comp, extra = pipeline.train_all(ds, prep, train_text=train_nn, progress=say)
                registry.save(candidate, rr, tr, ds, (prep.clean.data_start, prep.clean.data_end), extra=extra,
                              component_model=comp, text_from=bundle.folder if bundle is not None else None)
                status.update(label=f"Обучение завершено за {time.time() - t0:.0f} с", state="complete",
                              expanded=False)
            except ValueError as exc:
                status.update(label="Обучение не выполнено", state="error")
                c.note(str(exc), warn=True)

if (candidate / "meta.json").exists():
    st.subheader("Новые модели", anchor=False)
    new = registry.load(candidate)
    cur, nw = summary(bundle), summary(new)
    keys = list(nw)
    st.dataframe(pd.DataFrame({"Показатель": keys, "Рабочие": [cur.get(k, "—") for k in keys],
                               "Новые": [nw[k] for k in keys]}), hide_index=True, width="stretch")
    a, b, _ = st.columns([1, 1, 2])
    with a:
        if st.button("Принять новые модели", type="primary", width="stretch"):
            registry.promote(candidate, current)
            st.session_state["models_flash"] = "Новые модели приняты. Прежние перенесены в архив."
            st.rerun()
    with b:
        if st.button("Оставить рабочие", width="stretch"):
            registry.discard(candidate)
            st.session_state["models_flash"] = "Новые модели удалены, рабочие модели не изменились."
            st.rerun()

arch = registry.archived(current)
if arch:
    with st.expander(f"Архив моделей ({len(arch)})"):
        rows = []
        for folder, meta in arch:
            rt = meta.get("risk_test") or {}
            rows.append({"Дата обучения": c.fstamp(meta.get("created", "")), "Набор данных": meta.get("dataset", ""),
                         "Модель риска": meta.get("risk_model", ""),
                         "Доля отказов в плане, %": 100 * rt.get("доля отказов в списке", float("nan"))})
        st.dataframe(c.ru_table(pd.DataFrame(rows), {"Доля отказов в плане, %": 1}), hide_index=True, width="stretch")
        idx = st.selectbox("Версия", range(len(arch)), format_func=lambda i: c.fstamp(arch[i][1].get("created", "")))
        if st.button("Сделать эту версию рабочей"):
            registry.promote(arch[idx][0], current)
            st.session_state["models_flash"] = f"Рабочими сделаны модели от {c.fstamp(arch[idx][1].get('created', ''))}."
            st.rerun()

if family == "demo" and (current / "meta.json").exists():
    with st.expander("Встроенные модели"):
        if st.button("Вернуть встроенные модели"):
            registry.promote_to_archive(current)
            st.session_state["models_flash"] = "Рабочими снова стали встроенные модели. Обученные перенесены в архив."
            st.rerun()
