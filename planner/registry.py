"""Хранение обученных моделей и отчётов о качестве.

Комплект моделей лежит в одной папке:
    meta.json            когда и на каких данных обучено, версии библиотек, главные метрики
    risk_model.joblib    модель риска отказа (scikit-learn)
    risk_report.json     таблицы проверки модели риска
    risk_test.csv.gz     прогноз на тестовой части по строкам (для графиков)
    textnet.json, textnet_weights.npz, text_report.json   нейронная сеть для заявок
Встроенный комплект лежит в папке models проекта, переобученные в рабочей папке пользователя.
Прежний комплект при замене переносится в архив, ничего не удаляется.
"""
import datetime as dt
import json
import platform
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import __version__
from .textnet import CharCNN


def library_versions():
    import sklearn
    out = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
           "scikit-learn": sklearn.__version__, "planner": __version__}
    try:
        import torch
        out["torch"] = torch.__version__
    except Exception:
        out["torch"] = "не установлен"
    return out


def _df_to(obj):
    if isinstance(obj, pd.DataFrame):
        d = obj.copy()
        for c in d.columns:
            if pd.api.types.is_datetime64_any_dtype(d[c]):
                d[c] = d[c].dt.strftime("%Y-%m-%d")
        return {"__df__": json.loads(d.to_json(orient="split", force_ascii=False, date_format="iso"))}
    if isinstance(obj, dict):
        return {str(k): _df_to(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_df_to(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (pd.Timestamp, dt.date)):
        return str(obj)[:10]
    return obj


def _df_from(obj):
    if isinstance(obj, dict):
        if "__df__" in obj:
            s = obj["__df__"]
            return pd.DataFrame(s["data"], columns=s["columns"])
        return {k: _df_from(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_df_from(v) for v in obj]
    return obj


def write_json(path, obj):
    Path(path).write_text(json.dumps(_df_to(obj), ensure_ascii=False, indent=1), encoding="utf-8")


def read_json(path):
    return _df_from(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class Bundle:
    folder: Path
    meta: dict
    risk_model: object
    risk_report: dict
    risk_test: pd.DataFrame
    textnet: CharCNN
    text_report: dict
    component_model: object = None
    problem: str = ""

    @property
    def created(self):
        return self.meta.get("created", "")


def _retry(action, attempts=6, pause=0.5):
    """В Windows антивирус и индексатор ненадолго держат только что записанные файлы. Перенос и удаление
    папки повторяются несколько раз, прежде чем ошибка дойдёт до пользователя."""
    for i in range(attempts):
        try:
            return action()
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(pause)


def safe_move(src, dst):
    return _retry(lambda: shutil.move(str(src), str(dst)))


def safe_rmtree(folder):
    return _retry(lambda: safe_rmtree(folder))


def _archive_path(parent):
    """Папка архива с меткой времени; если такая уже есть, добавляется номер."""
    base = parent / "archive" / dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    path, n = base, 2
    while path.exists():
        path, n = base.with_name(f"{base.name}_{n}"), n + 1
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def save(folder, risk_result, text_result, dataset, data_period, extra=None, component_model=None, text_from=None):
    """Сохраняет комплект моделей. Прежний комплект в той же папке переносится в архив.
    text_from: папка, из которой берётся нейронная сеть, если она не переобучалась."""
    folder = Path(folder)
    tmp = folder.with_name(folder.name + ".tmp")
    if tmp.exists():
        safe_rmtree(tmp)
    tmp.mkdir(parents=True)
    r = risk_result
    joblib.dump(r.model, tmp / "risk_model.joblib", compress=3)
    if component_model is not None:
        joblib.dump(component_model, tmp / "component_model.joblib", compress=3)
    head = r.test[r.test["итоговая"]].iloc[0]
    report = {"chosen": r.chosen, "columns": r.columns, "split": r.split, "validation": r.validation,
              "test": r.test, "bootstrap": r.bootstrap_rows, "calibration": r.calibration, "by_date": r.by_date,
              "capture_curve": r.capture_curve, "importance": r.importance, "notes": r.notes, "rule": r.best_rule}
    if extra:
        report.update(extra)
    write_json(tmp / "risk_report.json", report)
    r.test_frame.to_csv(tmp / "risk_test.csv.gz", index=False, encoding="utf-8")
    if text_result is not None:
        text_result.net.save(tmp)
        write_json(tmp / "text_report.json", {
            "metrics": text_result.metrics, "confusion": text_result.confusion.reset_index(names="по наряду"),
            "coverage": text_result.coverage, "history": pd.DataFrame(text_result.history),
            "split": text_result.split, "errors": text_result.errors.head(200), "notes": text_result.notes})
    meta = {
        "created": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": dataset.name, "dataset_fingerprint": dataset.fingerprint,
        "data_period": [str(data_period[0])[:10], str(data_period[1])[:10]],
        "versions": library_versions(),
        "risk_model": r.chosen,
        "risk_test": {"ROC-AUC": float(head["ROC-AUC"]), "доля отказов в списке": float(head["доля отказов в списке"]),
                      "точность списка": float(head["точность списка"]), "PR-AUC": float(head["PR-AUC"])},
        "text_test": ({"точность (узел)": float(text_result.metrics.iloc[0]["точность (узел)"]),
                       "точность (специалист)": float(text_result.metrics.iloc[0]["точность (специалист)"])}
                      if text_result is not None else None),
    }
    (tmp / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    src = Path(text_from) if text_from else folder
    if text_result is None and (src / "textnet.json").exists():
        for name in ("textnet.json", "textnet_weights.npz", "text_report.json"):
            if (src / name).exists():
                shutil.copy2(src / name, tmp / name)
        old = json.loads((src / "meta.json").read_text(encoding="utf-8")) if (src / "meta.json").exists() else {}
        meta["text_test"] = old.get("text_test")
        (tmp / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    if folder.exists():
        safe_move(folder, _archive_path(folder.parent))
    safe_move(tmp, folder)
    return folder


def load(folder):
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    problem = ""
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            risk_model = joblib.load(folder / "risk_model.joblib")
        except Exception as exc:
            risk_model = None
            problem = f"модель риска не загружается ({type(exc).__name__}), нужно переобучение"
        comp = None
        if (folder / "component_model.joblib").exists():
            try:
                comp = joblib.load(folder / "component_model.joblib")
            except Exception:
                comp = None
    if any("InconsistentVersion" in type(w.message).__name__ for w in caught) and not problem:
        problem = ("модель сохранена в другой версии scikit-learn; прогноз работает, но лучше переобучить "
                   "модели в разделе «Обучение»")
    risk_report = read_json(folder / "risk_report.json")
    risk_test = pd.read_csv(folder / "risk_test.csv.gz", parse_dates=["snapshot_date"])
    net = CharCNN.load(folder) if (folder / "textnet.json").exists() else None
    text_report = read_json(folder / "text_report.json") if (folder / "text_report.json").exists() else {}
    return Bundle(folder, meta, risk_model, risk_report, risk_test, net, text_report, comp, problem)


def archived(folder):
    arch = Path(folder).parent / "archive"
    if not arch.exists():
        return []
    out = []
    for d in sorted(arch.iterdir(), reverse=True):
        try:
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            out.append((d, meta))
        except Exception:
            continue
    return out


def promote(src, current):
    """Делает комплект из папки src рабочим: прежний рабочий комплект уходит в архив."""
    src, current = Path(src), Path(current)
    current.parent.mkdir(parents=True, exist_ok=True)
    if current.exists():
        safe_move(current, _archive_path(current.parent))
    safe_move(src, current)
    return current


def discard(folder):
    """Удаляет непринятый комплект (кандидат после обучения)."""
    folder = Path(folder)
    if folder.exists():
        safe_rmtree(folder)


def promote_to_archive(current):
    """Переносит рабочий комплект в архив (после этого используется встроенный комплект)."""
    current = Path(current)
    if current.exists():
        safe_move(current, _archive_path(current.parent))
