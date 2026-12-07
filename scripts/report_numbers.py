"""Сводка чисел для README, ноутбука и презентации: docs/numbers.json.

Все числа берутся из встроенного комплекта моделей (models/demo) и демонстрационных данных.
Запуск из корня проекта: python scripts/report_numbers.py
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from planner import evaluation as ev  # noqa: E402
from planner import features, loading, paths, pipeline, planning, registry  # noqa: E402

CAPACITY = 0.15


def table(x):
    return x if isinstance(x, pd.DataFrame) else pd.DataFrame(x)


def plan_numbers(prep, bundle):
    t = prep.plan_date
    snap = prep.panel.build([t], training=False)
    status = prep.panel.snapshot(t)
    k = max(1, math.ceil(CAPACITY * len(snap) - 1e-6))
    typical = planning.typical_values(snap, bundle.risk_model.columns)
    plan, _ = planning.make_plan(snap, bundle.risk_model, bundle.component_model, bundle.textnet.specialist, k, typical)
    listed = plan[plan["в плане"]]
    active = ~status["decommissioned"] & (status["days_in_service"] >= 0)
    return {"дата плана": str(t.date()), "допущено станков": len(snap), "в ремонте": int((active & status["in_repair"]).sum()),
            "станков в плане": k, "ожидается станков с отказом в парке": float(plan["вероятность"].sum()),
            "ожидается станков с отказом в плане": float(listed["вероятность"].sum()),
            "узлы в плане": listed["узел"].value_counts().to_dict()}


def main():
    ds = loading.load_demo()
    prep = pipeline.prepare(ds)
    b = registry.load(paths.MODELS_DIR / "demo")
    r, tr = b.risk_report, b.text_report
    c = prep.clean
    out = {"модели обучены": b.meta["created"], "отпечаток данных": ds.fingerprint}

    out["данные"] = {
        "таблиц": len(ds.tables), "станков": int(len(c.machines)), "записей": int(sum(ds.counts().values())),
        "сводки с": str(ds.period()[0]), "сводки по": str(ds.period()[1]),
        "аварийных ремонтов": int((c.orders["kind"] == "emergency").sum()),
        "нарядов": int(len(c.orders)), "заявок": int(len(c.requests)), "сообщений УЧПУ": int(len(c.alarms)),
        "правил очистки сработало": int(len(c.log_table())),
    }
    upd = paths.DEMO_UPDATE_DIR / "update_2026_10.zip"
    ds_oct = loading.build_dataset([(upd.name, upd.read_bytes())], "с октябрём", base=ds)
    out["данные с октябрём"] = {"записей": int(sum(ds_oct.counts().values())), "сводки по": str(ds_oct.period()[1])}
    prep_oct = pipeline.prepare(ds_oct)

    out["обучающая выборка"] = {"срезов": int(len(prep.panel.training_dates())), "строк": int(r["rows"]),
                                "отказов": int(r["failures"]), "доля строк с отказом": r["failures"] / r["rows"],
                                "горизонт, дней": features.HORIZON, "признаков": len(r["columns"])}
    out["деление"] = r["split"]
    test = table(r["test"])
    out["выбранная модель"] = r["chosen"]
    out["лучшее правило"] = r["rule"]
    out["пояснения выбора"] = r["notes"]
    out["тест"] = test.drop(columns=["итоговая"]).set_index("модель").to_dict(orient="index")
    out["проверка"] = table(r["validation"]).set_index("модель").to_dict(orient="index")
    out["бутстреп"] = r["bootstrap"]
    out["важность признаков"] = table(r["importance"]).head(8).to_dict(orient="records")
    out["калибровка на тесте"] = table(r["calibration"]).to_dict(orient="records")
    bd = table(r["by_date"])
    out["доля отказов в плане по датам теста"] = {
        "дат": int(len(bd)), "наименьшая": float(bd["доля отказов в списке"].min()),
        "наибольшая": float(bd["доля отказов в списке"].max())}
    out["узел для проверки"] = r["component_report"]

    m = table(tr["metrics"]).set_index("модель").to_dict(orient="index")
    cov = table(tr["coverage"])
    row = cov.loc[(cov["порог уверенности"] - b.textnet.threshold).abs().idxmin()]
    out["нейронная сеть"] = {"метрики теста": m, "деление": tr["split"], "порог": b.textnet.threshold,
                             "доля автоматически на тесте": float(row["доля заявок автоматически"]),
                             "точность автоматической передачи на тесте": float(row["точность автоматической передачи"]),
                             "узлов": len(b.textnet.classes), "пояснения": tr.get("notes", [])}

    out["план"] = plan_numbers(prep, b)
    out["план с октябрём"] = plan_numbers(prep_oct, b)

    # слепая проверка: срезы после конца теста, исход которых стал известен только из октябрьской выгрузки;
    # модели обучены на данных по 30.09.2026 и эти исходы не видели
    from planner import risk as risk_mod
    last_known = prep_oct.clean.data_end + pd.Timedelta(days=1) - pd.Timedelta(days=features.HORIZON)
    dates = list(features.snapshot_grid(pd.Timestamp(r["split"]["тест"][1]) + pd.Timedelta(days=1), last_known))
    blind = prep_oct.panel.build(dates, training=True)
    scores = {"модель": b.risk_model.predict_proba(blind[b.risk_model.columns])[:, 1]}
    scores.update(risk_mod.rules(blind))
    y_b, d_b = blind["failure_30d"], blind["snapshot_date"]
    out["слепая проверка на октябре"] = {
        "срезы": [str(pd.Timestamp(d).date()) for d in dates], "строк": int(len(blind)), "отказов": int(y_b.sum()),
        "доля отказов в плане": {k: float(ev.list_metrics(y_b, ev.in_list(v, d_b))["capture"])
                                 for k, v in scores.items()}}

    stats = planning.order_statistics(c)
    fleet = out["план"]["допущено станков"]
    k = out["план"]["станков в плане"]
    find = round(float(stats["осмотр находит неисправность"]), 2)
    test_frame = b.risk_test
    cap = ev.list_metrics(test_frame["failure_30d"],
                          ev.in_list(test_frame["вероятность"], test_frame["snapshot_date"], k / fleet))["capture"]
    eff = planning.effect(stats, cap, fleet, k, find, 0.0)
    out["журнал нарядов"] = {key: v for key, v in stats.items() if key != "по узлам"}
    out["отказы по узлам"] = stats["по узлам"].to_dict(orient="records")
    out["эффект"] = dict(eff, **{"станков в плане": k, "доля отказов в плане": cap, "доля предотвращённых": find})
    cap_b = planning.capture_interval(test_frame, k / fleet)
    find_b = planning.wilson(stats["осмотр, найдено"], stats["осмотр, найдено"] + stats["осмотр, пропущено"])
    lo, hi = planning.effect_range(stats, cap_b, find_b, fleet, k, 0.0)
    out["эффект, диапазон"] = {"доля отказов в плане, 95% интервал": list(cap_b),
                               "доля предотвращённых, 95% интервал Уилсона": list(find_b),
                               "итог, руб в год, нижняя оценка": lo, "итог, руб в год, верхняя оценка": hi}
    shares = np.round(np.arange(0.05, 0.41, 0.05), 2)
    tab = planning.capacity_table(stats, test_frame, find, 0.0, shares=shares, rule_name=r["rule"], fleet=fleet)
    out["эффект по размеру плана"] = tab[["способ", "доля парка", "станков в плане", "доля отказов в плане",
                                          "итог, руб в год"]].to_dict(orient="records")
    out["кривая плана"] = table(r["capture_curve"]).to_dict(orient="records")
    out["покрытие сети"] = table(tr["coverage"]).to_dict(orient="records")
    from planner import risk
    keep = {"C", "max_iter", "learning_rate", "max_depth", "min_samples_leaf", "l2_regularization", "n_estimators",
            "max_features"}
    out["параметры моделей"] = {name: {k2: v for k2, v in est.get_params().items() if k2 in keep}
                                for name, est in risk.candidates().items()}

    folder = ROOT / "docs"
    folder.mkdir(exist_ok=True)

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating, float)):
            return None if not np.isfinite(o) else round(float(o), 6)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return o

    (folder / "numbers.json").write_text(json.dumps(clean(out), ensure_ascii=False, indent=1), encoding="utf-8")
    print("docs/numbers.json")


if __name__ == "__main__":
    main()
