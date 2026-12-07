"""Модель риска, метрики плана осмотров и расчёт эффекта."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from planner import evaluation as ev
from planner import pipeline, planning, risk


def test_in_list_per_date():
    score = [0.9, 0.1, 0.5, 0.3, 0.8, 0.2, 0.7, 0.6]
    dates = ["a"] * 4 + ["b"] * 4
    assert ev.in_list(score, dates, k=2).tolist() == [True, False, True, False, True, False, True, False]
    assert ev.in_list(score, dates, share=0.25).sum() == 2


def test_list_metrics():
    y = np.array([1, 0, 1, 0, 1, 0])
    flagged = np.array([True, True, False, False, True, False])
    m = ev.list_metrics(y, flagged)
    assert m["capture"] == pytest.approx(2 / 3)
    assert m["precision"] == pytest.approx(2 / 3)


def test_split_dates_leave_gap():
    tr, va, te = risk.split_dates(pd.date_range("2024-01-01", periods=100, freq="W-MON"))
    gap = np.timedelta64(risk.GAP_DAYS, "D")
    assert tr.max() + gap < va.min() and va.max() + gap < te.min()


def table(x):
    return x if isinstance(x, pd.DataFrame) else pd.DataFrame(x)


def test_shipped_split_is_chronological(bundle):
    s = bundle.risk_report["split"]
    gap = pd.Timedelta(days=risk.GAP_DAYS)
    assert pd.Timestamp(s["обучение"][1]) + gap < pd.Timestamp(s["проверка"][0])
    assert pd.Timestamp(s["проверка"][1]) + gap < pd.Timestamp(s["тест"][0])


def test_model_against_rules_on_test(bundle):
    """Модель не хуже лучшего правила с учётом разброса и заметно лучше правила по числу предупреждений."""
    t = table(bundle.risk_report["test"]).set_index("модель")
    head = t[t["итоговая"]].iloc[0]
    rules = t[t.index.str.startswith("Правило")]
    assert head["доля отказов в списке"] >= rules["доля отказов в списке"].max() - 0.03
    assert head["доля отказов в списке"] > t.loc["Правило по предупреждениям УЧПУ", "доля отказов в списке"] + 0.05
    assert head["ROC-AUC"] > 0.7


def test_test_metrics_recomputed(bundle):
    """Метрики отчёта пересчитываются из сохранённых прогнозов теста."""
    t = table(bundle.risk_report["test"])
    head = t[t["итоговая"]].iloc[0]
    tf = bundle.risk_test
    flagged = ev.in_list(tf["вероятность"], tf["snapshot_date"], share=ev.CAPACITY)
    cap = ev.list_metrics(tf["failure_30d"], flagged)["capture"]
    assert cap == pytest.approx(head["доля отказов в списке"], abs=0.003)
    assert roc_auc_score(tf["failure_30d"], tf["вероятность"]) == pytest.approx(head["ROC-AUC"], abs=1e-6)


def test_training_reproduces_shipped_models(demo, prep, bundle):
    """Повторное обучение на тех же данных даёт ту же модель и те же метрики теста."""
    rr, _, _, _ = pipeline.train_all(demo, prep, train_text=False)
    assert rr.chosen == bundle.risk_report["chosen"]
    new = rr.test[rr.test["итоговая"]].iloc[0]
    old = table(bundle.risk_report["test"])
    old = old[old["итоговая"]].iloc[0]
    assert new["доля отказов в списке"] == pytest.approx(old["доля отказов в списке"], abs=1e-9)
    assert new["ROC-AUC"] == pytest.approx(old["ROC-AUC"], abs=1e-9)


def test_plan(prep, bundle):
    snap = prep.panel.build([prep.plan_date], training=False)
    typical = planning.typical_values(snap, bundle.risk_model.columns)
    plan, _ = planning.make_plan(snap, bundle.risk_model, bundle.component_model, bundle.textnet.specialist, 15,
                                 typical)
    listed = plan[plan["в плане"]]
    assert len(listed) == 15
    assert listed["вероятность"].min() >= plan.loc[~plan["в плане"], "вероятность"].max()
    assert listed["вероятность"].between(0, 1).all()
    assert listed["узел"].notna().all() and (listed["что проверить"].str.len() > 0).all()


def test_effect_grows_with_capture(prep):
    stats = planning.order_statistics(prep.clean)
    low = planning.effect(stats, 0.2, 120, 18, 0.4)
    high = planning.effect(stats, 0.4, 120, 18, 0.4)
    assert high["предотвращено отказов в год"] == pytest.approx(2 * low["предотвращено отказов в год"])
    assert high["итог, руб в год"] > low["итог, руб в год"]
    assert low["затраты на осмотры, руб"] == pytest.approx(high["затраты на осмотры, руб"])


def test_in_list_rounding():
    """Доля 0,15 от 120 станков даёт ровно 18 станков и при записи доли с ошибкой округления."""
    score = np.arange(120, dtype=float)
    dates = ["a"] * 120
    assert ev.in_list(score, dates, share=0.15).sum() == 18
    assert ev.in_list(score, dates, share=np.arange(0.05, 0.51, 0.05)[2]).sum() == 18


def test_effect_range(prep, bundle):
    from planner import planning
    stats = planning.order_statistics(prep.clean)
    lo_f, hi_f = planning.wilson(stats["осмотр, найдено"], stats["осмотр, найдено"] + stats["осмотр, пропущено"])
    assert lo_f < stats["осмотр находит неисправность"] < hi_f
    lo_c, hi_c = planning.capture_interval(bundle.risk_test, 0.15, n=200)
    assert 0 < lo_c < hi_c < 1
    fleet, k = 120, 18
    lo, hi = planning.effect_range(stats, (lo_c, hi_c), (lo_f, hi_f), fleet, k)
    cap = 0.5 * (lo_c + hi_c)
    mid = planning.effect(stats, cap, fleet, k, stats["осмотр находит неисправность"])["итог, руб в год"]
    assert lo < mid < hi
