"""Признаки строятся только по прошлому: срез на дату t не меняется, если убрать все данные после t."""
import numpy as np
import pandas as pd
import pytest

from planner import features, pipeline
from planner.loading import Dataset

CUTS = ["2025-03-03", "2025-11-17", "2026-06-01"]


def truncate(tables, t):
    """Набор данных в том виде, в каком он был бы выгружен утром дня t."""
    t = pd.Timestamp(t)
    out = dict(tables)
    for name, col in [("production_daily", "work_date"), ("sensor_daily", "reading_date"), ("alarms", "alarm_ts"),
                      ("repair_requests", "created_at")]:
        out[name] = tables[name][tables[name][col] < t].reset_index(drop=True)
    o = tables["maintenance_orders"]
    o = o[o["opened_at"] < t].copy()
    o.loc[o["closed_at"] >= t, "closed_at"] = pd.NaT      # наряд ещё открыт
    out["maintenance_orders"] = o.reset_index(drop=True)
    m = tables["machines"].copy()
    m.loc[m["decommissioning_date"] > t, "decommissioning_date"] = pd.NaT
    out["machines"] = m
    return out


@pytest.mark.parametrize("cut", CUTS)
def test_no_future_data_in_features(demo, prep, cut):
    t = pd.Timestamp(cut)
    full = prep.panel.snapshot(t)
    past = pipeline.prepare(Dataset(truncate(demo.tables, t), "до среза", "тест")).panel.snapshot(t)
    cols = prep.panel.feature_names() + ["in_repair", "commissioned_30d"]
    a = full.set_index("machine_id")[cols]
    b = past.set_index("machine_id").reindex(a.index)[cols]
    for col in cols:
        if pd.api.types.is_numeric_dtype(a[col]) or pd.api.types.is_bool_dtype(a[col]):
            x, y = a[col].to_numpy(float), b[col].to_numpy(float)
            same = (np.isnan(x) & np.isnan(y)) | np.isclose(x, y, rtol=1e-9, atol=1e-9)
        else:
            same = (a[col].isna() & b[col].isna()) | (a[col].astype(str) == b[col].astype(str))
            same = same.to_numpy()
        assert same.all(), f"{col}: признак на {cut} зависит от данных после этой даты"


def test_target_definition(prep):
    """Цель: аварийный ремонт начался в [t, t + 30 дней)."""
    t = pd.Timestamp("2025-11-17")
    f = prep.panel.snapshot(t).set_index("machine_id")
    o = prep.clean.orders
    em = o[(o["kind"] == "emergency") & (o["started_at"] >= t) &
           (o["started_at"] < t + pd.Timedelta(days=features.HORIZON))]
    expected = set(em["machine_id"].astype(int))
    got = set(f.index[f["failure_30d"] == 1])
    assert got == expected


def test_open_repair_excludes_machine(prep):
    """Станок с незакрытым аварийным нарядом считается находящимся в ремонте и не попадает в план."""
    o = prep.clean.orders
    open_ = o[o["finished_at"].isna() & o["kind"].isin(["emergency", "overhaul"])]
    assert len(open_) >= 1
    t = prep.plan_date
    snap = prep.panel.snapshot(t).set_index("machine_id")
    for mid in open_["machine_id"].astype(int):
        assert snap.loc[mid, "in_repair"]
    admitted = prep.panel.build([t], training=False)
    assert not set(open_["machine_id"].astype(int)) & set(admitted["machine_id"])


def test_training_rows_have_known_target(prep):
    frame = pipeline.training_frame(prep)
    assert frame["target_known"].all()
    assert not frame["in_repair"].any()
    assert frame["snapshot_date"].max() + pd.Timedelta(days=features.HORIZON) <= prep.clean.data_end + pd.Timedelta(days=1)
