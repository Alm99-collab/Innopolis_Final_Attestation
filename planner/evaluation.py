"""Метрики качества для управленческой задачи «осмотреть K станков из парка».

Главная метрика: доля будущих отказов, которые попали в список осмотра заданной ёмкости
(по каждой дате плана отдельно). Дополнительно ROC-AUC, PR-AUC, оценка Брайера, точность списка.
Строки одного станка зависимы, поэтому интервалы считаются бутстрепом по станкам.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

CAPACITY = 0.15   # доля станков в списке осмотра по умолчанию


def in_list(score, dates, share=CAPACITY, k=None):
    """Отметка «в списке осмотра»: верхние share (или k) станков на каждую дату."""
    d = pd.DataFrame({"s": np.asarray(score, float), "d": np.asarray(dates)})
    d["s"] = d["s"].fillna(-np.inf)
    rank = d.groupby("d")["s"].rank(ascending=False, method="first")
    size = d.groupby("d")["s"].transform("size")
    # поправка 1e-9 убирает ошибку округления: 0,15000000000000002 · 120 не должно давать 19 станков
    limit = np.minimum(k, size) if k is not None else np.ceil(share * size - 1e-9)
    return (rank <= limit).to_numpy()


def list_metrics(y, flagged, w=None):
    y = np.asarray(y, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    caught = np.sum(w * y * flagged)
    total = np.sum(w * y)
    listed = np.sum(w * flagged)
    return {"capture": caught / total if total else np.nan, "precision": caught / listed if listed else np.nan}


def score_table(y, score, dates, share=CAPACITY, prob=True):
    y = np.asarray(y, float)
    s = np.asarray(score, float)
    flagged = in_list(s, dates, share)
    lm = list_metrics(y, flagged)
    base = y.mean()
    return {
        "ROC-AUC": roc_auc_score(y, s),
        "PR-AUC": average_precision_score(y, s),
        "доля отказов в списке": lm["capture"],
        "точность списка": lm["precision"],
        "подъём к случайному выбору": lm["capture"] / share if share else np.nan,
        "Брайер": brier_score_loss(y, np.clip(s, 0, 1)) if prob else np.nan,
        "доля отказов в части": base,
    }


def bootstrap(y, scores, dates, machines, share=CAPACITY, n=1000, seed=42, reference=None):
    """Бутстреп по станкам: веса станков из полиномиального распределения, список осмотра на каждую дату
    остаётся тем же, что увидел бы планировщик. Возвращает интервалы метрик и разницы с reference."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    machines = np.asarray(machines)
    uniq, inv = np.unique(machines, return_inverse=True)
    flags = {k: in_list(s, dates, share) for k, s in scores.items()}
    out = {k: {"auc": [], "cap": [], "ap": []} for k in scores}
    for _ in range(n):
        w_m = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)))
        w = w_m[inv].astype(float)
        keep = w > 0
        for k, s in scores.items():
            s_arr = np.asarray(s, float)
            out[k]["auc"].append(roc_auc_score(y[keep], s_arr[keep], sample_weight=w[keep]))
            out[k]["ap"].append(average_precision_score(y[keep], s_arr[keep], sample_weight=w[keep]))
            out[k]["cap"].append(list_metrics(y, flags[k], w)["capture"])
    rows = []
    for k in scores:
        r = {"модель": k}
        for m, title in [("auc", "ROC-AUC"), ("ap", "PR-AUC"), ("cap", "доля отказов в списке")]:
            arr = np.array(out[k][m])
            r[f"{title}, 95% интервал"] = (np.percentile(arr, 2.5), np.percentile(arr, 97.5))
            if reference is not None and k != reference:
                diff = arr - np.array(out[reference][m])
                r[f"{title}, разница с «{reference}»"] = (diff.mean(), np.percentile(diff, 2.5),
                                                         np.percentile(diff, 97.5))
        rows.append(r)
    return rows, out


def calibration_table(y, p, bins=5):
    d = pd.DataFrame({"p": np.asarray(p, float), "y": np.asarray(y, float)})
    d["группа"] = pd.qcut(d["p"].rank(method="first"), bins, labels=[f"{i + 1}" for i in range(bins)])
    t = d.groupby("группа", observed=True).agg(строк=("y", "size"), прогноз=("p", "mean"), факт=("y", "mean"))
    return t.reset_index()


def gains(y, score):
    order = np.argsort(-np.asarray(score, float), kind="stable")
    yy = np.asarray(y, float)[order]
    x = np.arange(len(yy) + 1) / len(yy)
    g = np.r_[0, np.cumsum(yy)] / max(yy.sum(), 1)
    return x, g


def capture_curve(y, score, dates, shares=np.round(np.arange(0.05, 0.51, 0.05), 2)):
    rows = []
    for sh in shares:
        fl = in_list(score, dates, sh)
        lm = list_metrics(y, fl)
        rows.append({"доля станков в списке": sh, "доля отказов в списке": lm["capture"],
                     "точность списка": lm["precision"]})
    return pd.DataFrame(rows)


def by_date(y, score, dates, share=CAPACITY):
    d = pd.DataFrame({"y": np.asarray(y, float), "s": np.asarray(score, float), "d": np.asarray(dates)})
    d["list"] = in_list(d["s"], d["d"], share)
    g = d.groupby("d").apply(lambda x: pd.Series({
        "станков": len(x), "отказов": x["y"].sum(), "отказов в списке": (x["y"] * x["list"]).sum(),
        "ожидалось отказов": x["s"].sum()}), include_groups=False)
    g["доля отказов в списке"] = g["отказов в списке"] / g["отказов"].replace(0, np.nan)
    return g.reset_index().rename(columns={"d": "дата плана"})
