"""Модель риска отказа станка в ближайшие 30 дней (классическое машинное обучение).

Порядок работы:
1. Срезы делятся по времени на обучение, проверку и тест (60/20/20 по датам) с разрывом 30 дней между
   частями, чтобы один и тот же отказ не попал в цель двух частей.
2. На обучении строятся модели-кандидаты и простые правила, на проверке выбирается модель по доле
   отказов в списке осмотра, при равенстве в пределах интервала берётся более простая.
3. Логистическая регрессия и градиентный бустинг обучаются с логарифмической функцией потерь и дают
   вероятности без перекалибровки; случайный лес калибруется по Платту на проверке. Тест открывается
   один раз для отчёта.
4. Для работы модель с теми же настройками переобучается на всех срезах с известной целью.
"""
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import evaluation as ev
from .features import FEATURE_BY_NAME, FEATURES

SEED = 42
GAP_DAYS = 30


def feature_lists(columns):
    cat = [f.name for f in FEATURES if f.kind == "cat" and f.name in columns]
    cnt = [f.name for f in FEATURES if f.kind == "count" and f.name in columns]
    cnt += [c for c in columns if c.startswith("alarms_c") and c.endswith("_30d")]
    num = [f.name for f in FEATURES if f.kind == "num" and f.name in columns]
    return num, cnt, cat


def make_pipeline(estimator, num, cnt, cat):
    parts = []
    if num:
        parts.append(("num", Pipeline([("fill", SimpleImputer(strategy="median", add_indicator=True)),
                                       ("scale", StandardScaler())]), num))
    if cnt:
        parts.append(("cnt", Pipeline([("fill", SimpleImputer(strategy="constant", fill_value=0.0)),
                                       ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                                       ("scale", StandardScaler())]), cnt))
    if cat:
        parts.append(("cat", Pipeline([("fill", SimpleImputer(strategy="constant", fill_value="не указано")),
                                       ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20))]), cat))
    return Pipeline([("prep", ColumnTransformer(parts)), ("model", clone(estimator))])


def candidates():
    return {
        "Логистическая регрессия": LogisticRegression(C=0.1, max_iter=5000),
        "Градиентный бустинг": HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_depth=3,
                                                              min_samples_leaf=40, l2_regularization=1.0,
                                                              random_state=SEED),
        "Случайный лес": RandomForestClassifier(n_estimators=400, min_samples_leaf=20, max_features="sqrt",
                                                n_jobs=1, random_state=SEED),
    }


SIMPLICITY = {"Логистическая регрессия": 0, "Градиентный бустинг": 1, "Случайный лес": 2}


def rules(frame):
    """Правила, которые ремонтная служба может применить без модели."""
    warn = frame["warning_alarms_30d"].fillna(0) + 0.001 * frame["alarms_30d"].fillna(0)
    vib = frame["vib_median_30d"].fillna(frame["vib_median_30d"].median())
    hours = frame["run_hours_since_pm"].fillna(frame["run_hours_since_pm"].median())
    open_ = frame["open_alarms_7d"].fillna(0) + 0.001 * frame["alarms_30d"].fillna(0)
    return {"Правило по сообщениям УЧПУ без наряда": open_.to_numpy(float),
            "Правило по предупреждениям УЧПУ": warn.to_numpy(float),
            "Правило по вибрации": vib.to_numpy(float),
            "Правило по наработке после ТО": hours.to_numpy(float)}


def split_dates(dates, val_share=0.2, test_share=0.2, gap_days=GAP_DAYS):
    d = np.sort(pd.to_datetime(pd.Series(dates).unique()))
    n = len(d)
    test_start = d[int(round(n * (1 - test_share)))]
    val_start = d[int(round(n * (1 - test_share - val_share)))]
    gap = np.timedelta64(gap_days, "D")
    train = d[d < val_start - gap]
    val = d[(d >= val_start) & (d < test_start - gap)]
    test = d[d >= test_start]
    return train, val, test


def _pct(x):
    return f"{100 * x:.1f}".replace(".", ",") + "\u00a0%"


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


class Platt:
    """Калибровка Платта: логистическая регрессия на логите оценки модели (два параметра, без ступенек)."""

    def fit(self, s, y):
        self.lr = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(s), np.asarray(y, int))
        return self

    def predict(self, s):
        return self.lr.predict_proba(_logit(s))[:, 1]


NEEDS_CALIBRATION = {"Случайный лес"}   # вероятности леса сжаты к середине, их нужно калибровать


class CalibratedModel(BaseEstimator, ClassifierMixin):
    """Модель и (при необходимости) калибровка вероятностей, обученная на другой части данных."""

    def __init__(self, pipeline=None, calibrator=None, columns=None, name=""):
        self.pipeline = pipeline
        self.calibrator = calibrator
        self.columns = columns
        self.name = name

    def raw_score(self, X):
        return self.pipeline.predict_proba(X[self.columns])[:, 1]

    def predict_proba(self, X):
        s = self.raw_score(X)
        p = self.calibrator.predict(s) if self.calibrator is not None else s
        p = np.clip(p, 0.001, 0.999)
        return np.column_stack([1 - p, p])


@dataclass
class RiskResult:
    model: CalibratedModel            # модель для работы (все данные)
    eval_model: CalibratedModel       # модель, проверенная на тесте
    columns: list
    split: dict
    validation: pd.DataFrame
    test: pd.DataFrame
    test_scores: dict
    test_frame: pd.DataFrame
    bootstrap_rows: list
    calibration: pd.DataFrame
    by_date: pd.DataFrame
    capture_curve: pd.DataFrame
    importance: pd.DataFrame
    chosen: str
    notes: list = field(default_factory=list)
    best_rule: str = ""


def _fit(name, est, frame, columns):
    num, cnt, cat = feature_lists(columns)
    pipe = make_pipeline(est, num, cnt, cat)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(frame[columns], frame["failure_30d"].astype(int))
    return pipe


def permutation_importance_auc(model, frame, columns, groups, n_repeats=10, seed=SEED):
    """Падение доли отказов в списке и ROC-AUC при перемешивании группы признаков."""
    rng = np.random.default_rng(seed)
    y = frame["failure_30d"].to_numpy(float)
    base_p = model.predict_proba(frame)[:, 1]
    base_auc = ev.roc_auc_score(y, base_p)
    rows = []
    for g, cols in groups.items():
        cols = [c for c in cols if c in columns]
        if not cols:
            continue
        drops = []
        for _ in range(n_repeats):
            X = frame.copy()
            idx = rng.permutation(len(X))
            for c in cols:
                X[c] = X[c].to_numpy()[idx]
            drops.append(base_auc - ev.roc_auc_score(y, model.predict_proba(X)[:, 1]))
        rows.append({"признаки": g, "падение ROC-AUC": float(np.mean(drops)), "разброс": float(np.std(drops))})
    return pd.DataFrame(rows).sort_values("падение ROC-AUC", ascending=False).reset_index(drop=True)


def feature_groups(columns):
    groups = {}
    for c in columns:
        f = FEATURE_BY_NAME.get(c)
        if f is not None:
            key = f.title
        elif c.startswith("alarms_c"):
            key = "сообщения УЧПУ по узлам"
        else:
            key = c
        groups.setdefault(key, []).append(c)
    return groups


def train(frame, columns=None, share=ev.CAPACITY, n_boot=500, progress=None):
    """Полный цикл: деление, кандидаты, выбор, калибровка, тест, итоговая модель."""
    say = progress or (lambda *_: None)
    frame = frame.sort_values(["snapshot_date", "machine_id"]).reset_index(drop=True)
    if columns is None:
        num, cnt, cat = feature_lists(frame.columns)
        columns = num + cnt + cat
    tr_d, va_d, te_d = split_dates(frame["snapshot_date"])
    tr = frame[frame["snapshot_date"].isin(tr_d)]
    va = frame[frame["snapshot_date"].isin(va_d)]
    te = frame[frame["snapshot_date"].isin(te_d)]
    notes = []
    if tr["failure_30d"].sum() < 30 or va["failure_30d"].sum() < 10 or te["failure_30d"].sum() < 10:
        raise ValueError("Мало аварийных ремонтов. Для обучения и проверки нужно не меньше 50 отказов, "
                         "распределённых по периоду данных")

    say("Обучение моделей-кандидатов")
    fitted = {name: _fit(name, est, tr, columns) for name, est in candidates().items()}
    val_scores = {name: m.predict_proba(va[columns])[:, 1] for name, m in fitted.items()}
    val_scores.update(rules(va))
    val_rows = []
    for name, s in val_scores.items():
        r = {"модель": name}
        r.update(ev.score_table(va["failure_30d"], s, va["snapshot_date"], share, prob=not name.startswith("Правило")))
        val_rows.append(r)
    validation = pd.DataFrame(val_rows).sort_values("доля отказов в списке", ascending=False).reset_index(drop=True)

    say("Выбор модели на проверочной части")
    model_names = [n for n in fitted]
    boot_rows, boot = ev.bootstrap(va["failure_30d"], {n: val_scores[n] for n in model_names}, va["snapshot_date"],
                                   va["machine_id"], share, n=200)
    best = max(model_names, key=lambda n: np.mean(boot[n]["cap"]) + 0.5 * np.mean(boot[n]["ap"]))
    chosen = best
    for n in sorted(model_names, key=lambda n: SIMPLICITY[n]):
        if n == best:
            break
        diff = np.array(boot[n]["cap"]) - np.array(boot[best]["cap"])
        if np.percentile(diff, 97.5) >= 0 and np.mean(diff) > -0.02:
            chosen = n
            vcap = validation.set_index("модель")["доля отказов в списке"]
            gap = 100 * (vcap[best] - vcap[n])
            how = (f"уступает модели «{best}» на {gap:.1f} пункта доли отказов в плане".replace(".", ",")
                   if gap > 0 else f"не уступает модели «{best}» по доле отказов в плане")
            notes.append(f"Выбрана более простая модель «{n}». На проверочной части она {how}, различие лежит "
                         f"внутри 95-процентного бутстреп-интервала по станкам.")
            break

    say("Калибровка вероятностей")
    calib = Platt().fit(val_scores[chosen], va["failure_30d"]) if chosen in NEEDS_CALIBRATION else None
    eval_model = CalibratedModel(fitted[chosen], calib, list(columns), chosen)
    if calib is None:
        notes.append(f"Вероятности модели «{chosen}» не перекалибровываются. Модель обучена с логарифмической "
                     f"функцией потерь, а доля строк с отказом на проверочной части {_pct(va['failure_30d'].mean())} "
                     f"против {_pct(tr['failure_30d'].mean())} на обучающей, поэтому подгонка под проверочный период "
                     f"исказила бы вероятности.")

    say("Проверка на тестовой части")
    test_scores = {chosen: eval_model.predict_proba(te)[:, 1]}
    for name, m in fitted.items():
        if name != chosen:
            test_scores[name] = m.predict_proba(te[columns])[:, 1]
    test_scores.update(rules(te))
    rows = []
    for name, s in test_scores.items():
        r = {"модель": name}
        r.update(ev.score_table(te["failure_30d"], s, te["snapshot_date"], share,
                                prob=not name.startswith("Правило")))
        rows.append(r)
    test = pd.DataFrame(rows)
    test["итоговая"] = test["модель"] == chosen
    test = test.sort_values("доля отказов в списке", ascending=False).reset_index(drop=True)
    b_rows, _ = ev.bootstrap(te["failure_30d"], test_scores, te["snapshot_date"], te["machine_id"], share,
                             n=n_boot, reference=chosen)
    calib = ev.calibration_table(te["failure_30d"], test_scores[chosen])
    bydate = ev.by_date(te["failure_30d"], test_scores[chosen], te["snapshot_date"], share)
    curve = ev.capture_curve(te["failure_30d"], test_scores[chosen], te["snapshot_date"])
    rule_names = [n for n in val_scores if n.startswith("Правило")]
    best_rule = validation[validation["модель"].isin(rule_names)].iloc[0]["модель"]
    rule_curve = ev.capture_curve(te["failure_30d"], test_scores[best_rule], te["snapshot_date"])
    curves = pd.concat([curve.assign(способ=f"модель «{chosen}»"), rule_curve.assign(способ=best_rule)],
                       ignore_index=True)
    importance = permutation_importance_auc(eval_model, te, columns, feature_groups(columns))

    say("Итоговая модель на всех данных")
    full = pd.concat([tr, va, te])
    calib_full = None
    if chosen in NEEDS_CALIBRATION:
        # калибровка итоговой модели: вероятности для проверки и теста получаем моделью, обученной без них
        late = pd.concat([va, te])
        early_model = _fit(chosen, candidates()[chosen], tr, columns)
        calib_full = Platt().fit(early_model.predict_proba(late[columns])[:, 1], late["failure_30d"])
    final_pipe = _fit(chosen, candidates()[chosen], full, columns)
    final = CalibratedModel(final_pipe, calib_full, list(columns), chosen)

    split = {"обучение": (str(pd.Timestamp(tr_d[0]).date()), str(pd.Timestamp(tr_d[-1]).date()), len(tr),
                          int(tr["failure_30d"].sum())),
             "проверка": (str(pd.Timestamp(va_d[0]).date()), str(pd.Timestamp(va_d[-1]).date()), len(va),
                          int(va["failure_30d"].sum())),
             "тест": (str(pd.Timestamp(te_d[0]).date()), str(pd.Timestamp(te_d[-1]).date()), len(te),
                      int(te["failure_30d"].sum()))}
    tf = te[["machine_id", "inventory_no", "snapshot_date", "failure_30d", "failure_component"]].copy()
    tf["вероятность"] = test_scores[chosen]
    tf["правило"] = test_scores[best_rule]
    return RiskResult(model=final, eval_model=eval_model, columns=list(columns), split=split, validation=validation,
                      test=test, test_scores=test_scores, test_frame=tf, bootstrap_rows=b_rows, calibration=calib,
                      by_date=bydate, capture_curve=curves, importance=importance, chosen=chosen, notes=notes,
                      best_rule=best_rule)
