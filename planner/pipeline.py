"""Сквозной расчёт: набор данных -> очистка -> признаки -> модели -> комплект моделей."""
from dataclasses import dataclass

import pandas as pd

from . import cleaning, features, planning, registry, risk, textnet

SNAPSHOT_FREQ = "W-MON"   # срезы для обучения по понедельникам


@dataclass
class Prepared:
    clean: cleaning.Clean
    panel: features.DailyPanel

    @property
    def plan_date(self):
        return self.panel.plan_date()


def prepare(dataset):
    c = cleaning.clean(dataset.tables)
    return Prepared(c, features.DailyPanel(c))


def training_frame(prep, freq=SNAPSHOT_FREQ):
    return prep.panel.build(prep.panel.training_dates(freq), training=True)


def train_all(dataset, prep=None, train_text=True, progress=None, n_boot=500):
    say = progress or (lambda *_: None)
    prep = prep or prepare(dataset)
    say("Расчёт признаков по срезам")
    frame = training_frame(prep)
    say(f"Срезов {frame['snapshot_date'].nunique()}, строк {len(frame)}, отказов {int(frame['failure_30d'].sum())}")
    rr = risk.train(frame, progress=say, n_boot=n_boot)
    say("Модель узла для проверки")
    te_dates = pd.to_datetime(rr.test_frame["snapshot_date"].unique())
    before = frame[frame["snapshot_date"] < te_dates.min() - pd.Timedelta(days=risk.GAP_DAYS)]
    test = frame[frame["snapshot_date"].isin(te_dates)]
    _, comp_report = planning.evaluate_components(before, test)
    comp_model = planning.ComponentModel().fit(frame)
    stats = planning.order_statistics(prep.clean)
    tr = None
    if train_text:
        if textnet.torch_available():
            say("Обучение нейронной сети для заявок")
            tr = textnet.train(prep.clean, progress=say)
        else:
            say("PyTorch не установлен, поэтому нейронная сеть не переобучается и остаётся прежней")
    extra = {"component_report": comp_report, "order_stats": stats, "freq": SNAPSHOT_FREQ,
             "horizon": features.HORIZON, "rows": len(frame), "failures": int(frame["failure_30d"].sum())}
    return rr, tr, comp_model, extra


def train_and_save(dataset, folder, train_text=True, progress=None, n_boot=500):
    prep = prepare(dataset)
    rr, tr, comp, extra = train_all(dataset, prep, train_text, progress, n_boot)
    period = (prep.clean.data_start, prep.clean.data_end)
    registry.save(folder, rr, tr, dataset, period, extra=extra, component_model=comp)
    return registry.load(folder)
