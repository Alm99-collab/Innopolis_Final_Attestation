"""Выгрузки: план в Excel и PDF, отчёт о качестве, шаблон данных."""
import io

import pandas as pd
from openpyxl import load_workbook

from planner import planning, reports


def make_plan(prep, bundle, k=12):
    snap = prep.panel.build([prep.plan_date], training=False)
    typical = planning.typical_values(snap, bundle.risk_model.columns)
    plan, _ = planning.make_plan(snap, bundle.risk_model, bundle.component_model, bundle.textnet.specialist, k,
                                 typical)
    listed = plan[plan["в плане"]].reset_index(drop=True)
    meta = {"organization": "Предприятие", "approver_title": "Главный механик", "approver_name": "И. И. Иванов",
            "date": prep.plan_date, "workshop": "все цеха", "data_end": prep.clean.data_end,
            "model_created": bundle.created, "fleet": len(snap), "expected_all": float(plan["вероятность"].sum()),
            "expected_list": float(listed["вероятность"].sum())}
    return listed, meta


def test_plan_xlsx(prep, bundle):
    listed, meta = make_plan(prep, bundle)
    wb = load_workbook(io.BytesIO(reports.plan_xlsx(listed, meta)))
    ws = wb.worksheets[0]
    text = " ".join(str(c.value) for row in ws.iter_rows() for c in row if c.value is not None)
    assert "УТВЕРЖДАЮ" in text and "ПЛАН" in text
    for inv in listed["inventory_no"]:
        assert str(inv) in text
    assert wb.properties.creator == "Предприятие"


def test_plan_pdf(prep, bundle):
    listed, meta = make_plan(prep, bundle)
    pdf = reports.plan_pdf(listed, meta)
    assert pdf[:5] == b"%PDF-" and len(pdf) > 5000


def test_quality_pdf(bundle):
    pdf = reports.quality_pdf(bundle, "Предприятие")
    assert pdf[:5] == b"%PDF-" and len(pdf) > 20000


def test_template_and_table_xlsx():
    wb = load_workbook(io.BytesIO(reports.template_xlsx()))
    assert len(wb.sheetnames) >= 10
    data = reports.table_xlsx({"Заявки": pd.DataFrame({"текст": ["стук"], "уверенность": [0.9]})})
    assert load_workbook(io.BytesIO(data)).sheetnames == ["Заявки"]
