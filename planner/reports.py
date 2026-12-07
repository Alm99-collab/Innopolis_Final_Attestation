"""Выгрузки: план осмотров (Excel, PDF), отчёт о качестве моделей (PDF), шаблон данных (Excel)."""
import io
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from openpyxl import Workbook  # noqa: E402
from openpyxl.styles import Alignment, Border, Font, Side  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER, TA_RIGHT  # noqa: E402
from reportlab.lib.pagesizes import A4, landscape  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import mm  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle  # noqa: E402

from . import __version__, paths, schema  # noqa: E402

NBSP = "\u00a0"
APP = "Прогноз отказов станков с ЧПУ"
FONT_DIR = paths.ROOT / "static" / "fonts"

# ---------------------------------------------------------------------------------------------
# шрифты

_fonts_ready = False


def _fonts():
    global _fonts_ready
    if _fonts_ready:
        return
    pdfmetrics.registerFont(TTFont("PTSans", str(FONT_DIR / "PTSans-Regular.ttf")))
    pdfmetrics.registerFont(TTFont("PTSans-Bold", str(FONT_DIR / "PTSans-Bold.ttf")))
    pdfmetrics.registerFont(TTFont("PTSans-Italic", str(FONT_DIR / "PTSans-Italic.ttf")))
    pdfmetrics.registerFontFamily("PTSans", normal="PTSans", bold="PTSans-Bold", italic="PTSans-Italic",
                                  boldItalic="PTSans-Bold")
    for f in ("PTSans-Regular.ttf", "PTSans-Bold.ttf", "PTSans-Italic.ttf"):
        font_manager.fontManager.addfont(str(FONT_DIR / f))
    _fonts_ready = True


def _d(x):
    return pd.Timestamp(x).strftime("%d.%m.%Y") if x is not None and not pd.isna(x) else ""


def _num(x, digits=0):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "—"
    return f"{x:,.{digits}f}".replace(",", NBSP).replace(".", ",")


def _pct(x, digits=0):
    return "—" if x is None or pd.isna(x) else f"{_num(100 * x, digits)}{NBSP}%"


def _period(meta):
    start = pd.Timestamp(meta["date"])
    return start, start + pd.Timedelta(days=29)


# ---------------------------------------------------------------------------------------------
# план осмотров

PLAN_COLUMNS = [
    ("№", "ранг", 5), ("Инв. номер", "inventory_no", 11), ("Модель", "model_code", 13), ("Цех", "workshop_name", 15),
    ("Кат.", "criticality", 5), ("Вероятность отказа за 30 дней", "вероятность", 11),
    ("Главные сигналы", "сигналы", 28), ("Узел для проверки", "узел", 19), ("Что проверить", "что проверить", 34),
    ("Исполнитель", "исполнитель", 12), ("Дата осмотра", None, 11), ("Результат осмотра", None, 24),
    ("Подпись", None, 10),
]


def _plan_texts(meta):
    start, end = _period(meta)
    head = f"внеочередных осмотров оборудования на период с {_d(start)} по {_d(end)}"
    ws = meta.get("workshop") or "все цеха"
    where = "План по всем цехам." if ws == "все цеха" else f"План по подразделению «{ws}»."
    basis = (f"{where} Основание плана — прогноз вероятности аварийного ремонта по данным "
             f"по {_d(meta['data_end'])}, модели от {_d(str(meta['model_created'])[:10])}.")
    if meta.get("stale"):
        basis += " " + meta["stale"]
    total = (f"Станков в расчёте {meta['fleet']}, в плане {meta['listed']}. Ожидаемое число станков с аварийным "
             f"ремонтом за период {_num(meta['expected_all'], 1)}, из них в плане {_num(meta['expected_list'], 1)}.")
    return head, basis, total


def plan_xlsx(listed, meta):
    """План осмотров в Excel: шапка с грифом утверждения, таблица с графами для отметок, итоговая строка."""
    meta = dict(meta, listed=len(listed))
    head, basis, total = _plan_texts(meta)
    wb = Workbook()
    ws = wb.active
    ws.title = "План осмотров"
    n = len(PLAN_COLUMNS)
    last = get_column_letter(n)
    f_norm = Font(name="Times New Roman", size=11)
    f_bold = Font(name="Times New Roman", size=11, bold=True)
    f_cell = Font(name="Times New Roman", size=10)
    f_head = Font(name="Times New Roman", size=10, bold=True)
    thin = Side(style="thin", color="000000")
    box = Border(left=thin, right=thin, top=thin, bottom=thin)
    wrap = Alignment(wrap_text=True, vertical="top")

    def put(cell, value, font=f_norm, align=None):
        ws[cell] = value
        ws[cell].font = font
        if align:
            ws[cell].alignment = align

    put("A1", meta.get("organization", ""), f_bold)
    ws.merge_cells("A1:G1")
    right = get_column_letter(n - 3)
    for row, text, font in [(1, "УТВЕРЖДАЮ", f_bold), (2, meta.get("approver_title", ""), f_norm),
                            (3, "________________ " + (meta.get("approver_name") or "________________"), f_norm),
                            (4, "«___» ________________ 20___ г.", f_norm)]:
        put(f"{right}{row}", text, font)
        ws.merge_cells(f"{right}{row}:{last}{row}")
    put("A6", "ПЛАН", Font(name="Times New Roman", size=13, bold=True), Alignment(horizontal="center"))
    ws.merge_cells(f"A6:{last}6")
    put("A7", head, f_bold, Alignment(horizontal="center"))
    ws.merge_cells(f"A7:{last}7")
    put("A8", basis, f_norm, Alignment(wrap_text=True, vertical="top"))
    ws.merge_cells(f"A8:{last}8")
    ws.row_dimensions[8].height = 58 if meta.get("stale") else 30

    hr = 10
    for j, (title, _, width) in enumerate(PLAN_COLUMNS, start=1):
        c = ws.cell(row=hr, column=j, value=title)
        c.font, c.border = f_head, box
        c.alignment = Alignment(wrap_text=True, horizontal="center", vertical="center")
        ws.column_dimensions[get_column_letter(j)].width = width
    ws.row_dimensions[hr].height = 42
    r = hr
    for _, row in listed.iterrows():
        r += 1
        for j, (_, col, _) in enumerate(PLAN_COLUMNS, start=1):
            v = row[col] if col else None
            if isinstance(v, (np.integer,)):
                v = int(v)
            elif isinstance(v, (np.floating,)):
                v = float(v)
            c = ws.cell(row=r, column=j, value=v)
            c.font, c.border, c.alignment = f_cell, box, wrap
            if col == "вероятность":
                c.number_format = "0%"
                c.alignment = Alignment(horizontal="center", vertical="top")
            if col in ("ранг", "criticality"):
                c.alignment = Alignment(horizontal="center", vertical="top")
    r += 2
    put(f"A{r}", total, f_norm, Alignment(wrap_text=True, vertical="top"))
    ws.merge_cells(f"A{r}:{last}{r}")
    ws.row_dimensions[r].height = 30
    r += 2
    put(f"A{r}", "Составил", f_norm)
    put(f"C{r}", "________________", f_norm)
    put(f"F{r}", "________________", f_norm)
    put(f"I{r}", "________________", f_norm)
    for col, text in (("C", "(должность)"), ("F", "(подпись)"), ("I", "(фамилия, инициалы)")):
        put(f"{col}{r + 1}", text, Font(name="Times New Roman", size=8))

    ws.freeze_panes = ws[f"A{hr + 1}"]
    ws.print_title_rows = f"{hr}:{hr}"
    ws.page_setup.orientation = "landscape"
    ws.page_setup.paperSize = ws.PAPERSIZE_A4
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_margins.left = ws.page_margins.right = 0.5
    ws.page_margins.top = ws.page_margins.bottom = 0.6
    ws.oddFooter.center.text = "Страница &P из &N"

    notes = wb.create_sheet("Пояснения")
    lines = [
        ("Графа", "Содержание"),
        ("Вероятность отказа за 30 дней", "Оценка вероятности аварийного ремонта станка в течение 30 дней с даты плана."),
        ("Главные сигналы", "Признаки, которые сильнее всего повысили вероятность по сравнению с типичным станком парка."),
        ("Узел для проверки", "Узел, отказ которого наиболее вероятен по сообщениям УЧПУ и данным мониторинга."),
        ("Что проверить", "Рекомендуемый объём осмотра для указанного узла."),
        ("Исполнитель", "Специалист ремонтной службы по справочнику узлов."),
        ("Дата осмотра, результат, подпись", "Заполняются исполнителем после осмотра."),
    ]
    for i, (a, b) in enumerate(lines, start=1):
        notes.cell(row=i, column=1, value=a).font = f_bold if i == 1 else f_cell
        notes.cell(row=i, column=2, value=b).font = f_bold if i == 1 else f_cell
        notes.cell(row=i, column=2).alignment = Alignment(wrap_text=True, vertical="top")
        notes.cell(row=i, column=1).alignment = Alignment(wrap_text=True, vertical="top")
    notes.column_dimensions["A"].width = 32
    notes.column_dimensions["B"].width = 90

    wb.properties.creator = meta.get("organization") or APP
    wb.properties.lastModifiedBy = meta.get("organization") or APP
    wb.properties.title = "План осмотров"
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _styles():
    _fonts()
    base = ParagraphStyle("base", fontName="PTSans", fontSize=9, leading=11)
    return {
        "base": base,
        "cell": ParagraphStyle("cell", parent=base, fontSize=8, leading=9.6),
        "head": ParagraphStyle("head", parent=base, fontName="PTSans-Bold", fontSize=8, leading=9.6,
                               alignment=TA_CENTER),
        "title": ParagraphStyle("title", parent=base, fontName="PTSans-Bold", fontSize=13, leading=16,
                                alignment=TA_CENTER),
        "sub": ParagraphStyle("sub", parent=base, fontName="PTSans-Bold", fontSize=10, leading=13, alignment=TA_CENTER),
        "right": ParagraphStyle("right", parent=base, fontSize=10, leading=13),
        "h2": ParagraphStyle("h2", parent=base, fontName="PTSans-Bold", fontSize=11, leading=14, spaceBefore=8,
                             spaceAfter=4),
        "small": ParagraphStyle("small", parent=base, fontSize=7.5, leading=9),
        "rnum": ParagraphStyle("rnum", parent=base, fontSize=8, leading=9.6, alignment=TA_RIGHT),
    }


def _esc(s):
    return (str(s) if s is not None and not (isinstance(s, float) and math.isnan(s)) else "").replace(
        "&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _footer(text):
    def draw(canvas, doc):
        canvas.saveState()
        canvas.setFont("PTSans", 7.5)
        w, _ = doc.pagesize
        canvas.drawString(doc.leftMargin, 8 * mm, text)
        canvas.drawRightString(w - doc.rightMargin, 8 * mm, f"Страница {doc.page}")
        canvas.restoreState()
    return draw


def plan_pdf(listed, meta):
    """План осмотров в PDF (A4, альбомная ориентация)."""
    meta = dict(meta, listed=len(listed))
    head, basis, total = _plan_texts(meta)
    st = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=landscape(A4), leftMargin=12 * mm, rightMargin=12 * mm,
                            topMargin=12 * mm, bottomMargin=14 * mm, title="План осмотров",
                            author=meta.get("organization") or APP, creator=APP, subject=head)
    story = []
    approve = Table([
        [Paragraph(_esc(meta.get("organization", "")), ParagraphStyle("o", parent=st["right"], fontName="PTSans-Bold")),
         Paragraph("<b>УТВЕРЖДАЮ</b><br/>" + _esc(meta.get("approver_title", "")) + "<br/><br/>________________ " +
                   _esc(meta.get("approver_name") or "________________") + "<br/>«___» ________________ 20___ г.",
                   st["right"])]], colWidths=[150 * mm, 110 * mm])
    approve.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    story += [approve, Spacer(1, 6 * mm), Paragraph("ПЛАН", st["title"]), Paragraph(_esc(head), st["sub"]),
              Spacer(1, 3 * mm), Paragraph(_esc(basis), st["base"]), Spacer(1, 3 * mm)]
    widths = [7, 15, 18, 22, 8, 15, 38, 26, 44, 17, 15, 30, 0]
    widths[-1] = 273 - sum(widths[:-1])
    rows = [[Paragraph(_esc(t), st["head"]) for t, _, _ in PLAN_COLUMNS]]
    for _, r in listed.iterrows():
        cells = []
        for _, col, _ in PLAN_COLUMNS:
            if col is None:
                cells.append("")
            elif col == "вероятность":
                cells.append(Paragraph(_pct(r[col]), st["rnum"]))
            else:
                cells.append(Paragraph(_esc(r[col]), st["cell"]))
        rows.append(cells)
    t = Table(rows, colWidths=[w * mm for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("VALIGN", (0, 0), (-1, 0), "MIDDLE"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 2.5), ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
                           ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    story += [t, Spacer(1, 4 * mm), Paragraph(_esc(total), st["base"]), Spacer(1, 8 * mm)]
    sign = Table([["Составил", "________________", "________________", "________________"],
                  ["", "(должность)", "(подпись)", "(фамилия, инициалы)"]],
                 colWidths=[25 * mm, 50 * mm, 50 * mm, 60 * mm])
    sign.setStyle(TableStyle([("FONT", (0, 0), (-1, 0), "PTSans", 9), ("FONT", (0, 1), (-1, 1), "PTSans", 7),
                              ("ALIGN", (1, 1), (-1, 1), "CENTER"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    story.append(KeepTogether([sign]))
    doc.build(story, onFirstPage=_footer(f"{APP}, версия {__version__}"),
              onLaterPages=_footer(f"{APP}, версия {__version__}"))
    return buf.getvalue()


# ---------------------------------------------------------------------------------------------
# отчёт о качестве моделей

def _mpl():
    _fonts()
    plt.rcParams.update({
        "font.family": "PT Sans", "font.size": 8, "axes.linewidth": 0.6, "axes.edgecolor": "#000000",
        "xtick.direction": "in", "ytick.direction": "in", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.top": True, "ytick.right": True, "legend.frameon": True, "legend.edgecolor": "#000000",
        "legend.fancybox": False, "legend.framealpha": 1.0, "axes.grid": False, "savefig.dpi": 200,
    })


def _comma(digits=0, percent=False):
    def f(x, _):
        v = 100 * x if percent else x
        return f"{v:.{digits}f}".replace(".", ",")
    return FuncFormatter(f)


def _png(fig, width_mm, height_mm):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    buf.seek(0)
    return Image(buf, width=width_mm * mm, height=height_mm * mm)


def _fig_capture(curves, share):
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    styles = ["-", "--"]
    for i, (name, g) in enumerate(curves.groupby("способ", sort=False)):
        ax.plot(g["доля станков в списке"], g["доля отказов в списке"], styles[i % 2], color="black", lw=1.1,
                marker="o" if i == 0 else "s", ms=3, label=name)
    x = np.linspace(0, 0.5, 11)
    ax.plot(x, x, ":", color="black", lw=1.0, label="случайный выбор")
    ax.axvline(share, color="#808080", lw=0.6)
    ax.set_xlim(0, 0.52)
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_formatter(_comma(0, True))
    ax.yaxis.set_major_formatter(_comma(0, True))
    ax.set_xlabel("Доля парка в плане, %")
    ax.set_ylabel("Доля отказов, попавших в план, %")
    ax.legend(loc="lower right", fontsize=7)
    return fig


def _fig_calibration(cal):
    fig, ax = plt.subplots(figsize=(3.0, 2.4))
    ax.plot([0, 1], [0, 1], ":", color="black", lw=1.0)
    ax.plot(cal["прогноз"], cal["факт"], "o-", color="black", ms=3.5, lw=1.0)
    hi = max(0.6, float(np.nanmax([cal["прогноз"].max(), cal["факт"].max()])) + 0.05)
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.xaxis.set_major_formatter(_comma(1))
    ax.yaxis.set_major_formatter(_comma(1))
    ax.set_xlabel("Средняя вероятность в группе")
    ax.set_ylabel("Доля отказов в группе")
    return fig


def _fig_importance(imp, top=10):
    d = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    ax.barh(d["признаки"], d["падение ROC-AUC"], xerr=d["разброс"], color="#808080", edgecolor="black", lw=0.5,
            error_kw={"elinewidth": 0.6, "capsize": 2})
    ax.xaxis.set_major_formatter(_comma(2))
    ax.set_xlabel("Снижение ROC-AUC при перемешивании группы признаков")
    ax.tick_params(axis="y", which="both", right=False, length=0)
    return fig


def _table(df, st, widths, num_cols=(), digits=None):
    digits = digits or {}
    rows = [[Paragraph(_esc(c), st["head"]) for c in df.columns]]
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            if c in num_cols:
                d = digits.get(c, 3)
                if pd.isna(v):
                    txt = "—"
                elif d == "%":
                    txt = _pct(float(v), 1)
                else:
                    txt = _num(float(v), d)
                cells.append(Paragraph(txt, st["rnum"]))
            else:
                cells.append(Paragraph(_esc(v), st["cell"]))
        rows.append(cells)
    t = Table(rows, colWidths=[w * mm for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
                           ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                           ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 2.5)]))
    return t


def quality_pdf(bundle, organization=""):
    """Отчёт о качестве моделей на тестовом периоде."""
    _mpl()
    st = _styles()
    rep, tr = bundle.risk_report, bundle.text_report
    meta = bundle.meta
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=20 * mm, rightMargin=15 * mm, topMargin=15 * mm,
                            bottomMargin=16 * mm, title="Отчёт о качестве моделей", author=organization or APP,
                            creator=APP)
    s = []
    s.append(Paragraph("Отчёт о качестве моделей", st["title"]))
    s.append(Paragraph(_esc(f"{meta.get('dataset', '')}, данные с {_d(meta['data_period'][0])} по "
                            f"{_d(meta['data_period'][1])}, модели от {_d(meta['created'][:10])}"), st["sub"]))
    s.append(Spacer(1, 4 * mm))

    s.append(Paragraph("1. Деление данных по времени", st["h2"]))
    split = pd.DataFrame([{"часть": k, "первая дата": _d(v[0]), "последняя дата": _d(v[1]), "строк": v[2],
                           "отказов": v[3]} for k, v in rep["split"].items()])
    s.append(_table(split, st, [30, 30, 30, 25, 25], num_cols=("строк", "отказов"), digits={"строк": 0, "отказов": 0}))
    s.append(Spacer(1, 2 * mm))
    s.append(Paragraph(_esc(
        f"Строка данных описывает станок на дату плана (понедельник). Цель равна единице, если в следующие "
        f"{rep.get('horizon', 30)} дней начался аварийный ремонт. Между частями пропущено 30 дней, чтобы горизонт прогноза не пересекал "
        f"следующую часть. Модель выбрана на проверочной части, тестовая часть использована один раз."), st["base"]))

    s.append(Paragraph("2. Модель риска отказа на тестовой части", st["h2"]))
    test = rep["test"].drop(columns=["итоговая", "доля отказов в части"], errors="ignore").copy()
    test = test.rename(columns={"подъём к случайному выбору": "подъём к случайному"})
    s.append(_table(test, st, [52, 18, 18, 24, 20, 20, 18],
                    num_cols=("ROC-AUC", "PR-AUC", "доля отказов в списке", "точность списка", "подъём к случайному",
                              "Брайер"),
                    digits={"ROC-AUC": 3, "PR-AUC": 3, "доля отказов в списке": "%", "точность списка": "%",
                            "подъём к случайному": 2, "Брайер": 3}))
    s.append(Spacer(1, 2 * mm))
    share = 0.15
    s.append(Paragraph(_esc(
        f"План осмотров составляет {_pct(share)} парка на каждую дату. Итоговая модель «{rep['chosen']}». "
        f"Доля отказов в тестовой части {_pct(rep['test']['доля отказов в части'].iloc[0], 1)}."), st["base"]))
    boot = pd.DataFrame([{"модель": b["модель"],
                          "ROC-AUC, 95 % интервал": "{} – {}".format(_num(b["ROC-AUC, 95% интервал"][0], 3),
                                                                    _num(b["ROC-AUC, 95% интервал"][1], 3)),
                          "доля отказов в списке, 95 % интервал": "{} – {}".format(
                              _pct(b["доля отказов в списке, 95% интервал"][0], 1),
                              _pct(b["доля отказов в списке, 95% интервал"][1], 1))}
                         for b in rep["bootstrap"]])
    s.append(Spacer(1, 2 * mm))
    s.append(_table(boot, st, [60, 50, 60]))
    s.append(Paragraph(_esc("Интервалы получены бутстрепом по станкам, 500 повторов. Строки одного станка "
                            "зависимы, поэтому повторяется выбор станков, а не отдельных строк."), st["small"]))
    s.append(Spacer(1, 3 * mm))
    figs = Table([[_png(_fig_capture(rep["capture_curve"], share), 88, 60),
                   _png(_fig_calibration(rep["calibration"]), 75, 60)],
                  [Paragraph("а) доля отказов, попавших в план", st["small"]),
                   Paragraph("б) калибровка вероятностей (пять равных групп)", st["small"])]],
                 colWidths=[90 * mm, 80 * mm])
    figs.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    s.append(KeepTogether([figs]))
    s.append(Spacer(1, 3 * mm))
    s.append(KeepTogether([_png(_fig_importance(rep["importance"]), 170, 67),
                           Paragraph("в) вклад групп признаков на тестовой части", st["small"])]))

    s.append(Paragraph("3. Подсказка узла для проверки", st["h2"]))
    cr = rep.get("component_report") or {}
    if cr:
        comp = pd.DataFrame([
            {"способ": "модель по сообщениям УЧПУ и мониторингу", "верный узел первым": cr["модель, верный узел первым"],
             "верный узел среди двух": cr["модель, верный узел среди двух"]},
            {"способ": "самый частый узел у типа станка", "верный узел первым": cr["по типу станка, первым"],
             "верный узел среди двух": cr["по типу станка, среди двух"]}])
        s.append(_table(comp, st, [80, 40, 45], num_cols=("верный узел первым", "верный узел среди двух"),
                        digits={"верный узел первым": "%", "верный узел среди двух": "%"}))
        s.append(Paragraph(_esc(f"Отказов в тестовой части {cr['отказов в тесте']}."), st["small"]))

    if tr:
        s.append(Paragraph("4. Нейронная сеть для заявок операторов", st["h2"]))
        s.append(_table(tr["metrics"], st, [62, 32, 32, 40],
                        num_cols=("точность (узел)", "macro-F1 (узел)", "точность (специалист)"),
                        digits={"точность (узел)": "%", "macro-F1 (узел)": 3, "точность (специалист)": "%"}))
        sp = tr["split"]
        th = bundle.textnet.threshold if bundle.textnet else None
        cov = tr["coverage"]
        row = cov.iloc[(cov["порог уверенности"] - (th or 0.5)).abs().argmin()]
        s.append(Spacer(1, 2 * mm))
        s.append(Paragraph(_esc(
            f"Заявок в обучающей части {sp['обучение']}, в проверочной {sp['проверка']}, в тестовой {sp['тест']} "
            f"(с {_d(sp['тест с'])}). При пороге уверенности {_num(th, 2)} исполнителю сразу передаётся "
            f"{_pct(row['доля заявок автоматически'], 1)} заявок тестовой части, из них узел верно определён "
            f"в {_pct(row['точность автоматической передачи'], 1)}. Остальные заявки разбирает диспетчер."), st["base"]))

    s.append(Paragraph("5. Ограничения", st["h2"]))
    for text in [
        "Данные демонстрационного набора созданы генератором с заданными закономерностями. Перед применением на "
        "предприятии модели переобучаются на его данных, качество проверяется на его тестовом периоде.",
        "Вероятность оценивает риск аварийного ремонта, а не остаточный ресурс узла. Решение об осмотре и его "
        "объёме принимает ремонтная служба.",
        "Эффект в разделе «Эффект» зависит от доли неисправностей, которые осмотр действительно находит. По журналу "
        "она оценивается приближённо, поэтому эффект рассчитывается для нескольких значений.",
    ]:
        s.append(Paragraph("– " + _esc(text), st["base"]))
        s.append(Spacer(1, 1.5 * mm))
    v = meta.get("versions", {})
    s.append(Spacer(1, 2 * mm))
    s.append(Paragraph(_esc("Расчёт выполнен с версиями " + ", ".join(f"{k} {val}" for k, val in v.items()) + "."), st["small"]))
    doc.build(s, onFirstPage=_footer(f"{APP}, версия {__version__}"),
              onLaterPages=_footer(f"{APP}, версия {__version__}"))
    return buf.getvalue()


# ---------------------------------------------------------------------------------------------
# шаблон данных и простые таблицы

KIND_TITLE = {"int": "целое число", "float": "число", "str": "текст", "date": "дата", "datetime": "дата и время",
              "bool": "да/нет"}


def template_xlsx():
    """Книга-шаблон: лист с описанием формата и пустой лист на каждую таблицу."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Описание"
    bold = Font(name="Arial", size=10, bold=True)
    norm = Font(name="Arial", size=10)
    head = ["Лист (таблица)", "Назначение", "Столбец", "Содержание", "Тип", "Обязательный"]
    for j, h in enumerate(head, start=1):
        ws.cell(row=1, column=j, value=h).font = bold
    r = 1
    for t in schema.TABLES.values():
        for c in t.columns:
            r += 1
            vals = [t.name, t.title + ("" if t.required else " (необязательная таблица)"), c.name, c.title,
                    KIND_TITLE.get(c.kind, c.kind), "да" if c.required else "нет"]
            for j, v in enumerate(vals, start=1):
                ws.cell(row=r, column=j, value=v).font = norm
    for j, w in enumerate([22, 34, 24, 48, 14, 14], start=1):
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.freeze_panes = "A2"
    for t in schema.TABLES.values():
        sh = wb.create_sheet(t.name[:31])
        for j, c in enumerate(t.columns, start=1):
            cell = sh.cell(row=1, column=j, value=c.name)
            cell.font = bold
            sh.column_dimensions[get_column_letter(j)].width = max(12, len(c.name) + 2)
        sh.freeze_panes = "A2"
    wb.properties.creator = APP
    wb.properties.lastModifiedBy = APP
    wb.properties.title = "Шаблон данных"
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def table_xlsx(frames, creator=APP):
    """Несколько таблиц в одну книгу: {имя листа: DataFrame}."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, df in frames.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)
            ws = xw.sheets[name[:31]]
            for j, col in enumerate(df.columns, start=1):
                width = min(60, max(10, len(str(col)) + 2,
                                    int(df[col].astype(str).str.len().quantile(0.9)) + 2 if len(df) else 10))
                ws.column_dimensions[get_column_letter(j)].width = width
            ws.freeze_panes = "A2"
        xw.book.properties.creator = creator
        xw.book.properties.lastModifiedBy = creator
    return buf.getvalue()
