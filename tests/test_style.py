"""Оформление: нейтральная палитра без синего, на рабочих экранах нет всплывающих подсказок и мелких подписей,
числа выводятся с десятичной запятой."""
import ast
import colorsys
import re

from conftest import ROOT

UI = sorted((ROOT / "ui").glob("*.py")) + [ROOT / "app.py"]
STYLED = UI + [ROOT / ".streamlit" / "config.toml", ROOT / "planner" / "reports.py"] + sorted((ROOT / "static").glob("*.svg"))


def test_no_blue_colors():
    bad = []
    for f in STYLED:
        s = f.read_text(encoding="utf-8")
        for h in re.findall(r"#([0-9A-Fa-f]{6})\b", s):
            r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
            hue, sat, val = colorsys.rgb_to_hsv(r, g, b)
            if 170 <= hue * 360 <= 270 and sat > 0.15 and val > 0.15:
                bad.append(f"{f.name}: #{h}")
        bad += [f"{f.name}: {m}" for m in re.findall(r"\"(blue|navy|steelblue|royalblue|dodgerblue|skyblue)\"", s, re.I)]
    assert not bad, bad


def test_no_tooltips_and_captions():
    for f in UI:
        s = f.read_text(encoding="utf-8")
        assert "st.caption(" not in s, f.name
        assert not re.search(r"\bhelp\s*=", s), f.name


def test_headings_without_questions():
    for f in UI:
        s = f.read_text(encoding="utf-8")
        for m in re.finditer(r"(?:page_title|subheader|header|title)\(\s*f?\"([^\"]*)\"", s):
            assert "?" not in m.group(1), (f.name, m.group(1))


def test_decimal_comma():
    for f in UI + sorted((ROOT / "planner").glob("*.py")):
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            for m in re.finditer(r"\{[^{}]*:,?\.(\d+)[f%]\}", line):
                if m.group(1) != "0" and "rgba(" not in line and '.replace(".", ",")' not in line:
                    raise AssertionError(f"{f.name}:{i}: {line.strip()}")


def _texts(path):
    """Строковые константы файла без строк документации."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docs = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                docs.add(id(first.value))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
            yield node.lineno, node.value
        elif isinstance(node, ast.JoinedStr):
            # подставленное значение заменяется буквой, чтобы найти шаблоны вида f"{название}: {значение}"
            yield node.lineno, "".join(v.value if isinstance(v, ast.Constant) else "Ж" for v in node.values)


def test_no_colons_inside_phrases():
    """Сообщения, подписи и тексты отчётов написаны без двоеточий внутри фраз."""
    bad = []
    for f in UI + sorted((ROOT / "planner").glob("*.py")):
        for line, s in _texts(f):
            if re.search(r"[А-Яа-яЁё»)]\s?:\s", s):
                bad.append(f"{f.name}:{line}: {s[:70]}")
    assert not bad, bad
