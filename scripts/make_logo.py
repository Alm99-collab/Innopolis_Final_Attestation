"""Логотип для шапки приложения и значок вкладки. Текст переводится в контуры шрифта PT Sans,
поэтому логотип одинаково выглядит на любом компьютере. Запуск: python scripts/make_logo.py"""
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Polygon  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BOLD = FontProperties(fname=str(ROOT / "static" / "fonts" / "PTSans-Bold.ttf"))
REGULAR = FontProperties(fname=str(ROOT / "static" / "fonts" / "PTSans-Regular.ttf"))
INK, MUTED = "#1C1C1A", "#6B6B66"


def gear_points(cx, cy, r_out=15.0, r_in=11.6, teeth=8):
    pts = []
    n = teeth * 4
    for i in range(n):
        a = 2 * math.pi * i / n - math.pi / 2
        r = r_out if i % 4 in (1, 2) else r_in
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def gear(cx, cy, r_hole=4.6):
    d = "M" + " L".join(f"{x:.2f},{y:.2f}" for x, y in gear_points(cx, cy)) + " Z"
    d += (f" M{cx + r_hole:.2f},{cy:.2f} A{r_hole},{r_hole} 0 1,0 {cx - r_hole:.2f},{cy:.2f}"
          f" A{r_hole},{r_hole} 0 1,0 {cx + r_hole:.2f},{cy:.2f} Z")
    return d


def text_path(text, x, baseline, size, font):
    tp = TextPath((0, 0), text, size=size, prop=font)
    parts = []
    for verts, code in tp.iter_segments(curves=True, simplify=False):
        pts = [(x + verts[i], baseline - verts[i + 1]) for i in range(0, len(verts), 2)]
        cmd = {MPath.MOVETO: "M", MPath.LINETO: "L", MPath.CURVE3: "Q", MPath.CURVE4: "C",
               MPath.CLOSEPOLY: "Z"}[code]
        if cmd == "Z":
            parts.append("Z")
        else:
            parts.append(cmd + " ".join(f"{px:.2f},{py:.2f}" for px, py in pts))
    width = tp.get_extents().x1
    return " ".join(parts), width


def main():
    d1, w1 = text_path("Прогноз отказов", 2, 26, 19, BOLD)
    d2, w2 = text_path("станков с ЧПУ", 2 + w1 + 7, 26, 19, REGULAR)
    width = math.ceil(2 + w1 + 7 + w2 + 3)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="40" viewBox="0 0 {width} 40">'
           f'<path fill="{INK}" d="{d1}"/><path fill="{MUTED}" d="{d2}"/></svg>')
    (ROOT / "static" / "logo.svg").write_text(svg, encoding="utf-8")
    icon = ('<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40" viewBox="0 0 40 40">'
            f'<rect width="40" height="40" rx="5" fill="{INK}"/>'
            f'<path fill="#FFFFFF" fill-rule="evenodd" d="{gear(20, 20)}"/></svg>')
    (ROOT / "static" / "icon.svg").write_text(icon, encoding="utf-8")
    # значок вкладки в PNG 64x64
    fig = plt.figure(figsize=(0.64, 0.64), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 40)
    ax.set_ylim(40, 0)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.6, 0.6), 38.8, 38.8, boxstyle="round,pad=0,rounding_size=4", fc=INK,
                                ec="none"))
    ax.add_patch(Polygon(gear_points(20, 20), closed=True, fc="#FFFFFF", ec="none"))
    ax.add_patch(Circle((20, 20), 4.6, fc=INK, ec="none"))
    fig.savefig(ROOT / "static" / "icon.png", transparent=True, metadata={"Software": None})
    plt.close(fig)

if __name__ == "__main__":
    main()
