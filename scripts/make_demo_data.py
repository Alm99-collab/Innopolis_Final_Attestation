"""Сборка демонстрационных данных приложения из синтетической базы machine_shop.

1. Генератор data/generator/generate_db.py создаёт 15 таблиц (те же, что в промежуточных аттестациях).
2. Справочник сообщений УЧПУ дополняется узлом, к которому относится сообщение (по тексту сообщения).
3. Данные делятся по дате 01.10.2026: всё, что было раньше, становится встроенным набором data/demo,
   октябрь 2026 года уходит в архив data/demo_update/update_2026_10.zip. Этим архивом в приложении
   показывается ежемесячное обновление данных.

Запуск из корня проекта: python scripts/make_demo_data.py
"""
import argparse
import io
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CUT = "2026-10-01"

# узел по тексту сообщения УЧПУ; сообщения без узла (дверь, ресурс инструмента, останов кнопкой) пустые
ALARM_COMPONENT = {
    "E203": 2, "E210": 2,      # ось: ШВП и направляющие
    "E305": 1,                 # перегрев шпинделя
    "E402": 3,                 # гидросистема
    "E410": 4, "E412": 4,      # СОЖ
    "E501": 5, "E507": 5,      # сервоусилитель, преобразователь частоты
    "E601": 6, "E605": 6,      # связь с УЧПУ, датчик положения
    "E701": 7, "E705": 7,      # смена инструмента
    "E801": 8, "E802": 8,      # смазка
}

DATE_COL = {
    "production_daily": "work_date", "sensor_daily": "reading_date", "alarms": "alarm_ts",
    "repair_requests": "created_at", "maintenance_orders": "opened_at",
}


def generate(out_dir, seed):
    gen = ROOT / "data" / "generator" / "generate_db.py"
    subprocess.run([sys.executable, str(gen), "--out", str(out_dir), "--seed", str(seed)], check=True,
                   cwd=gen.parent)


def split(src):
    t = {f.stem: pd.read_csv(f, dtype=str, keep_default_na=False) for f in sorted(Path(src).glob("*.csv"))}
    t["alarm_codes"]["component_id"] = t["alarm_codes"]["alarm_code"].map(ALARM_COMPONENT).map(
        lambda v: "" if pd.isna(v) else str(int(v)))

    base, upd = {}, {}
    for name, df in t.items():
        if name in DATE_COL:
            when = df[DATE_COL[name]].str.slice(0, 10)
            base[name] = df[when < CUT].copy()
            upd[name] = df[when >= CUT].copy()
        else:
            base[name], upd[name] = df.copy(), df.copy()   # справочники передаются целиком

    # наряды, открытые до 01.10 и закрытые позже, в базе на 30.09 ещё не закрыты
    mo = base["maintenance_orders"]
    open_now = mo["closed_at"].str.slice(0, 10) >= CUT
    upd["maintenance_orders"] = pd.concat([mo[open_now], upd["maintenance_orders"]])
    for col in ["closed_at", "downtime_hours", "labor_hours", "cost_rub", "component_id", "work_text"]:
        mo.loc[open_now, col] = ""
    # датчики, снятые после 30.09, на 30.09 ещё стоят
    sn = base["sensors"]
    sn.loc[sn["removed_on"] >= CUT, "removed_on"] = ""
    base["sensors"] = sn[sn["installed_on"] < CUT]
    # капремонт и списание после 30.09 на 30.09 неизвестны
    m = base["machines"]
    m.loc[m["decommissioning_date"] >= CUT, ["decommissioning_date"]] = ""
    m.loc[m["last_overhaul_date"] >= CUT, ["last_overhaul_date"]] = ""
    return base, upd


def write_csv_gz(df, path):
    df.to_csv(path, index=False, encoding="utf-8", lineterminator="\n",
              compression={"method": "gzip", "mtime": 0, "compresslevel": 9})


def write_zip(tables, path):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in sorted(tables):
            buf = io.StringIO()
            tables[name].to_csv(buf, index=False, lineterminator="\n")
            info = zipfile.ZipInfo(f"{name}.csv", date_time=(2026, 11, 1, 8, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, buf.getvalue().encode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--source", help="папка с готовыми CSV вместо запуска генератора")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        src = a.source or tmp
        if not a.source:
            generate(tmp, a.seed)
        base, upd = split(src)
    demo = ROOT / "data" / "demo"
    demo.mkdir(parents=True, exist_ok=True)
    for f in demo.glob("*.csv.gz"):
        f.unlink()
    for name, df in base.items():
        write_csv_gz(df, demo / f"{name}.csv.gz")
    upd_dir = ROOT / "data" / "demo_update"
    upd_dir.mkdir(parents=True, exist_ok=True)
    write_zip(upd, upd_dir / "update_2026_10.zip")
    print("Демонстрационный набор:", sum(len(d) for d in base.values()), "строк, до", CUT)
    print("Обновление за октябрь 2026:", sum(len(d) for n, d in upd.items() if n in DATE_COL), "строк событий")


if __name__ == "__main__":
    main()
