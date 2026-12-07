"""Чтение, проверка и дополнение данных."""
import io
import zipfile

import pandas as pd

from planner import cleaning, loading, paths, schema


def test_demo_dataset(demo):
    assert set(demo.tables) == set(schema.TABLES)
    assert not demo.errors
    assert sum(demo.counts().values()) == 255016
    assert demo.period() == (pd.Timestamp("2024-01-09").date(), pd.Timestamp("2026-09-30").date())


def test_october_update(demo):
    upd = paths.DEMO_UPDATE_DIR / "update_2026_10.zip"
    new = loading.build_dataset([(upd.name, upd.read_bytes())], "с октябрём", base=demo)
    assert not new.errors
    assert new.period()[1] == pd.Timestamp("2026-10-31").date()
    assert sum(new.counts().values()) == 263434
    # повторная загрузка того же обновления не добавляет записей
    again = loading.build_dataset([(upd.name, upd.read_bytes())], "ещё раз", base=new)
    assert sum(again.counts().values()) == 263434


def test_csv_encodings_and_separators():
    text = "machine_id;work_date;run_hours\n1;05.03.2025;8,5\n"
    for enc in ("utf-8", "utf-8-sig", "cp1251"):
        df = loading.read_csv_bytes(text.encode(enc))
        assert list(df.columns) == ["machine_id", "work_date", "run_hours"]
    df = loading.read_csv_bytes("a\tb\n1\t2\n".encode())
    assert list(df.columns) == ["a", "b"]


def test_bad_values_become_issues():
    raw = pd.DataFrame({"record_id": ["1", "2", "3"], "machine_id": ["1", "2", "x"],
                        "work_date": ["2025-03-05", "05.03.2025", "не дата"], "shifts": ["2", "2", "2"],
                        "run_hours": ["8,5", "abc", "7"], "parts_produced": ["10", "10", "10"],
                        "parts_rejected": ["0", "0", "0"], "лишний столбец": ["a", "b", "c"]})
    issues = []
    t = loading.coerce_table("production_daily", raw, issues)
    assert t is not None
    assert t.loc[0, "run_hours"] == 8.5
    assert t.loc[1, "work_date"] == pd.Timestamp("2025-03-05")
    assert pd.isna(t.loc[2, "work_date"]) and pd.isna(t.loc[1, "run_hours"]) and pd.isna(t.loc[2, "machine_id"])
    assert "лишний столбец" not in t.columns
    assert any("work_date" in i.message for i in issues)
    assert all(i.level != "ошибка" for i in issues)


def test_missing_required_column_is_error():
    issues = []
    assert loading.coerce_table("machines", pd.DataFrame({"machine_id": ["1"]}), issues) is None
    assert issues and issues[0].level == "ошибка"


def test_broken_files_do_not_crash():
    ds = loading.build_dataset([("broken.zip", b"not a zip"), ("notes.txt", b"hello")], "битые файлы")
    assert ds.errors


def test_short_period_rejected(demo):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, df in demo.tables.items():
            if name == "production_daily":
                df = df[df["work_date"] < df["work_date"].min() + pd.Timedelta(days=60)]
            z.writestr(f"{name}.csv", df.to_csv(index=False))
    ds = loading.build_dataset([("short.zip", buf.getvalue())], "короткий")
    assert any("сводки только за" in i.message for i in ds.errors)


def test_cleaning_rules(demo):
    c = cleaning.clean(demo.tables)
    log = c.log_table()
    assert len(log) > 0
    assert c.sensor["vib"].dropna().le(cleaning.VIB_SENSOR_FAULT).all()
    assert c.production["run_hours"].dropna().between(0, 24).all()
    assert (c.orders["finished_at"].isna() | (c.orders["finished_at"] >= c.orders["started_at"])).all()


class _LegacyName(zipfile.ZipInfo):
    """Запись архива с именем в cp866 без флага UTF-8, как у встроенного архиватора старых Windows."""
    def _encodeFilenameFlags(self):
        return self.filename.encode("cp866"), self.flag_bits


def test_zip_names_without_utf8_flag(demo):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(_LegacyName("выгрузка\\Цеха.csv"), demo.tables["workshops"].to_csv(index=False))
        z.writestr("machines.csv", demo.tables["machines"].to_csv(index=False))
    with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as z:
        assert not z.infolist()[0].flag_bits & 0x800      # имя действительно записано без флага
    raw = loading.read_zip(io.BytesIO(buf.getvalue()))
    assert set(raw) == {"workshops", "machines"}
    assert len(raw["workshops"]) == len(demo.tables["workshops"])


def test_stale_sources(demo):
    import dataclasses
    c = cleaning.clean(demo.tables)
    date = c.data_end + pd.Timedelta(days=1)
    assert cleaning.stale_sources(c, date) == []
    cut = dataclasses.replace(c, alarms=c.alarms[c.alarms["alarm_ts"] < c.data_end - pd.Timedelta(days=20)])
    stale = cleaning.stale_sources(cut, date)
    assert [s["источник"] for s in stale] == ["сообщения УЧПУ"]
    assert "сообщения УЧПУ последний раз" in cleaning.stale_text(stale)
