"""Чтение данных: встроенный демонстрационный набор, архив ZIP с CSV, книга XLSX, отдельные CSV.

Все значения приводятся к типам из schema.TABLES. Что не удалось прочитать, становится пустым
значением и попадает в список замечаний, приложение при этом не падает.
"""
import datetime as dt
import hashlib
import io
import json
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import paths
from .schema import TABLES

TRUE_WORDS = {"true", "t", "1", "да", "yes", "y", "истина", "1.0"}
FALSE_WORDS = {"false", "f", "0", "нет", "no", "n", "ложь", "0.0"}


@dataclass
class Issue:
    level: str        # «ошибка» не даёт работать с набором, «замечание» и «сведения» не мешают
    table: str
    message: str
    count: int = 0
    action: str = ""

    def as_row(self):
        return {"уровень": self.level, "таблица": self.table, "описание": self.message,
                "записей": self.count, "что сделано": self.action}


@dataclass
class Dataset:
    tables: dict
    name: str
    source: str
    issues: list = field(default_factory=list)
    created: str = ""
    fingerprint: str = ""

    def __post_init__(self):
        if not self.fingerprint:
            self.fingerprint = fingerprint(self.tables)
        if not self.created:
            self.created = dt.datetime.now().strftime("%Y-%m-%d %H:%M")

    @property
    def errors(self):
        return [i for i in self.issues if i.level == "ошибка"]

    def period(self):
        """Первый и последний день, за которые есть суточные сводки."""
        d = self.tables.get("production_daily")
        if d is None or d.empty or d["work_date"].notna().sum() == 0:
            return None, None
        return d["work_date"].min().date(), d["work_date"].max().date()

    def counts(self):
        return {name: len(df) for name, df in self.tables.items()}


# ---------------------------------------------------------------------------------------------
# приведение типов

def _is_missing(v):
    if v is None or v is pd.NA or v is pd.NaT:
        return True
    if isinstance(v, float) and np.isnan(v):
        return True
    return isinstance(v, str) and v.strip().lower() in ("", "nan", "none", "null", "nat")


def _objects(raw):
    """Значения столбца как список объектов Python, пустые значения как None."""
    return [None if _is_missing(v) else v for v in raw.astype(object).tolist()]


def _parse_dates(raw, with_time):
    if pd.api.types.is_datetime64_any_dtype(raw):
        out = pd.to_datetime(raw, errors="coerce")
    else:
        vals = [v if (v is None or isinstance(v, (dt.date, dt.datetime))) else str(v).strip()
                for v in _objects(raw)]
        txt = pd.Series(vals, index=raw.index, dtype=object)
        out = pd.to_datetime(txt, errors="coerce", format="ISO8601")
        need = txt.notna().sum()
        # в одной выгрузке встречаются даты разного вида: недостающие дополняются по следующему формату
        for fmt in ("%d.%m.%Y %H:%M:%S", "%d.%m.%Y %H:%M", "%d.%m.%Y", "%d/%m/%Y %H:%M", "%d/%m/%Y"):
            if out.notna().sum() >= need:
                break
            out = out.fillna(pd.to_datetime(txt.where(out.isna()), errors="coerce", format=fmt))
    out = out.astype("datetime64[ns]")
    if not with_time:
        out = out.dt.normalize()
    return out


def _to_number(raw):
    if pd.api.types.is_numeric_dtype(raw) and not pd.api.types.is_bool_dtype(raw):
        return pd.to_numeric(raw, errors="coerce").astype(float)
    vals = [None if v is None else str(v).strip().replace("\u00a0", "").replace(" ", "").replace(",", ".")
            for v in _objects(raw)]
    return pd.to_numeric(pd.Series(vals, index=raw.index, dtype=object), errors="coerce").astype(float)


def _to_bool(raw):
    def conv(v):
        if v is None:
            return pd.NA
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        w = str(v).strip().lower()
        if w in TRUE_WORDS:
            return True
        if w in FALSE_WORDS:
            return False
        return pd.NA
    return pd.Series([conv(v) for v in _objects(raw)], index=raw.index, dtype="boolean")


def _to_text(raw):
    vals = [None if v is None else str(v).strip() for v in _objects(raw)]
    return pd.Series([v if v else None for v in vals], index=raw.index, dtype=object)


def coerce_table(name, raw, issues):
    """Приводит таблицу к формату схемы. Лишние столбцы отбрасываются, недостающие необязательные
    добавляются пустыми, нечитаемые значения становятся пустыми с замечанием."""
    spec = TABLES[name]
    raw = raw.copy()
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    missing = [c.name for c in spec.columns if c.required and c.name not in raw.columns]
    if missing:
        issues.append(Issue("ошибка", name, "нет обязательных столбцов " + ", ".join(missing),
                            action="таблица не может быть использована"))
        return None
    out = pd.DataFrame(index=raw.index)
    for col in spec.columns:
        if col.name not in raw.columns:
            series = pd.Series([None] * len(raw), index=raw.index, dtype=object)
        else:
            series = raw[col.name]
        present = pd.Series([v is not None for v in _objects(series)], index=series.index)
        if col.kind in ("int", "float"):
            val = _to_number(series)
            if col.kind == "int":
                val = val.round().astype("Int64")
        elif col.kind in ("date", "datetime"):
            val = _parse_dates(series, with_time=col.kind == "datetime")
        elif col.kind == "bool":
            val = _to_bool(series)
        else:
            val = _to_text(series)
        bad = int((present & pd.isna(val)).sum())
        if bad:
            issues.append(Issue("замечание", name, f"нераспознанные значения в столбце {col.name}", bad,
                                "значения считаются пустыми"))
        out[col.name] = val
    return out.reset_index(drop=True)


def coerce_all(raw_tables, issues):
    tables = {}
    for name, df in raw_tables.items():
        if name not in TABLES:
            continue
        t = coerce_table(name, df, issues)
        if t is not None:
            tables[name] = t
    for name, spec in TABLES.items():
        if name not in tables:
            if spec.required:
                issues.append(Issue("ошибка", name, "таблица не найдена",
                                    action="без неё прогноз построить нельзя"))
            else:
                tables[name] = pd.DataFrame({c.name: pd.Series(dtype=object) for c in spec.columns})
                tables[name] = coerce_table(name, tables[name], [])
                issues.append(Issue("сведения", name, "таблица не загружена",
                                    action="признаки по ней считаются пустыми"))
    return tables


# ---------------------------------------------------------------------------------------------
# чтение файлов

def _match_table(stem):
    s = stem.strip().lower()
    s = re.sub(r"\.(csv|txt)$", "", s)
    if s in TABLES:
        return s
    for name, spec in TABLES.items():
        if s == spec.title.lower():
            return name
    return None


def read_csv_bytes(data):
    """CSV из выгрузки любой системы: UTF-8 (с BOM или без) или Windows-1251, разделитель запятая,
    точка с запятой или табуляция."""
    for enc in ("utf-8-sig", "cp1251"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = data.decode("utf-8", errors="replace")
    first = text.split("\n", 1)[0]
    sep = max([",", ";", "\t"], key=first.count)
    return pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=True, na_values=["", "NULL", "null"])


def _zip_name(info):
    """Имя файла в архиве. Без флага UTF-8 Python читает имя как cp437. Архиватор Windows пишет такие имена
    в кодировке cp866, некоторые архиваторы в UTF-8 без флага, поэтому имя перекодируется."""
    name = info.filename
    if info.flag_bits & 0x800:
        return name
    try:
        raw = name.encode("cp437")
    except UnicodeEncodeError:
        return name
    for enc in ("utf-8", "cp866"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return name


def read_zip(file_like):
    raw = {}
    with zipfile.ZipFile(file_like) as z:
        for info in z.infolist():
            full = _zip_name(info).replace("\\", "/")
            base = full.rsplit("/", 1)[-1]
            if info.is_dir() or base.startswith(".") or "__MACOSX" in full:
                continue
            data = z.read(info)
            if base.lower().endswith(".csv.gz"):
                import gzip
                data, base = gzip.decompress(data), base[:-3]
            if not base.lower().endswith(".csv"):
                continue
            name = _match_table(base[:-4])
            if name:
                raw[name] = read_csv_bytes(data)
    return raw


def read_xlsx(file_like):
    sheets = pd.read_excel(file_like, sheet_name=None, dtype=object, engine="openpyxl")
    raw = {}
    for sheet, df in sheets.items():
        name = _match_table(str(sheet))
        if name:
            raw[name] = df
    return raw


def read_uploaded(files):
    """files: список пар (имя файла, байты). Возвращает словарь сырых таблиц и замечания."""
    raw, issues = {}, []
    for fname, data in files:
        low = fname.lower()
        try:
            if low.endswith(".zip"):
                part = read_zip(io.BytesIO(data))
            elif low.endswith(".xlsx"):
                part = read_xlsx(io.BytesIO(data))
            elif low.endswith(".csv"):
                name = _match_table(Path(fname).name[:-4])
                part = {name: read_csv_bytes(data)} if name else {}
            else:
                part = {}
        except Exception as exc:  # повреждённый файл не должен ронять приложение
            issues.append(Issue("ошибка", fname, f"файл не читается ({type(exc).__name__})",
                                action="файл пропущен"))
            continue
        if not part:
            issues.append(Issue("замечание", fname, "в файле нет таблиц с известными именами",
                                action="файл пропущен"))
        raw.update(part)
    return raw, issues


# ---------------------------------------------------------------------------------------------
# наборы данных

def fingerprint(tables):
    h = hashlib.sha1()
    for name in sorted(tables):
        df = tables[name]
        h.update(name.encode())
        h.update(str(len(df)).encode())
        if len(df):
            h.update(pd.util.hash_pandas_object(df.astype(object).astype(str), index=False).values.tobytes())
    return h.hexdigest()[:16]


def read_folder(folder):
    raw = {}
    for f in sorted(Path(folder).glob("*.csv*")):
        stem = f.name.split(".")[0]
        if stem in TABLES:
            raw[stem] = pd.read_csv(f, dtype=str, encoding="utf-8", keep_default_na=True)
    return raw


def load_demo():
    issues = []
    tables = coerce_all(read_folder(paths.DEMO_DIR), issues)
    return Dataset(tables, "Демонстрационные данные", "встроенный набор", issues=issues)


def save_dataset(ds, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, df in ds.tables.items():
        df.to_csv(folder / f"{name}.csv.gz", index=False, encoding="utf-8", date_format="%Y-%m-%d %H:%M:%S")
    meta = {"name": ds.name, "source": ds.source, "created": ds.created, "fingerprint": ds.fingerprint,
            "rows": ds.counts(), "issues": [i.as_row() for i in ds.issues]}
    (folder / "dataset.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


def load_saved(folder):
    folder = Path(folder)
    meta = json.loads((folder / "dataset.json").read_text(encoding="utf-8"))
    tables = coerce_all(read_folder(folder), [])
    issues = [Issue(r["уровень"], r["таблица"], r["описание"], r["записей"], r["что сделано"])
              for r in meta.get("issues", [])]
    return Dataset(tables, meta["name"], meta["source"], issues=issues, created=meta["created"])


def merge(base, update):
    """Дополняет набор новой выгрузкой: записи с тем же ключом заменяются новыми."""
    tables = {}
    for name, spec in TABLES.items():
        old = base.tables.get(name)
        new = update.get(name)
        if new is None or len(new) == 0:
            tables[name] = old
            continue
        if old is None or len(old) == 0:
            tables[name] = new
            continue
        both = pd.concat([old, new], ignore_index=True)
        key = [k for k in spec.key if both[k].notna().all()] if spec.key else []
        tables[name] = both.drop_duplicates(subset=key or None, keep="last").reset_index(drop=True)
    return tables


# ---------------------------------------------------------------------------------------------
# проверка целостности и сборка набора из загруженных файлов

MIN_DAYS = 150          # меньше пяти месяцев сводок: признаки за 30-180 дней не считаются


def validate(tables, issues):
    """Ключи, ссылки между таблицами и длина периода. Повторы и записи без справочной строки исключаются."""
    for name, spec in TABLES.items():
        df = tables.get(name)
        if df is None or not len(df) or not spec.key:
            continue
        key = [k for k in spec.key if k in df.columns]
        if df[key].isna().all(axis=None):
            continue
        dup = df.duplicated(subset=key, keep="last")
        if dup.any():
            issues.append(Issue("замечание", name, "повторяющиеся коды записей", int(dup.sum()),
                                "оставлена последняя запись"))
            tables[name] = df[~dup].reset_index(drop=True)
    for name, spec in TABLES.items():
        df = tables.get(name)
        if df is None or not len(df):
            continue
        for col, ref_table, ref_col in spec.refs:
            ref = tables.get(ref_table)
            if ref is None or not len(ref) or col not in df.columns:
                continue
            bad = df[col].notna() & ~df[col].isin(ref[ref_col].dropna())
            if bad.any():
                issues.append(Issue("замечание", name, f"в столбце {col} коды, которых нет в таблице {ref_table}", int(bad.sum()),
                                    "записи исключены"))
                df = df[~bad].reset_index(drop=True)
        tables[name] = df
    prod = tables.get("production_daily")
    if prod is not None and len(prod) and prod["work_date"].notna().any():
        days = (prod["work_date"].max() - prod["work_date"].min()).days + 1
        if days < MIN_DAYS:
            issues.append(Issue("ошибка", "production_daily", f"сводки только за {days} дн.",
                                action=f"для расчёта нужно не меньше {MIN_DAYS} дней"))
    elif "production_daily" in tables:
        issues.append(Issue("ошибка", "production_daily", "нет суточных сводок с датами",
                            action="без них прогноз построить нельзя"))
    return tables


def build_dataset(files, name, base=None):
    """Набор данных из загруженных файлов. base: набор, который дополняется (тогда файлы могут
    содержать только новые записи части таблиц)."""
    raw, issues = read_uploaded(files)
    source = ", ".join(f for f, _ in files)
    if base is None:
        tables = coerce_all(raw, issues)
    else:
        update = {}
        for tname, df in raw.items():
            t = coerce_table(tname, df, issues)
            if t is not None:
                update[tname] = t
                issues.append(Issue("сведения", tname, "загружено записей", len(t), "добавлены к набору"))
        if not update:
            issues.append(Issue("ошибка", "файлы", "нет таблиц для добавления", action="набор не изменён"))
        tables = merge(base, update)
        source = f"{base.source}, дополнен из {source}"
    tables = {k: v for k, v in tables.items() if v is not None}
    if not any(i.level == "ошибка" for i in issues):
        tables = validate(tables, issues)
    return Dataset(tables, name, source, issues=issues)
