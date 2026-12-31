import csv
from itertools import islice
import pandas as pd

SAMPLE_ROWS = 20   # how far down to look for the column names

def load_data(file, name: str, sheet: str | int = 0, header: int = 1) -> pd.DataFrame:
    """Read one table. `header` is the row that holds the column names, counted from 1."""
    file.seek(0)
    if name.lower().endswith(".csv"):
        options = {"sep": None, "engine": "python", "skiprows": header - 1}
        try:
            df = pd.read_csv(file, encoding="utf-8-sig", **options)
        except UnicodeDecodeError:
            file.seek(0)
            df = pd.read_csv(file, encoding="latin-1", **options)
    else:
        df = pd.read_excel(file, sheet_name=sheet, header=header - 1)
    df.columns = df.columns.astype(str)
    if header > 1:
        # A title wider than the table makes pandas add empty columns on the right
        while len(df.columns) > 1 and df.columns[-1].startswith("Unnamed: ") and df.iloc[:, -1].isna().all():
            df = df.iloc[:, :-1]
    return df

def sheet_names(file, name: str) -> list[str]:
    if name.lower().endswith(".csv"):
        return []
    file.seek(0)
    with pd.ExcelFile(file) as book:
        return list(book.sheet_names)

def _first_rows(file, name, sheet):
    file.seek(0)
    if not name.lower().endswith(".csv"):
        rows = pd.read_excel(file, sheet_name=sheet, header=None, nrows=SAMPLE_ROWS)
        return rows.astype(object).where(rows.notna(), None).values.tolist()
    lines = [line.decode("utf-8-sig", errors="replace") for line in islice(file, SAMPLE_ROWS)]
    tables = [list(csv.reader(lines, delimiter=d)) for d in ",;\t|"]
    # The right separator is the one that splits the most lines
    return max(tables, key=lambda rows: sum(len(row) > 1 for row in rows))

def detect_header(file, name: str, sheet: str | int = 0) -> int:
    """Find the row of column names, skipping titles and blank rows above the table.

    Rows above a table hold a title or a note, so they fill far fewer cells than the table.
    """
    counts = [sum(v is not None and str(v).strip() != "" for v in row)
              for row in _first_rows(file, name, sheet)]
    widest = max(counts, default=0)
    for row, count in enumerate(counts, start=1):
        if count == widest or (count > 1 and count >= 0.3 * widest):
            return row
    return 1

def profile(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "column": df.columns,
        "type": df.dtypes.astype(str).values,
        "missing": df.isna().sum().values,
        "missing_%": (df.isna().mean() * 100).round(1).values,
        "unique": df.nunique().values,
    })