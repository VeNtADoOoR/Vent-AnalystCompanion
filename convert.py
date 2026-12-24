import pandas as pd
from pandas.api.types import is_datetime64_any_dtype, is_numeric_dtype

CURRENCY = r"[$€£¥₹]"
# Commas or spaces only count as thousands separators in groups of three,
# so "1,5" is reported as unreadable instead of silently becoming 15.
GROUPED = r"[+-]?\d{1,3}(?:[,\s]\d{3})+(?:\.\d+)?"
SHORT_DATE = r"^(\d{1,2})[/.-](\d{1,2})[/.-](\d{4}|\d{2})(\s.*)?$"

def _text(col: pd.Series) -> pd.Series:
    return col.astype("string").str.strip()

def parse_number(col: pd.Series) -> pd.Series:
    """Convert to numbers; values that can't be read become missing."""
    if is_numeric_dtype(col):
        return col
    text = _text(col)
    text = text.str.replace(r"^\((.+)\)$", r"-\1", regex=True)  # accounting negatives
    text = text.str.replace(rf"^([+-]?)\s*{CURRENCY}\s*", r"\1", regex=True)
    text = text.str.replace(rf"\s*{CURRENCY}$", "", regex=True)
    grouped = text.str.fullmatch(GROUPED).fillna(False).astype(bool)
    text = text.mask(grouped, text.str.replace(r"[,\s]", "", regex=True))
    return pd.to_numeric(text.astype(object).where(text.notna(), None),
                         errors="coerce").astype("float64")

def _day_first_votes(col: pd.Series) -> tuple[int, int, int]:
    """Count short dates, those that must be day-first, and those that must be month-first."""
    parts = _text(col).str.extract(SHORT_DATE)
    first, second = pd.to_numeric(parts[0]), pd.to_numeric(parts[1])
    return (int(first.notna().sum()),
            int(((first > 12) & (second <= 12)).sum()),
            int(((second > 12) & (first <= 12)).sum()))

def is_ambiguous_date(col: pd.Series) -> bool:
    """True if nothing in the column shows whether 3/4/2023 is March 4 or April 3."""
    if is_numeric_dtype(col) or is_datetime64_any_dtype(col):
        return False
    short, day, month = _day_first_votes(col)
    return short > 0 and day == month

def parse_date(col: pd.Series, day_first: bool | None = None) -> pd.Series:
    """Convert to dates; values that can't be read become missing."""
    if is_datetime64_any_dtype(col):
        return col
    if is_numeric_dtype(col):
        raise ValueError(f"{col.name} contains numbers, not dates")
    if day_first is None:
        _, day, month = _day_first_votes(col)
        day_first = day > month

    text = _text(col)
    parts = text.str.extract(SHORT_DATE)
    short = parts[0].notna()
    day, month = (parts[0], parts[1]) if day_first else (parts[1], parts[0])
    year = parts[2].where(parts[2].str.len() == 4,
                          parts[2].map(lambda y: f"{'20' if int(y) < 69 else '19'}{y}",
                                       na_action="ignore"))
    iso = (year + "-" + month.str.zfill(2) + "-" + day.str.zfill(2) + parts[3].fillna(""))
    iso = iso.where(pd.to_numeric(month) <= 12)   # stop pandas from swapping day and month
    # Without a year and a separator, pandas would guess a date from things like "1001".
    dated = text.str.contains(r"\d{4}") & ~text.str.fullmatch(r"[\d.,]+")
    text = text.where(dated.fillna(False).astype(bool)).mask(short, iso)
    return pd.to_datetime(text.astype(object).where(text.notna(), None),
                          format="mixed", errors="coerce")
