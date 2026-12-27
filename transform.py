from typing import Literal, Optional
import pandas as pd
from pydantic import BaseModel
from convert import is_ambiguous_date, parse_date, parse_number


class Step(BaseModel):
    op: Literal["drop_duplicates", "drop_missing", "fill_missing", "convert_type",
                "filter_rows", "drop_columns", "rename", "sort", "trim_text",
                "replace_value", "cap_outliers", "one_hot",
                "drop_empty_columns", "drop_empty_rows"]
    column: Optional[str] = None
    to: Optional[Literal["number", "date"]] = None
    day_first: Optional[bool] = None
    method: Optional[Literal["mean", "median", "mode", "value", "forward"]] = None
    operator: Optional[Literal["==", "!=", ">", ">=", "<", "<="]] = None
    value: Optional[float | str] = None
    old_value: Optional[float | str] = None
    new_name: Optional[str] = None
    ascending: Optional[bool] = None


def as_text(value):
    """5.0 becomes "5", so numbers from the model match text like "5"."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value)


def match_type(col, value):
    """Turn the value written by the model into the column's type."""
    if value is None:
        raise ValueError("This step needs a value.")
    if pd.api.types.is_numeric_dtype(col):
        return float(value)
    if pd.api.types.is_datetime64_any_dtype(col):
        return pd.to_datetime(value)
    return as_text(value)


def has_data(df: pd.DataFrame) -> pd.DataFrame:
    """Mark the cells that hold something; text made only of spaces doesn't count."""
    return df.apply(lambda col: col.notna() if pd.api.types.is_numeric_dtype(col)
                    else col.notna() & col.astype("string").str.strip().ne("").fillna(False).astype(bool))


def heading_rows(df: pd.DataFrame, name: str) -> pd.Series:
    """Mark section headings among the rows where this column is missing.

    A heading is a row whose only content is one piece of text, in a table where
    rows normally have several values. It isn't a record, so it must not be filled.
    """
    headings = pd.Series(False, index=df.index)
    empty = df[df[name].isna()]
    if empty.empty or df.notna().sum(axis=1).median() < 3:
        return headings
    filled = has_data(empty)
    single = empty[filled.sum(axis=1) == 1]
    is_text = single.apply(lambda row: isinstance(row[filled.loc[row.name]].iloc[0], str), axis=1)
    headings[single.index[is_text.astype(bool)] if len(single) else []] = True
    return headings


def resolve_step(df: pd.DataFrame, step: Step) -> list[Step]:
    """Name the columns that "drop empty columns" removes, so the preview can list them."""
    if step.op != "drop_empty_columns":
        return [step]
    filled = has_data(df).any()
    return [Step(op="drop_columns", column=name) for name in df.columns if not filled[name]]


def apply_step(df: pd.DataFrame, step: Step) -> pd.DataFrame:
    before = df
    df = df.copy()

    # these two can work on the whole table
    if step.op == "drop_duplicates":
        return df.drop_duplicates()
    if step.op == "drop_missing" and step.column is None:
        return df.dropna()
    if step.op == "drop_empty_columns":
        return df.loc[:, has_data(df).any()]
    if step.op == "drop_empty_rows":
        return df[has_data(df).any(axis=1)]

    name = step.column
    if name not in df.columns:
        raise ValueError(f"There is no column named '{name}', so nothing was changed.")
    col = df[name]
    is_number = pd.api.types.is_numeric_dtype(col)
    is_date = pd.api.types.is_datetime64_any_dtype(col)
    # Excel columns can mix numbers and text, so compare those as text
    comparable = col if is_number or is_date else col.map(as_text, na_action="ignore")

    if step.op == "drop_missing":
        df = df.dropna(subset=[name])

    elif step.op == "fill_missing":
        if step.method in ("mean", "median"):
            if not is_number:
                raise ValueError(f"{name} is not numeric.")
            df[name] = col.fillna(col.mean() if step.method == "mean" else col.median())
        elif step.method == "mode":
            if col.mode().empty:
                raise ValueError(f"{name} is completely empty.")
            df[name] = col.fillna(col.mode()[0])
        elif step.method == "value":
            df[name] = col.fillna(match_type(col, step.value))
        elif step.method == "forward":
            df[name] = col.ffill()
        else:
            raise ValueError("No fill method given.")
        df[name] = df[name].mask(heading_rows(before, name), col)

    elif step.op == "convert_type":
        if step.to == "number":
            df[name] = parse_number(col)
        elif step.to == "date":
            if is_number:
                raise ValueError(f"{name} holds numbers, not written dates.")
            df[name] = parse_date(col, step.day_first)
        else:
            raise ValueError("No target type given.")

    elif step.op == "filter_rows":  # keeps the matching rows
        checks = {"==": comparable.eq, "!=": comparable.ne, ">": comparable.gt,
                  ">=": comparable.ge, "<": comparable.lt, "<=": comparable.le}
        if step.operator not in checks:
            raise ValueError("No operator given.")
        if step.operator not in ("==", "!=") and not (is_number or is_date):
            raise ValueError(f"{name} is text. Convert it to a number or date before using "
                             f"{step.operator}.")
        df = df[checks[step.operator](match_type(col, step.value))]

    elif step.op == "drop_columns":
        df = df.drop(columns=name)

    elif step.op == "rename":
        if not step.new_name or step.new_name in df.columns:
            raise ValueError("The new name is empty or already used.")
        df = df.rename(columns={name: step.new_name})

    elif step.op == "sort":
        df = df.sort_values(name, ascending=step.ascending is not False)

    elif step.op == "trim_text":
        df[name] = col.map(lambda v: (v.strip() or None) if isinstance(v, str) else v)

    elif step.op == "replace_value":
        old = match_type(col, step.old_value)
        df[name] = col.mask(comparable.eq(old), match_type(col, step.value))

    elif step.op == "cap_outliers":
        if not is_number:
            raise ValueError(f"{name} is not numeric.")
        q1, q3 = col.quantile(0.25), col.quantile(0.75)
        margin = 1.5 * (q3 - q1)
        df[name] = col.astype(float).clip(q1 - margin, q3 + margin)

    elif step.op == "one_hot":
        df = pd.get_dummies(df, columns=[name], dtype=int)

    return df


def step_warnings(before: pd.DataFrame, after: pd.DataFrame, step: Step) -> list[str]:
    """Describe values a conversion lost or had to guess, and rows a fill left alone."""
    if step.op == "fill_missing":
        headings = before[heading_rows(before, step.column)]
        if headings.empty:
            return []
        names = [next(v for v in row if isinstance(v, str) and v.strip())
                 for row in headings.head(3).itertuples(index=False)]
        examples = ", ".join(f"`{name}`" for name in names)
        return [f"{step.column}: {len(headings)} empty cells were not filled because their rows "
                f"look like section headings, e.g. {examples}"]
    if step.op != "convert_type":
        return []
    old, new = before[step.column], after[step.column]
    warnings = []
    had_value = old.notna() & old.astype("string").str.strip().ne("").fillna(False).astype(bool)
    lost = old[had_value & new.isna()]
    if len(lost):
        examples = ", ".join(f"`{value}`" for value in lost.astype(str).unique()[:3])
        warnings.append(f"{step.column}: {len(lost)} of {int(had_value.sum())} values could not "
                        f"be read as a {step.to} and became empty, e.g. {examples}")
    if step.to == "date" and step.day_first is None and is_ambiguous_date(old):
        warnings.append(f"{step.column}: can't tell day from month, so dates were read as "
                        "month/day/year. Say \"day first\" in your prompt if that's wrong.")
    return warnings
