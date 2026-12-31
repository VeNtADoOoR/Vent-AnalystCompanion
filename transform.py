from typing import Literal, Optional
import pandas as pd
from pydantic import BaseModel
from convert import is_ambiguous_date, parse_date, parse_number
from formula import calculate, used_columns


class Step(BaseModel):
    op: Literal["drop_duplicates", "drop_missing", "fill_missing", "convert_type",
                "filter_rows", "drop_columns", "rename", "sort", "trim_text",
                "replace_value", "cap_outliers", "one_hot",
                "drop_empty_columns", "drop_empty_rows", "calculate",
                "remove_rows", "drop_headings"]
    column: Optional[str] = None
    to: Optional[Literal["number", "date"]] = None
    day_first: Optional[bool] = None
    method: Optional[Literal["mean", "median", "mode", "value", "forward"]] = None
    group_by: Optional[list[str]] = None
    operator: Optional[Literal["==", "!=", ">", ">=", "<", "<="]] = None
    value: Optional[float | str] = None
    old_value: Optional[float | str] = None
    new_name: Optional[str] = None
    formula: Optional[str] = None
    only_missing: Optional[bool] = None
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
        try:
            return float(value)
        except ValueError:
            raise ValueError(f"{col.name} holds numbers, but '{value}' is not a number.") from None
    if pd.api.types.is_datetime64_any_dtype(col):
        return pd.to_datetime(value)
    return as_text(value)


def has_data(df: pd.DataFrame) -> pd.DataFrame:
    """Mark the cells that hold something; text made only of spaces doesn't count."""
    return df.apply(lambda col: col.notna() if pd.api.types.is_numeric_dtype(col)
                    else col.notna() & col.astype("string").str.strip().ne("").fillna(False).astype(bool))


def heading_rows(df: pd.DataFrame, name: str | None = None) -> pd.Series:
    """Mark section headings, only looking at rows where column `name` is missing if given.

    A heading is a row whose only content is one piece of text, in a table where
    rows normally have several values. It isn't a record.
    """
    headings = pd.Series(False, index=df.index)
    empty = df if name is None else df[df[name].isna()]
    counts = df.notna().sum(axis=1)
    records = counts[counts >= 2]
    # If most rows hold a single value, that's how the records look, not headings
    if empty.empty or records.empty or records.median() < 3 or (counts == 1).sum() > len(records):
        return headings
    filled = has_data(empty)
    single = empty[filled.sum(axis=1) == 1]
    is_text = single.apply(lambda row: isinstance(row[filled.loc[row.name]].iloc[0], str), axis=1)
    headings[single.index[is_text.astype(bool)] if len(single) else []] = True
    return headings


def group_fill(df: pd.DataFrame, step: Step) -> pd.Series:
    """The value each row would be filled with, using only rows of the same group.

    It is missing where the row has no group, or the group has no value to use.
    """
    for key in step.group_by:
        if key not in df.columns:
            raise ValueError(f"There is no column named '{key}' to group by, so nothing was changed.")
        if key == step.column:
            raise ValueError(f"{key} can't be filled using itself as the group.")
    groups = df.groupby([df[key] for key in step.group_by])[step.column]
    if step.method in ("mean", "median"):
        return groups.transform(step.method)
    if step.method == "mode":
        return groups.transform(lambda values: None if values.mode().empty else values.mode().iloc[0])
    if step.method == "forward":
        return groups.ffill()
    raise ValueError("Filling by group needs the mean, median, mode or forward method.")


def heading_names(df: pd.DataFrame, limit: int) -> str:
    names = [next(v for v in row if isinstance(v, str) and v.strip())
             for row in df.head(limit).itertuples(index=False)]
    return ", ".join(f"`{name}`" for name in names)


# What to say when one of these operations finds nothing to remove
NOTHING_FOUND = {"drop_empty_columns": "There are no fully empty columns, so nothing was changed.",
                 "drop_headings": "There are no section heading rows, so nothing was changed."}


def resolve_step(df: pd.DataFrame, step: Step) -> list[Step]:
    """Turn a step into what it does to this data: nothing, itself, or one step per column."""
    if step.op == "drop_headings":
        return [step] if heading_rows(df).any() else []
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
    if step.op == "drop_headings":
        return df[~heading_rows(df)]
    if step.op == "calculate":   # the column can be new
        if not step.column or not step.formula:
            raise ValueError("A calculation needs a column and a formula.")
        result = calculate(df, step.formula)
        if step.only_missing and step.column in df.columns:
            if not pd.api.types.is_numeric_dtype(df[step.column]):
                raise ValueError(f"{step.column} is not numeric. Convert it to a number first.")
            result = df[step.column].fillna(result)
        df[step.column] = result
        return df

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
        if step.group_by:
            df[name] = col.fillna(group_fill(before, step))
        elif step.method in ("mean", "median"):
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

    elif step.op in ("filter_rows", "remove_rows"):  # keep or remove the matching rows
        checks = {"==": comparable.eq, "!=": comparable.ne, ">": comparable.gt,
                  ">=": comparable.ge, "<": comparable.lt, "<=": comparable.le}
        if step.operator not in checks:
            raise ValueError("No operator given.")
        if step.operator not in ("==", "!=") and not (is_number or is_date):
            raise ValueError(f"{name} is text. Convert it to a number or date before using "
                             f"{step.operator}.")
        matches = checks[step.operator](match_type(col, step.value))
        df = df[matches if step.op == "filter_rows" else ~matches]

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


def _unfilled_groups(before, after, step, is_heading) -> list[str]:
    """Explain the cells a grouped fill had to leave empty."""
    left = before.loc[after[step.column].isna() & ~is_heading, step.group_by]
    no_group = left.isna().any(axis=1)
    label = " and ".join(step.group_by)
    warnings = []
    if no_group.any():
        warnings.append(f"{step.column}: {int(no_group.sum())} empty cells were not filled because "
                        f"their {label} is missing")
    if (~no_group).any():
        names = left[~no_group].astype(str).agg(" / ".join, axis=1)
        examples = ", ".join(f"`{name}`" for name in names.unique()[:3])
        reason = ("there is no earlier value to copy" if step.method == "forward"
                  else "there are no values to use")
        warnings.append(f"{step.column}: {len(names)} empty cells were not filled because {reason} "
                        f"for that {label}, e.g. {examples}")
    return warnings


def _calculation_warnings(before, after, step) -> list[str]:
    name, warnings = step.column, []
    if name in before.columns and not step.only_missing:
        replaced = int((before[name].notna() & (before[name] != after[name])).sum())
        if replaced:
            warnings.append(f"{name}: {replaced} existing values would be replaced")
    empty = after[name].isna()
    no_input = before[used_columns(step.formula, before.columns)].isna().any(axis=1)
    if (empty & no_input).any():
        warnings.append(f"{name}: {int((empty & no_input).sum())} rows have no result because "
                        "a value used in the formula is missing")
    if (empty & ~no_input).any():
        warnings.append(f"{name}: {int((empty & ~no_input).sum())} rows have no result because "
                        "the formula divides by zero there")
    return warnings


def step_warnings(before: pd.DataFrame, after: pd.DataFrame, step: Step) -> list[str]:
    """Describe values a conversion lost or had to guess, and rows a fill left alone."""
    if step.op == "fill_missing":
        is_heading = heading_rows(before, step.column)
        warnings = _unfilled_groups(before, after, step, is_heading) if step.group_by else []
        headings = before[is_heading]
        if headings.empty:
            return warnings
        examples = heading_names(headings, 3)
        return [f"{step.column}: {len(headings)} empty cells were not filled because their rows "
                f"look like section headings, e.g. {examples}", *warnings]
    if step.op == "drop_headings":
        headings = before[heading_rows(before)]
        more = f" and {len(headings) - 20} more" if len(headings) > 20 else ""
        return [f"{len(headings)} heading rows would be removed: {heading_names(headings, 20)}{more}. "
                "If their text isn't in another column, that information is lost."]
    if step.op == "calculate":
        return _calculation_warnings(before, after, step)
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
