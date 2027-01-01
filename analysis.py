"""Carry out an analysis and describe it. Every number comes from here, never from the model."""
from dataclasses import dataclass, field
from io import BytesIO
import re
from typing import Literal, Optional

import openpyxl
import pandas as pd
from openpyxl.styles import Font
from pandas.api.types import is_datetime64_any_dtype, is_numeric_dtype
from pydantic import BaseModel

from convert import is_ambiguous_date, parse_date, parse_number
from formula import calculate, used_columns
from transform import Step, apply_step, heading_rows

FREQUENCIES = {"day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}
AGGREGATES = {"sum": "Total", "mean": "Average", "median": "Median", "min": "Lowest", "max": "Highest",
              "count_distinct": "Number of different", "count_rows": "Number of rows"}


class Condition(BaseModel):
    column: str
    operator: Literal["==", "!=", ">", ">=", "<", "<="]
    value: float | str


class Analysis(BaseModel):
    kind: Literal["summary", "trend", "growth"]
    title: str
    aggregate: Literal["sum", "mean", "median", "min", "max", "count_distinct", "count_rows"]
    measure: str = ""
    group_by: list[str] = []
    date: Optional[str] = None
    period: Optional[Literal["day", "week", "month", "quarter", "year"]] = None
    filters: list[Condition] = []
    order: Literal["highest_first", "lowest_first"] = "highest_first"
    limit: Optional[int] = None


@dataclass
class Result:
    title: str
    table: pd.DataFrame
    findings: list[str]
    steps: list[str]
    notes: list[str] = field(default_factory=list)


def kind_of(col: pd.Series) -> str:
    """number, date or text, looking at the values because files often store both as text."""
    if is_numeric_dtype(col):
        return "number"
    if is_datetime64_any_dtype(col):
        return "date"
    values = col.dropna()
    values = values.sample(min(len(values), 500), random_state=0)
    if len(values):
        if parse_date(values).notna().mean() >= 0.9:
            return "date"
        if parse_number(values).notna().mean() >= 0.9:
            return "number"
    return "text"


def describe_columns(df: pd.DataFrame) -> dict:
    """A short description of each column for the model."""
    described = {}
    for name in df.columns:
        col, kind = df[name].dropna(), kind_of(df[name])
        text = kind
        if len(col) and len(df.columns) <= 40:
            if kind == "text":
                examples = ", ".join(str(v)[:25] for v in col.unique()[:3])
                text += f", {col.nunique()} different values, e.g. {examples}"
            else:
                values = (parse_date(col) if kind == "date" else parse_number(col)).dropna()
                low, high = values.min(), values.max()
                text += f", {low:%Y-%m-%d} to {high:%Y-%m-%d}" if kind == "date" else f", {low:g} to {high:g}"
        described[name] = text
    return described


def _number(value) -> str:
    return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.2f}"


def _change(first, last) -> str:
    text = f"{'+' if last >= first else '-'}{_number(abs(last - first))}"
    return f"{text} ({(last - first) / abs(first):+.1%})" if first else text


def _percent(change, base):
    return (change / base.abs() * 100).where(base != 0).round(1)


def _label(row, columns) -> str:
    return " / ".join(str(row[c]) for c in columns)


def run_analysis(df: pd.DataFrame, plan: Analysis) -> Result:
    """Work on a copy, so the cleaned data never changes."""
    steps, notes = [], []
    is_dated = plan.kind != "summary"
    if is_dated and not (plan.date and plan.period):
        raise ValueError("A change over time needs a date column and a period.")
    if is_dated and plan.date not in df.columns and not any(kind_of(df[c]) == "date" for c in df):
        raise ValueError("This data has no column with dates, so a change over time can't be measured.")
    if plan.kind == "growth" and not plan.group_by:
        plan = plan.model_copy(update={"kind": "trend"})   # show every period, not just two
    for name in [*plan.group_by, *([plan.date] if is_dated else []), *(c.column for c in plan.filters)]:
        if name not in df.columns:
            raise ValueError(f"There is no column named '{name}'.")

    headings = heading_rows(df)
    data = df[~headings].copy()
    if headings.any():
        steps.append(f"Left out {int(headings.sum())} section heading rows")

    def convert(name, kind):
        col = data[name]
        if (is_numeric_dtype(col) and kind == "number") or (is_datetime64_any_dtype(col) and kind == "date"):
            return
        new = parse_number(col) if kind == "number" else parse_date(col)
        lost = int((col.notna() & new.isna()).sum())
        if lost:
            notes.append(f"{lost} values in {name} could not be read as a {kind} and were ignored")
        if kind == "date" and is_ambiguous_date(col):
            notes.append(f"{name} doesn't show whether the day or month comes first; month first was "
                         "assumed. If that's wrong, convert it in the cleaning section first")
        data[name] = new
        steps.append(f"Read {name} as {kind}s")

    for condition in plan.filters:
        name = condition.column
        if condition.operator not in ("==", "!=") and kind_of(data[name]) != "text":
            convert(name, kind_of(data[name]))
        data = apply_step(data, Step(op="filter_rows", **condition.model_dump()))
        value = _number(condition.value) if isinstance(condition.value, float) else condition.value
        steps.append(f"Kept only rows where {name} {condition.operator} {value}")

    # The value being measured, one per row
    if plan.aggregate == "count_rows":
        label, values = AGGREGATES["count_rows"], pd.Series(1, index=data.index)
    else:
        columns = used_columns(plan.measure, data.columns) if plan.measure.strip() else []
        if not columns:
            if plan.measure.strip():
                calculate(data, plan.measure)   # names the column that doesn't exist
            raise ValueError("The analysis doesn't say which column to measure.")
        plain = len(columns) == 1 and plan.measure.strip("[] ").lower() == columns[0].strip().lower()
        what = columns[0] if plain else plan.measure.replace("[", "").replace("]", "")
        label = f"{AGGREGATES[plan.aggregate]} {what}"
        if plan.aggregate == "count_distinct":
            if not plain:
                raise ValueError("Only a single column can be counted for different values.")
            values = data[columns[0]]
        else:
            for name in columns:
                if kind_of(data[name]) == "number":
                    convert(name, "number")
            values = calculate(data, plan.measure)
            if not plain:
                steps.append(f"Calculated {what} for each row")

    if is_dated:
        if kind_of(data[plan.date]) != "date":
            raise ValueError(f"{plan.date} doesn't contain dates.")
        convert(plan.date, "date")
        dates = data[plan.date]
        if dates.isna().any():
            notes.append(f"{int(dates.isna().sum())} rows without a {plan.date} were left out")

    work = pd.DataFrame({"value": values})
    groups = list(dict.fromkeys(g for g in plan.group_by if not (is_dated and g == plan.date)))
    for i, name in enumerate(groups):
        work[f"g{i}"] = data[name].astype(object).where(data[name].notna(), "(missing)")
    keys = [f"g{i}" for i in range(len(groups))]
    if is_dated:
        work["period"] = dates.dt.tz_localize(None).dt.to_period(FREQUENCIES[plan.period])
        work = work[work["period"].notna()]
    work = work[work["value"].notna()]
    if work.empty:
        raise ValueError("No rows are left to analyse.")

    how = {"count_rows": "size", "count_distinct": "nunique"}.get(plan.aggregate, plan.aggregate)
    by = [*keys, *(["period"] if is_dated else [])]
    if by:
        table = work.groupby(by, sort=False)["value"].agg(how).reset_index(name=label)
    else:
        table = pd.DataFrame({label: [work["value"].agg("count" if how == "size" else how)]})
    table = table.rename(columns=dict(zip(keys, groups)))
    grouped_by = [*groups, *([f"{plan.period} of {plan.date}"] if is_dated else [])]
    steps.append(f"Worked out the {label[0].lower()}{label[1:]}"
                 + (f" for each {' and '.join(grouped_by)}" if grouped_by else ""))

    name = plan.period.capitalize() if is_dated else None
    if is_dated:
        if name in groups or name == label:
            name = f"{name} (date)"
        table = table.sort_values([*groups, "period"], key=lambda c: c if c.name == "period" else c.astype(str))
        if plan.aggregate in ("sum", "count_rows", "count_distinct"):
            notes += _partial_periods(dates, plan.period)
        present = table["period"].drop_duplicates()
        gaps = (present.max() - present.min()).n + 1 - len(present)
        if gaps:
            notes.append(f"{gaps} {plan.period}s in between have no data")

    if plan.kind == "summary":
        findings = _summary_findings(table, groups, label, plan.aggregate)
        if groups and plan.aggregate in ("sum", "count_rows") and (table[label] >= 0).all() and table[label].sum():
            table["Share %"] = (table[label] / table[label].sum() * 100).round(1)
        sort_by = label
    else:
        growth = _growth(table, groups, label)
        findings = _growth_findings(growth, table, groups, label, plan.period)
        if plan.kind == "growth":
            table, sort_by = growth, "Change %"
            steps.append(f"Compared the first {plan.period} with the last one")
        else:
            previous = (table.groupby(groups, sort=False)[label] if groups else table[label]).shift(1)
            table["Change"] = table[label] - previous
            table["Change %"] = _percent(table["Change"], previous)
            steps.append(f"Compared each {plan.period} with the one before it")
            table, sort_by = table.rename(columns={"period": name}), None
            table[name] = table[name].map(_period_text)

    if sort_by and len(table) > 1:
        table = table.sort_values(sort_by, ascending=plan.order == "lowest_first")
        if plan.limit and 0 < plan.limit < len(table):
            steps.append(f"Kept the {'lowest' if plan.order == 'lowest_first' else 'highest'} {plan.limit}")
            table = table.head(plan.limit)
    return Result(plan.title.strip() or label, table.reset_index(drop=True), findings, steps, notes)


def _period_text(period) -> str:
    return f"{period.start_time:%Y-%m-%d}" if period.freqstr.startswith("W") else str(period)


def _partial_periods(dates, period) -> list[str]:
    """Totals of a period that is only partly covered look too low."""
    first, last = dates.min(), dates.max()
    frequency, notes = FREQUENCIES[period], []
    if period == "day":
        return []
    if first.normalize() > first.to_period(frequency).start_time:
        notes.append(f"The first {period} only has data from {first:%Y-%m-%d}, so its total may look low")
    if last.normalize() < last.to_period(frequency).end_time.normalize():
        notes.append(f"The last {period} only has data until {last:%Y-%m-%d}, so its total may look low")
    return notes


def _growth(table, groups, label):
    """First and last period of each group, with the change between them."""
    ordered = table.sort_values("period")
    if groups:
        edges = ordered.groupby(groups, sort=False)
        first, last = edges.first(), edges.last()
    else:
        first, last = ordered.head(1).reset_index(drop=True), ordered.tail(1).reset_index(drop=True)
    growth = pd.DataFrame({"From": first["period"].map(_period_text), "To": last["period"].map(_period_text),
                           f"First {label}": first[label], f"Last {label}": last[label]})
    single = growth["From"] == growth["To"]
    growth["Change"] = (last[label] - first[label]).mask(single)
    growth["Change %"] = _percent(growth["Change"], first[label])
    return growth.reset_index() if groups else growth


def _growth_findings(growth, table, groups, label, period) -> list[str]:
    compared = growth.dropna(subset=["Change"])
    if compared.empty:
        return [f"There is only one {period} of data, so no change can be measured."]
    before, after = f"First {label}", f"Last {label}"

    def sentence(row, start):
        return (f"{start} went from {_number(row[before])} ({row['From']}) to {_number(row[after])} "
                f"({row['To']}): {_change(row[before], row[after])}.")

    if not groups:
        high, low = table.loc[table[label].idxmax()], table.loc[table[label].idxmin()]
        return [sentence(compared.iloc[0], label),
                f"Highest: {_number(high[label])} in {_period_text(high['period'])}. "
                f"Lowest: {_number(low[label])} in {_period_text(low['period'])}."]
    findings = [f"{int((compared['Change'] > 0).sum())} went up, {int((compared['Change'] < 0).sum())} "
                f"went down and {int((compared['Change'] == 0).sum())} stayed the same."]
    ranked = compared.dropna(subset=["Change %"])
    if (ranked["Change %"] > 0).any():
        row = ranked.loc[ranked["Change %"].idxmax()]
        findings.append("Biggest increase: " + sentence(row, _label(row, groups)))
    if (ranked["Change %"] < 0).any():
        row = ranked.loc[ranked["Change %"].idxmin()]
        findings.append("Biggest decrease: " + sentence(row, _label(row, groups)))
    return findings


def _summary_findings(table, groups, label, aggregate) -> list[str]:
    if not groups:
        return [f"{label}: {_number(table[label].iloc[0])}."]
    high, low = table.loc[table[label].idxmax()], table.loc[table[label].idxmin()]
    findings = [f"Highest: {_label(high, groups)} with {_number(high[label])}.",
                f"Lowest: {_label(low, groups)} with {_number(low[label])}."]
    if aggregate in ("sum", "count_rows"):
        findings.append(f"All together: {_number(table[label].sum())}.")
    return findings if len(table) > 1 else findings[:1]


def report_file(results: list[Result]) -> bytes:
    """One workbook: a summary sheet, then a sheet with the table of each result."""
    wb = openpyxl.Workbook()
    summary = wb.active
    summary.title = "Summary"
    summary.column_dimensions["A"].width = 110

    def put(ws, row, column, value, **font):
        value = None if pd.isna(value) else value
        cell = ws.cell(row, column, value.item() if hasattr(value, "item") else value)
        if isinstance(value, str):
            cell.data_type = "s"   # text such as "=A1" must not become a formula
        if font:
            cell.font = Font(**font)

    line = 1
    for number, result in enumerate(results, start=1):
        put(summary, line, 1, f"{number}. {result.title}", bold=True, size=14)
        for prefix, texts in (("", result.findings), ("How: ", result.steps), ("Note: ", result.notes)):
            for text in texts:
                line += 1
                put(summary, line, 1, prefix + text)
        line += 2

        title = re.sub(r"[\[\]:*?/\\']", " ", f"{number}. {result.title}")[:31].strip()
        ws = wb.create_sheet(title)
        for c, column in enumerate(result.table.columns, start=1):
            put(ws, 1, c, str(column), bold=True)
            ws.column_dimensions[ws.cell(1, c).column_letter].width = max(12, min(40, len(str(column)) + 4))
            for r, value in enumerate(result.table[column], start=2):
                put(ws, r, c, value)
        ws.freeze_panes = "A2"
    output = BytesIO()
    wb.save(output)
    return output.getvalue()
