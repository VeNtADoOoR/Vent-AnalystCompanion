import re
from pandas.api.types import is_numeric_dtype
from convert import parse_date, parse_number
from planner import make_plan
from transform import apply_step

def share(parsed, col):
    return round(float(parsed.notna().sum() / max(col.count(), 1)), 2)

ID_WORDS = {"id", "no", "nr", "num", "number", "code", "key", "sku", "ref", "reference",
            "uuid", "guid", "barcode", "ean", "upc", "zip", "postcode", "phone"}
JOINED_ID = re.compile(r"(customer|client|user|order|invoice|product|item|stock|account|"
                       r"transaction|employee)(id|no|num|number|code)")

def is_identifier(name):
    """True for names like CustomerID, Invoice No or stock_code."""
    words = re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+", str(name))
    return bool(words) and (words[-1].lower() in ID_WORDS
                            or JOINED_ID.fullmatch("".join(words).lower()) is not None)

def reason_to_skip(df, new, step):
    """Auto applies steps without review, so refuse ones that would damage the data."""
    if step.op not in ("convert_type", "fill_missing"):
        return None
    old = df[step.column]
    if step.op == "convert_type":
        if is_numeric_dtype(old) and step.to == "number":
            return None
        if is_identifier(step.column):
            return "it is an identifier, not a quantity"
        text = old.dropna().astype("string").str.strip()
        text = text[text != ""]
        lost = text[new[step.column].reindex(text.index).isna()]
        if lost.str.fullmatch(r"(?=.*[A-Za-z])(?=.*\d)[A-Za-z\d]+").any():
            return "it contains codes that mix letters and digits"
        if step.to == "number" and text.str.fullmatch(r"0\d+").any():
            return "converting would drop leading zeros"
        if len(lost) > len(text) / 2:
            return f"most values can't be read as a {step.to}"
    elif old.isna().any():
        if is_identifier(step.column):
            return "filling would invent identifiers"
        if step.method == "mode" and old.eq(old.mode().iloc[0]).sum() < 0.1 * old.count():
            return "no value is common enough to be a sensible fill"
    return None

def run_auto(df, goal):
    info = {c: {"type": str(df[c].dtype),
                "missing": int(df[c].isna().sum()),
                "identifier": is_identifier(c),
                "numeric_share": share(parse_number(df[c]), df[c]),
                "date_share": 0.0 if is_numeric_dtype(df[c]) else share(parse_date(df[c]), df[c])}
            for c in df.columns}
    request = (f"Clean this dataset for this goal: {goal}. "
               f"Duplicate rows: {int(df.duplicated().sum())}. "
               "Convert types before filling. Don't remove columns or filter rows "
               "unless the goal asks for it. Never convert or fill columns marked identifier.")
    report = []
    for step in make_plan(request, info).steps:
        try:
            new = apply_step(df, step)
            reason = reason_to_skip(df, new, step)
            if reason:
                report.append(f"Left {step.column} unchanged ({step.op}): {reason}.")
                continue
            warnings = step_warnings(df, new, step)
        except Exception as error:
            report.append(f"Skipped {step.op} ({step.column}): {error}")
            continue
        report.append(f"{step.op} ({step.column or 'table'}): "
                      f"rows {len(df)} → {len(new)}, "
                      f"columns {df.shape[1]} → {new.shape[1]}, "
                      f"missing {df.isna().sum().sum()} → {new.isna().sum().sum()}")
        report += [f"Warning: {warning}" for warning in warnings]
        df = new
    return df, report