import pandas as pd
from planner import make_plan
from transform import apply_step

def run_auto(df, goal):
    info = {c: {"type": str(df[c].dtype),
                "missing": int(df[c].isna().sum()),
                "numeric_share": round(float(pd.to_numeric(df[c], errors="coerce").notna().sum()
                                             / max(df[c].count(), 1)), 2)}
            for c in df.columns}
    request = (f"Clean this dataset for this goal: {goal}. "
               f"Duplicate rows: {int(df.duplicated().sum())}. "
               "Convert types before filling. Don't remove columns or filter rows "
               "unless the goal asks for it.")
    report = []
    for step in make_plan(request, info).steps:
        try:
            new = apply_step(df, step)
        except Exception as error:
            report.append(f"Skipped {step.op} ({step.column}): {error}")
            continue
        report.append(f"{step.op} ({step.column or 'table'}): "
                      f"rows {len(df)} → {len(new)}, "
                      f"columns {df.shape[1]} → {new.shape[1]}, "
                      f"missing {df.isna().sum().sum()} → {new.isna().sum().sum()}")
        df = new
    return df, report