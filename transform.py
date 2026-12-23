from typing import Literal, Optional
import pandas as pd
from pydantic import BaseModel

class Step(BaseModel):
    op: Literal["drop_duplicates", "convert_type", "fill_missing",
                "filter_rows", "drop_columns", "rename"]
    column: Optional[str] = None
    to: Optional[Literal["number"]] = None
    method: Optional[Literal["median", "mode"]] = None
    operator: Optional[Literal["==", "!=", ">", "<"]] = None
    value: Optional[float | str] = None
    new_name: Optional[str] = None

def apply_step(df: pd.DataFrame, step: Step) -> pd.DataFrame:
    df = df.copy()

    if step.op == "drop_duplicates":
        return df.drop_duplicates()

    if step.column not in df.columns:
        raise ValueError(f"Unknown column: {step.column}")

    if step.op == "convert_type" and step.to == "number":
        df[step.column] = pd.to_numeric(df[step.column], errors="coerce")

    if step.op == "fill_missing":
        col = df[step.column]
        if step.method == "median":
            df[step.column] = col.fillna(col.median())
        elif step.method == "mode":
            df[step.column] = col.fillna(col.mode()[0])

    if step.op == "filter_rows":   # keeps the matching rows
        col = df[step.column]
        checks = {"==": col.eq, "!=": col.ne, ">": col.gt, "<": col.lt}
        df = df[checks[step.operator](step.value)]

    if step.op == "drop_columns":
        df = df.drop(columns=step.column)

    if step.op == "rename":
        df = df.rename(columns={step.column: step.new_name})
        
    return df