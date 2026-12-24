from process import load_data
from transform import apply_step, step_warnings
from planner import make_plan

with open("tobi.csv", "rb") as f:
    df = load_data(f, "test.csv")

columns = df.dtypes.astype(str).to_dict()
request = input("What should I do? ")
plan = make_plan(request, columns)

for step in plan.steps:
    rows_before = len(df)
    missing_before = df.isna().sum().sum()
    before = df
    df = apply_step(df, step)
    print(step.model_dump(exclude_none=True))
    print(f"  rows: {rows_before} -> {len(df)}, "
          f"missing: {missing_before} -> {df.isna().sum().sum()}")
    for warning in step_warnings(before, df, step):
        print(f"  warning: {warning}")

print(df)