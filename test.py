from process import load_data
from transform import Step, apply_step

with open("tobi.csv", "rb") as f:
    df = load_data(f, "test.csv")

df = apply_step(df, Step(op="drop_duplicates"))
df = apply_step(df, Step(op="convert_type", column="age", to="number"))
print(df)
print(df.dtypes)