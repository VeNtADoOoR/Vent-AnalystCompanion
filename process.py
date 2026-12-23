import pandas as pd

def load_data(file, name: str) -> pd.DataFrame:
    if name.lower().endswith(".csv"):
        try:
            df = pd.read_csv(file, sep=None, engine="python", encoding="utf-8-sig")
        except UnicodeDecodeError:
            file.seek(0)
            df = pd.read_csv(file, sep=None, engine="python", encoding="latin-1")
    else:
        df = pd.read_excel(file)
    df.columns = df.columns.astype(str)
    return df

def profile(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "column": df.columns,
        "type": df.dtypes.astype(str).values,
        "missing": df.isna().sum().values,
        "missing_%": (df.isna().mean() * 100).round(1).values,
        "unique": df.nunique().values,
    })