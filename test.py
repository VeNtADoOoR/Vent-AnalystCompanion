from process import profile, load_data

with open("tobi.csv", "rb") as f:
    df = load_data(f, "test.csv")
print(profile(df))
print("Duplicates:", df.duplicated().sum())