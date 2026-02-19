import pandas as pd

print("📂 Loading parquet file...")

df = pd.read_parquet("data/cleaned/embedded_sinhala.parquet")
print("✔ Rows:", len(df))
print(df.head())
 