import pandas as pd

df = pd.read_parquet("data/transcripts_clean.parquet")

print("Rows, columns:", df.shape)
print(df.columns.tolist())
print(df.head())

df["call_date"] = pd.to_datetime(df["call_date"], errors="coerce")
df = df.dropna(subset=["ticker", "call_date", "transcript"])
print("Date range:", df["call_date"].min(), "to", df["call_date"].max())

print(df["transcript"].iloc[0][:3000])

sample = df.sample(n=300, random_state=42).reset_index(drop=True)
sample.to_parquet("data/sample.parquet")
print("Saved", len(sample), "calls to data/sample.parquet")