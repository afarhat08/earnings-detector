import pandas as pd

df = pd.read_parquet("data/transcripts_clean.parquet")

print("Rows, columns:", df.shape)
print(df.columns.tolist())
print(df.head())

df["call_date"] = pd.to_datetime(df["call_date"], errors="coerce")
df = df.dropna(subset=["ticker", "call_date", "transcript"])
print("Date range:", df["call_date"].min(), "to", df["call_date"].max())

print(df["transcript"].iloc[0][:3000])

from detector import header_info

keep = []          # True/False for each row
new_dates = []     # header date for each row (None if not kept)
for i in range(len(df)):
    text = df["transcript"].iloc[i]
    h_ticker, h_date = header_info(text)
    if h_ticker is not None and h_ticker == df["ticker"].iloc[i]:
        keep.append(True)
        new_dates.append(h_date)
    else:
        keep.append(False)
        new_dates.append(None)


df["call_date"] = pd.to_datetime(new_dates)
df = df[keep]
print("Rows with a verified header:", len(df))


sample = df.sample(n=300, random_state=42).reset_index(drop=True)
sample.to_parquet("data/sample.parquet")
print("Saved", len(sample), "calls to data/sample.parquet")