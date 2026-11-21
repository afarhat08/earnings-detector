import re
import pandas as pd

df = pd.read_parquet("data/sample.parquet")

for i in range(5):
    text = df["transcript"].iloc[i]
    pub = re.search(r'"datePublished":"(\d{4}-\d{2}-\d{2})', text)
    sym = re.search(r'"tickerSymbol":"([A-Z]+ )?([A-Z.]+)"', text)
    print(f"Row {i}")
    print("   dataset ticker / date:", df["ticker"].iloc[i], df["call_date"].iloc[i].date())
    print("   header  ticker / date:", sym.group(2) if sym else None, pub.group(1) if pub else None)
    print("   title:", df["title"].iloc[i])