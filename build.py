import os
import pandas as pd
from detector import (split_transcript, hedge_score, sentiment_score,
                      load_cache, dodge_analysis, dodge_rate, abnormal_return)

OUT = "data/results.csv"
df = pd.read_parquet("data/sample.parquet")  # test on 5 first!
cache = load_cache()

rows = []
if os.path.exists(OUT):
    rows = pd.read_csv(OUT).to_dict("records")
done = {r["call_id"] for r in rows}

for i in range(len(df)):
    ticker = df["ticker"].iloc[i]
    call_date = df["call_date"].iloc[i]
    call_id = f"{ticker}_{call_date:%Y-%m-%d}"
    if call_id in done:
        continue

    remarks, qa = split_transcript(df["transcript"].iloc[i])
    # Skip calls with no Q&A or a suspicious split
    if not qa or not (0.10 < len(remarks) / (len(remarks) + len(qa)) < 0.90):
        print(f"{i + 1}/{len(df)} {call_id}: bad split, skipped")
        continue

    try:
        items = dodge_analysis(qa, call_id, cache)
        rows.append({
            "call_id": call_id,
            "ticker": ticker,
            "call_date": call_date,
            "remarks_hedge": hedge_score(remarks),
            "qa_hedge": hedge_score(qa),
            "remarks_sentiment": sentiment_score(remarks),
            "qa_sentiment": sentiment_score(qa),
            "dodge_rate": dodge_rate(items),
            "abnormal_return": abnormal_return(ticker, call_date)
        })
    except Exception as e:
        print(f"{i + 1}/{len(df)} {call_id}: error {e}, skipped")
        continue

    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"{i + 1}/{len(df)} {call_id} done")

print("Finished:", len(rows), "calls saved to", OUT)



