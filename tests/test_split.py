import pandas as pd
from detector import split_transcript

df = pd.read_parquet("data/sample.parquet")
fractions, failed, old = [], [], 0
for i, text in enumerate(df["transcript"]):
    if "prepared remarks:" in text.lower():
        old += 1
    remarks, qa = split_transcript(text)
    if qa:
        fractions.append(len(remarks) / (len(remarks) + len(qa)))
    else:
        failed.append(i)

print(f"Old format: {old}, new format: {len(df) - old}")
print(f"Found a Q&A in {len(fractions)} of {len(df)} calls")
print("Where the Q&A starts (fraction of the way through the call):")
print(pd.Series(fractions).describe().round(2))

for i in [0, 1, 2]:
    remarks, qa = split_transcript(df["transcript"].iloc[i])
    print(f"\n===== CALL {i}: {df['ticker'].iloc[i]} =====")
    print("START OF REMARKS:", remarks[:200])
    print("--- END OF REMARKS:", remarks[-200:])
    print("--- START OF Q&A:", qa[:300])

if failed:
    i = failed[0]
    print(f"\n===== A CALL WITH NO Q&A FOUND: {df['ticker'].iloc[i]} =====")
    print(split_transcript(df["transcript"].iloc[i])[0][:1500])