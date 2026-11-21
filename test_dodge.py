from detector import split_transcript, dodge_analysis, dodge_rate, load_cache
import pandas as pd

df = pd.read_parquet("data/sample.parquet")

remarks, qa = split_transcript(df["transcript"].iloc[0])

items = dodge_analysis(qa, "test_call", (load_cache()))

for item in items:
	print(item['verdict'])
	print(item['question'])

print(dodge_rate(items))
