from detector import split_transcript, dodge_analysis, dodge_rate, load_cache
import pandas as pd

df = pd.read_parquet("data/sample.parquet")

remarks, qa = split_transcript(df["transcript"].iloc[0])

items = dodge_analysis(qa, "test_call", (load_cache()))

for item in items:
	print(item['verdict'])
	print(item['question'])

print(dodge_rate(items))

# Check 1: read the Joybird answer yourself
spot = qa.find("Joybird")
print("\n===== JOYBIRD EXCHANGE =====")
print(qa[spot - 200 : spot + 1500])

# Check 2: try a different call
remarks3, qa3 = split_transcript(df["transcript"].iloc[3])
items3 = dodge_analysis(qa3, "test_call_3", load_cache())
print("\n===== CALL 3 =====")
for item in items3:
    print(item["verdict"], "-", item["question"])
print("dodge rate:", dodge_rate(items3))