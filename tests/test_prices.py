from detector import abnormal_return
import pandas as pd

df = pd.read_parquet("data/sample.parquet")

for i in range(5):
	ticker = df["ticker"].iloc[i]   
	call_date = df["call_date"].iloc[i]
	print(ticker, call_date, abnormal_return(ticker, call_date)) 