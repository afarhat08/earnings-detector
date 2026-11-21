from detector import split_transcript, hedge_score
import pandas as pd


# Part 1: made-up sentences
confident = "Revenue grew by 20 percent and we raised guidance."   # write a confident sentence
hedgy = "Revenue grew approximately 20 percent and is project to possibly grow by up to 60 percent."       # write one full of hedges
print("confident:", hedge_score(confident))
print("hedgy:", hedge_score(hedgy))

# Part 2: real calls
df = pd.read_parquet("data/sample.parquet")
for i in range(5):
    text = df["transcript"].iloc[i]
    ticker = df["ticker"].iloc[i]     
    remarks, qa = split_transcript(text)
    print(ticker, hedge_score(remarks), hedge_score(qa))

from detector import sentiment_score

remarks, qa = split_transcript(df["transcript"].iloc[0])
print("remarks sentiment:", sentiment_score(remarks))
print("Q&A sentiment:", sentiment_score(qa))