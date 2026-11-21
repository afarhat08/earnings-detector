import pandas as pd
import yfinance as yf
from transformers import pipeline

print("pandas OK", pd.__version__)

prices = yf.Ticker("AAPL").history(period="5d")
print(prices[["Close"]])

finbert = pipeline("text-classification", model="ProsusAI/finbert")
print(finbert("Revenue grew 20% and margins expanded."))
print(finbert("We expect significant headwinds and declining demand."))