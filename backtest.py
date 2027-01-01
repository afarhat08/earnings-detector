import pandas as pd
import plotly.express as px
from detector import add_suspicion

# 1. Load results and keep calls with price data
df = pd.read_csv("data/results.csv").dropna(subset=["abnormal_return"])
df = add_suspicion(df)
print("Calls with price data:", len(df))

signals = ["suspicion", "qa_hedge", "qa_sentiment", "sentiment_gap", "dodge_rate"]

# 2a. Regular (Pearson) correlation with the stock's move vs. the market
print("\nCorrelation with abnormal return:")
for col in signals:
    print(f"{col:>15}: {df[col].corr(df['abnormal_return']):+.3f}")

# 2b. Rank (Spearman) correlation: same thing on ranks, so outliers can't dominate
print("\nRank (Spearman) correlation with abnormal return:")
for col in signals:
    print(f"{col:>15}: {df[col].rank().corr(df['abnormal_return'].rank()):+.3f}")

# Rule of thumb: correlations beyond this are unlikely to be luck
print(f"\nSignificance cutoff (2 / sqrt(n)): +/-{2 / len(df) ** 0.5:.3f}")

# 3. Average move for low / medium / high suspicion thirds
df["group"] = pd.qcut(df["suspicion"], 3, labels=["Low", "Medium", "High"])
print("\nAverage stock move vs. market (%) by suspicion group:")
print((df.groupby("group", observed=True)["abnormal_return"].mean() * 100).round(2))

# 4. Most and least suspicious calls
cols = ["call_id", "suspicion", "abnormal_return"]
print("\nMost suspicious calls:")
print(df.sort_values("suspicion", ascending=False)[cols].head(5).to_string(index=False))
print("\nLeast suspicious calls:")
print(df.sort_values("suspicion")[cols].head(5).to_string(index=False))

# 5. Demo call candidates: high suspicion AND a big drop
high = df[df["group"] == "High"]
print("\nHigh-suspicion calls with the biggest drops:")
print(high.sort_values("abnormal_return")[cols].head(5).to_string(index=False))

# 6. Scatter plot (opens in your browser)
fig = px.scatter(df, x="suspicion", y="abnormal_return", hover_data=["call_id"],
                 labels={"suspicion": "Suspicion Score",
                         "abnormal_return": "Stock return vs. market"})
fig.show()