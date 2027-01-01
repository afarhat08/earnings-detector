import html
import pandas as pd
import plotly.express as px
import streamlit as st
from detector import split_transcript, HEDGE_PATTERN, add_suspicion, load_cache

st.set_page_config(page_title="Earnings Call Lie Detector", layout="wide")
st.title("Earnings Call Lie Detector")
st.caption("Scores hedging, tone and dodged questions on earnings calls, "
           "then checks how the stock moved vs. the market.")

# ---- Load data ----
results = pd.read_csv("data/results.csv").dropna(subset=["abnormal_return"])
results = add_suspicion(results).sort_values("suspicion", ascending=False)
calls = pd.read_parquet("data/sample.parquet")
calls["call_id"] = calls["ticker"] + "_" + calls["call_date"].dt.strftime("%Y-%m-%d")
cache = load_cache()

# ---- Pick a call ----
choice = st.selectbox("Pick a call (most suspicious first)", results["call_id"])
row = results[results["call_id"] == choice].iloc[0]
text = calls[calls["call_id"] == choice]["transcript"].iloc[0]
remarks, qa = split_transcript(text)

# ---- Score cards ----
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Suspicion Score", f"{row['suspicion']:.2f}")
c2.metric("Q&A hedges / 1,000 words", f"{row['qa_hedge']:.1f}")
c3.metric("Tone: script → Q&A", f"{row['remarks_sentiment']:+.2f} → {row['qa_sentiment']:+.2f}")
dodge = row["dodge_rate"]
c4.metric("Dodge rate", "n/a" if pd.isna(dodge) else f"{dodge:.0%}")
c5.metric("Stock vs. market", f"{row['abnormal_return'] * 100:+.1f}%")

# ---- Transcript and judged questions ----
left, right = st.columns([3, 2])
with left:
    st.subheader("Q&A transcript (hedges highlighted)")
    safe = html.escape(qa[:20000], quote=False).replace("$", "&#36;")
    marked = HEDGE_PATTERN.sub(lambda m: f"<mark>{m.group(0)}</mark>", safe)
    st.markdown(
        f"<div style='height:500px; overflow-y:scroll; white-space:pre-wrap; "
        f"font-size:0.9rem'>{marked}</div>",
        unsafe_allow_html=True,
    )
with right:
    st.subheader("Analyst questions, judged by Gemini")
    icons = {"answered": "✅", "partial": "🟡", "dodged": "🚩"}
    items = cache.get(choice, [])
    if not items:
        st.write("No judged questions for this call.")
    for item in items:
        icon = icons.get(item.get("verdict"), "•")
        q = item.get("question", "").replace("$", "\\$")
        a = item.get("answer", "").replace("$", "\\$")
        reason = item.get("reason", "").replace("$", "\\$")
        st.markdown(f"{icon} **Q:** {q}  \n**A:** {a}  \n_{reason}_")

# ---- Backtest ----
st.divider()
st.subheader(f"Does suspicion predict the stock move? ({len(results)} calls)")
g1, g2 = st.columns([2, 1])
with g1:
    fig = px.scatter(results, x="suspicion", y="abnormal_return", hover_data=["call_id"],
                     labels={"suspicion": "Suspicion Score",
                             "abnormal_return": "Stock return vs. market"})
    fig.add_scatter(x=[row["suspicion"]], y=[row["abnormal_return"]], mode="markers",
                    marker=dict(size=16, color="red"), name="This call")
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig)
with g2:
    groups = pd.qcut(results["suspicion"], 3, labels=["Low", "Medium", "High"])
    avg = results.groupby(groups, observed=True)["abnormal_return"].mean() * 100
    st.write("**Average move vs. market, by suspicion**")
    st.bar_chart(avg)
    corr = results["suspicion"].corr(results["abnormal_return"])
    st.write(f"Correlation: **{corr:+.2f}** (significance cutoff ±{2 / len(results) ** 0.5:.2f})")

with st.expander("How it works"):
    st.markdown(
        "- **Hedging:** hedge words per 1,000 words in the Q&A\n"
        "- **Tone:** FinBERT sentiment of the scripted remarks vs. the live Q&A\n"
        "- **Dodges:** Gemini judges whether up to 5 analyst questions were answered\n"
        "- **Suspicion Score:** average of the z-scored signals\n"
        "- **Stock move:** return from the close before the call to the close after, "
        "minus the S&P 500 (SPY)"
    )