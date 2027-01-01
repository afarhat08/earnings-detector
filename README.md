# Earnings Call Lie Detector

**Can you tell from *how* executives talk on an earnings call whether the stock will underperform?**

This project scores earnings call transcripts for hedging, tone and evasiveness, then backtests those scores against how each stock moved relative to the market right after the call.

![App screenshot](screenshots/app.png)

## What it does

For each call, the pipeline:

1. **Splits** the transcript into scripted prepared remarks and the live analyst Q&A (handling two different transcript formats)
2. **Scores four signals**
   - **Hedging**: hedge words and phrases ("we believe", "too early to say") per 1,000 words
   - **Tone**: sentence-level sentiment from [FinBERT](https://huggingface.co/ProsusAI/finbert), a language model trained on financial text
   - **Tone shift**: how much more positive the script is than the live Q&A
   - **Evasiveness**: the Gemini API judges whether management answered up to five analyst questions
3. **Combines** the z-scored signals into a single Suspicion Score
4. **Measures the stock reaction** as the abnormal return: the stock's return from the close before the call to the close after it, minus the S&P 500 (SPY) over the same window
5. **Backtests** whether the signals predict that reaction

A Streamlit app lets you browse any call: highlighted hedges in the Q&A, Gemini's verdict on each analyst question, and where the call sits on the backtest chart.

## Results (276 calls, 2024–2026)

| Signal | Pearson corr. | Rank (Spearman) corr. |
|---|---|---|
| **Q&A sentiment** | +0.093 | **+0.152** ✅ |
| Q&A hedging | −0.039 | −0.098 |
| Combined Suspicion Score | −0.067 | −0.085 |
| Tone shift | −0.042 | −0.022 |
| Dodge rate (Gemini) | +0.031 | +0.065 |

Significance cutoff (≈ 2/√n): ±0.12

**Average move vs. the market, by Suspicion Score third:** Low +1.00%, Medium −0.82%, High −1.16%

![Backtest](screenshots/backtest.png)

**Takeaways**

- **The tone of management's unscripted Q&A answers was the one signal that held up**: more positive answers went with better post-call returns on a rank basis. Because 10 correlations were tested, this should be confirmed on a fresh sample before being trusted.
- **The combined score pointed the expected way but was not significant.** Two of its four inputs (tone shift and dodge rate) added noise.
- **LLM-judged evasiveness did not help.** Gemini rated almost every answer as "answered", which suggests LLM graders are too lenient for this task.
- **Small samples mislead.** After the first 90 calls, hedging and the combined score looked significant. Both faded at 276.

## Data quality

Transcripts come from the [Rogersurf earnings call transcripts dataset](https://huggingface.co/datasets/Rogersurf/earnings-call-transcripts) (Motley Fool transcripts). While checking price reactions, I found that about a third of the rows had call dates months off from the actual call, and at least one transcript was attached to the wrong company. I kept only transcripts whose embedded page metadata confirmed the ticker and date (6,150 of 9,069), then sampled 300 of those. 276 had a usable Q&A and price data.

## How to run

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
export GEMINI_API_KEY="your-key"

python explore.py     # filter the dataset and draw a 300-call sample
python build.py       # score every call -> data/results.csv (resumable)
python backtest.py    # correlations, group averages, scatter plot
streamlit run app.py  # interactive demo
```

Download `transcripts_clean.parquet` from the dataset page into `data/` first.

## Files

| File | Purpose |
|---|---|
| `detector.py` | All scoring functions: splitting, hedging, sentiment, dodge detection, prices, Suspicion Score |
| `explore.py` | Loads the dataset, filters to verified transcripts, saves the sample |
| `build.py` | Scores every call and saves results, resuming after interruptions |
| `backtest.py` | Tests the signals against abnormal returns |
| `app.py` | Streamlit demo |
| `score_one.py` | Scores a single new transcript against the 276-call baseline |

## Limitations and next steps

- One sample of 276 calls. A fresh out-of-sample test would confirm or reject the Q&A sentiment result.
- Calls from delisted companies were dropped (no price data), which could introduce survivorship bias.
- A stricter evasiveness prompt, or comparing each executive to their own past calls, might make the dodge signal useful.

Built at the Wellesley hackathon with Python, pandas, FinBERT, the Gemini API, yfinance and Streamlit.
