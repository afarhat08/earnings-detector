import re

# Phrases that start the Q&A in older transcripts
QA_MARKERS = [
    "questions and answers:",
    "questions & answers:",
    "question-and-answer session",
    "question-and-answer portion",
    "questions and answers",
    "first question",
    "open the line for questions",
    "open it up for questions",
    "open the call for questions",
]

# A line that is only a speaker's name and a colon, e.g. "Mark Becks:" or "Operator:"
SPEAKER_LINE = re.compile(r"^[A-Z][A-Za-z.,'\- ]{1,60}:[ \t]*$", re.MULTILINE)
OPERATOR_LINE = re.compile(r"^Operator:[ \t]*$", re.MULTILINE)


def trim_end(text):
    """Drop the participant list at the end."""
    end = text.lower().rfind("call participants:")
    return text[:end] if end != -1 else text


def split_old_format(text):
    """Older transcripts have 'Prepared Remarks:' and 'Questions and Answers:' headings."""
    text = trim_end(text[text.lower().find("prepared remarks:"):])
    lower = text.lower()
    # Only look between 10% and 85% of the way through, skipping intro and closing
    lo, hi = int(len(text) * 0.10), int(len(text) * 0.85)
    positions = [lower.find(m, lo, hi) for m in QA_MARKERS]
    positions = [p for p in positions if p != -1]
    if not positions:
        return text, ""
    cut = min(positions)
    return text[:cut], text[cut:]


def split_new_format(text):
    """Newer transcripts have no headings. The call starts at the first 'Name:' line,
    and the Q&A starts when the Operator calls on the first question."""
    first = SPEAKER_LINE.search(text)
    if first:
        text = text[first.start():]
    text = trim_end(text)
    for m in OPERATOR_LINE.finditer(text):
        if m.start() < 0.05 * len(text):
            continue  # the operator's welcome at the very start
        nearby = text[m.end(): m.end() + 400].lower()
        if "question" in nearby or "operator instructions" in nearby:
            return text[:m.start()], text[m.start():]
    return text, ""


def split_transcript(text):
    """Return (prepared_remarks, qa). qa is "" if no Q&A is found."""
    if "prepared remarks:" in text.lower():
        return split_old_format(text)
    return split_new_format(text)


def split_sentences(text):
    """Rough sentence splitter: breaks after . ! or ? followed by a space."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.split()) >= 4]


HEDGE_WORDS = [
    "might", "could", "possibly", "perhaps", "approximately", "roughly",
    "somewhat", "uncertain", "uncertainty", "unclear", "depends", "depending",
    "we believe", "we think", "we feel", "hopefully", "potentially",
    "appears", "seems", "tend to", "sort of", "kind of", "to some extent",
    "too early to", "remains to be seen", "we'll see", "cautious",
    "cautiously", "challenging", "headwinds", "volatile", "volatility",
    "fluid", "difficult to predict", "hard to say",
]

HEDGE_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in sorted(HEDGE_WORDS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

def hedge_score(text):
    split = text.split()
    length = len(split)
    hedges = HEDGE_PATTERN.findall(text)
    hedges = len(hedges)
    if length == 0:
        return 0.0
    hedgesPer1000 = hedges / length * 1000
    return hedgesPer1000

from transformers import pipeline

_finbert = None

def get_finbert():
    global _finbert
    if _finbert is None:
        _finbert = pipeline("text-classification", model="ProsusAI/finbert")
    return _finbert

def sentiment_score(text):
    sentences = split_sentences(text)[:100]
    if len(sentences) == 0:
        return 0.0
    results = get_finbert()(sentences, truncation=True)
    negative = 0
    positive = 0
    for r in results:
        label = r['label']
        if label == "negative":
            negative += 1
        elif label == "positive":
            positive += 1

    return (positive - negative)/len(sentences)


