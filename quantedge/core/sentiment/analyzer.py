"""
Sentiment analyzer — scores news headlines using NLP.
Uses `vaderSentiment` / `nltk` (VADER) by default because it's fast.
Can optionally use FinBERT if `transformers` is installed.
"""

import pandas as pd

# Global state for NLP models so we only load them once
_VADER = None
_FINBERT = None

def _get_vader():
    global _VADER
    if _VADER is None:
        import nltk
        from nltk.sentiment.vader import SentimentIntensityAnalyzer
        try:
            _VADER = SentimentIntensityAnalyzer()
        except LookupError:
            print("[analyzer] Downloading VADER lexicon...")
            nltk.download('vader_lexicon', quiet=True)
            _VADER = SentimentIntensityAnalyzer()
    return _VADER

def _get_finbert():
    global _FINBERT
    if _FINBERT is None:
        try:
            from transformers import pipeline
            print("[analyzer] Loading FinBERT model... (this may take a moment)")
            # ProsusAI/finbert is specifically fine-tuned for financial sentiment
            _FINBERT = pipeline("sentiment-analysis", model="ProsusAI/finbert", device=-1) # -1 is CPU, change to 0 if CUDA
        except ImportError:
            print("[analyzer] Transformers not installed. pip install transformers torch")
            return None
    return _FINBERT

def score_headline(text: str, engine: str = "vader") -> dict:
    """
    Score a single text string.
    Returns: {"positive": float, "negative": float, "neutral": float, "compound": float}
    """
    if engine == "finbert":
        pipe = _get_finbert()
        if pipe:
            res = pipe(text)[0] # format: {'label': 'positive', 'score': 0.8}
            label = res['label']
            score = res['score']
            
            # FinBERT doesn't give a "compound" out of the box in the same way, we'll synthesize it:
            # Scale -1 to 1 based on label and confidence
            compound = score if label == 'positive' else (-score if label == 'negative' else 0.0)
            
            return {
                "positive": score if label == 'positive' else 0.0,
                "negative": score if label == 'negative' else 0.0,
                "neutral":  score if label == 'neutral' else 0.0,
                "compound": compound,
            }
        else:
            print("[analyzer] Falling back to VADER")
            engine = "vader"

    if engine == "vader":
        vader = _get_vader()
        scores = vader.polarity_scores(text)
        return {
            "positive": scores["pos"],
            "negative": scores["neg"],
            "neutral":  scores["neu"],
            "compound": scores["compound"],
        }
    
    raise ValueError(f"Unknown engine: {engine}")

def score_headlines(headlines: list[dict], engine: str = "vader") -> pd.DataFrame:
    """
    Score a list of headlines.
    Expects: [{"title": "Apple surges...", "date": "2024-01-01"}, ...]
    Returns DataFrame with original fields + positive, negative, neutral, compound
    """
    if not headlines:
        return pd.DataFrame(columns=["title", "date", "source", "positive", "negative", "neutral", "compound"])

    results = []
    
    if engine == "finbert" and _get_finbert() is not None:
        pipe = _get_finbert()
        texts = [row["title"] for row in headlines]
        print(f"[analyzer] Scoring {len(texts)} items with FinBERT...")
        preds = pipe(texts)
        for row, res in zip(headlines, preds):
            label = res['label']
            score = res['score']
            compound = score if label == 'positive' else (-score if label == 'negative' else 0.0)
            
            item = dict(row)
            item.update({
                "positive": score if label == 'positive' else 0.0,
                "negative": score if label == 'negative' else 0.0,
                "neutral":  score if label == 'neutral' else 0.0,
                "compound": compound
            })
            results.append(item)
    else:
        vader = _get_vader()
        if engine == "finbert":
            print("[analyzer] FinBERT disabled/failed. Falling back to VADER.")
        
        print(f"[analyzer] Scoring {len(headlines)} items with VADER...")
        for row in headlines:
            scored = vader.polarity_scores(row.get("title", ""))
            item = dict(row)
            item.update({
                "positive": scored["pos"],
                "negative": scored["neg"],
                "neutral":  scored["neu"],
                "compound": scored["compound"]
            })
            results.append(item)

    df = pd.DataFrame(results)
    if not df.empty and "date" in df.columns:
        # Filter out anything with "unknown" date
        df = df[df["date"] != "unknown"].copy()
        df["date"] = pd.to_datetime(df["date"], errors='coerce', utc=True)
        df = df.dropna(subset=["date"])
        
    return df
