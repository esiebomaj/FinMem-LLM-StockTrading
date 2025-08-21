"""
03_Social_Sentiment.py

Purpose:
  - Load cleaned social posts
  - Score sentiment quickly (placeholder: rule-based stub)
  - Aggregate per symbol per minute
  - Save compact social.pkl for merging into env_data

 Outputs:
   - data-pipeline/data/social/agg/social_agg.csv (minute-level aggregates)
  - data-pipeline/data/social/social.pkl (dict: {date(or minute): {social_agg: {...}}})

Replace the stub scorer with a fast transformer (e.g., cardiffnlp/twitter-roberta-base-sentiment-latest)
in production.
"""

from __future__ import annotations

import os
import pickle
import argparse
import pandas as pd
from typing import Dict, Any

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from model_wrapper import Model_Factory

model = Model_Factory.create_model("chatgpt", key=os.getenv("OPENAI_API_KEY"), model_name="gpt-4o-mini")


def _ensure_dirs(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _sentiment(text: str, ticker: str) -> float:
    """Sentiment scoring using a model wrapper"""
    return model._sentiment(text, ticker)


def _stub_sentiment(text: str, ticker: str) -> float:
    """Very naive sentiment stub: +1 if 'bull' in text, -1 if 'bear' in text, else 0."""
    t = (text or "").lower()
    if "bull" in t:
        return 1.0
    if "bear" in t:
        return -1.0
    return 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Score social sentiment and aggregate per minute")
    parser.add_argument("--inp", default="data-pipeline/data/social/clean/social_clean.csv")
    parser.add_argument("--agg_out", default="data-pipeline/data/social/agg/social_agg.csv")
    parser.add_argument("--pkl_out", default="data-pipeline/data/social/social.pkl")
    parser.add_argument(
        "--use-stubs",
        action="store_true",
        help="If set, use stub generators instead of real API clients",
    )
    args = parser.parse_args()

    _ensure_dirs(os.path.dirname(args.agg_out))
    _ensure_dirs(os.path.dirname(args.pkl_out))

    df = pd.read_csv(args.inp)

    if args.use_stubs:
        # sentiment scoring
        df["sentiment"] = df.apply(lambda row: _stub_sentiment(row["text"], row["symbol"]), axis=1)
    else:
        # sentiment scoring
        df["sentiment"] = df.apply(lambda row: _sentiment(row["text"], row["symbol"]), axis=1)

    # minute bucket
    df["minute"] = pd.to_datetime(df["created_at"]).dt.tz_convert("UTC").dt.floor("T")

    # explode tickers so we can aggregate by symbol
    exploded = df.explode("tickers")
    exploded = exploded.rename(columns={"tickers": "symbol_exploded"})
    exploded = exploded[exploded["symbol_exploded"].notna()]

    grp = (
        exploded.groupby(["minute", "symbol_exploded"]).agg(
            n_posts=("id", "count"),
            mean_sent=("sentiment", "mean"),
        )
        .reset_index()
        .rename(columns={"symbol_exploded": "symbol"})
    )

    grp.to_csv(args.agg_out, index=False)
    print(f"Saved social aggregates to {args.agg_out} ({len(grp)} rows)")

    # Build compact dict for merging into env_data
    # Schema: {date: {"social_agg": {SYM: [{"t": iso, "mean_sent": x, "n_posts": n}]}}}
    result: Dict[Any, Dict[str, Any]] = {}
    for (minute, sym), sub in grp.groupby(["minute", "symbol"]):
        d = minute.date()
        entry = {"t": minute.isoformat(), "mean_sent": float(sub["mean_sent"].iloc[0]), "n_posts": int(sub["n_posts"].iloc[0])}
        result.setdefault(d, {}).setdefault("social_agg", {}).setdefault(sym, []).append(entry)

    with open(args.pkl_out, "wb") as f:
        pickle.dump(result, f)
    print(f"Saved social.pkl to {args.pkl_out}")


if __name__ == "__main__":
    main()


