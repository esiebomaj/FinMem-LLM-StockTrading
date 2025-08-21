"""
01_SocialMedia_download.py

Purpose:
  - Scaffold for ingesting social media posts (Twitter/X, Reddit, Stocktwits)
  - Normalizes into a unified schema
  - Writes raw normalized data to Parquet for downstream cleaning

This module intentionally ships with stubbed fetchers so you can develop end-to-end
without API keys. Replace the stub functions with real API calls (tweepy, praw, etc.).

Output:
  data-pipeline/data/social/raw/social_raw.csv

Schema (columns):
  - id: str
  - text: str
  - created_at: pandas.Timestamp (UTC)
  - author: str
  - url: str
  - source: str  ("twitter" | "reddit" | "stocktwits")
  - symbol: str  (primary symbol, e.g., "TSLA")
  - tickers: list[str]  (all detected symbols)
  - lang: str
  - metrics_likes: int
  - metrics_replies: int
  - metrics_retweets: int
  - metrics_awards: int
  - risk_flags: list[str]
"""

from __future__ import annotations

import os
import argparse
import sys
import pandas as pd
from datetime import datetime, timezone
from typing import List, Dict, Any



CLIENTS_DIR = os.path.join(os.path.dirname(__file__), "clients")
if CLIENTS_DIR not in sys.path:
    sys.path.insert(0, CLIENTS_DIR)

from twitter_client import fetch_tweets as real_fetch_tweets
from reddit_client import fetch_reddit as real_fetch_reddit


def _ensure_dirs(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _stub_fetch_twitter(symbols: List[str], start_iso: str, end_iso: str) -> pd.DataFrame:
    """Stub: returns a few fake tweets for development.
    Replace with tweepy v2 filtered-stream or recent search.
    """
    rows: List[Dict[str, Any]] = []
    now = datetime.now(timezone.utc)
    for sym in symbols:
        rows.append({
            "id": f"tw_{sym}_1",
            "text": f"Bullish outlook on ${sym}!",
            "created_at": now,
            "author": "user123",
            "url": f"https://x.com/status/tw_{sym}_1",
            "source": "twitter",
            "symbol": sym,
            "tickers": [sym],
            "lang": "en",
            "metrics_likes": 10,
            "metrics_replies": 1,
            "metrics_retweets": 2,
            "metrics_awards": 0,
            "risk_flags": [],
        })
        rows.append({
            "id": f"tw_{sym}_2",
            "text": f"Unsure about near-term price action for ${sym}.",
            "created_at": now,
            "author": "user456",
            "url": f"https://x.com/status/tw_{sym}_2",
            "source": "twitter",
            "symbol": sym,
            "tickers": [sym],
            "lang": "en",
            "metrics_likes": 5,
            "metrics_replies": 0,
            "metrics_retweets": 1,
            "metrics_awards": 0,
            "risk_flags": [],
        })
    return pd.DataFrame(rows)


def _stub_fetch_reddit(subreddits: List[str], tickers: List[str], start_iso: str, end_iso: str) -> pd.DataFrame:
    """Stub: returns a few fake reddit posts for development.
    Replace with praw or Pushshift where permitted.
    """
    rows: List[Dict[str, Any]] = []
    now = datetime.now(timezone.utc)
    for sym in tickers:
        rows.append({
            "id": f"rd_{sym}_1",
            "text": f"r/stocks discussion: Is ${sym} undervalued?",
            "created_at": now,
            "author": "redditor42",
            "url": f"https://reddit.com/r/stocks/rd_{sym}_1",
            "source": "reddit",
            "symbol": sym,
            "tickers": [sym],
            "lang": "en",
            "metrics_likes": 20,           # upvotes proxy
            "metrics_replies": 4,          # comments
            "metrics_retweets": 0,         # N/A
            "metrics_awards": 0,
            "risk_flags": [],
        })
    return pd.DataFrame(rows)


def normalize_posts(dfs: List[pd.DataFrame]) -> pd.DataFrame:
    if not dfs:
        return pd.DataFrame(columns=[
            "id","text","created_at","author","url","source","symbol","tickers","lang",
            "metrics_likes","metrics_replies","metrics_retweets","metrics_awards","risk_flags"
        ])
    df = pd.concat(dfs, ignore_index=True)
    # Coerce types
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
    df["tickers"] = df["tickers"].apply(lambda x: x if isinstance(x, list) else [])
    df["risk_flags"] = df["risk_flags"].apply(lambda x: x if isinstance(x, list) else [])
    for col in ["metrics_likes","metrics_replies","metrics_retweets","metrics_awards"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    df["lang"] = df["lang"].fillna("")
    df["symbol"] = df["symbol"].fillna("")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest social media posts and save normalized CSV")
    parser.add_argument("--symbols", nargs="+", default=["TSLA"], help="Primary symbols to monitor")
    parser.add_argument("--subreddits", nargs="+", default=["stocks"], help="Subreddits to sample")
    parser.add_argument("--start", default="2022-01-01T00:00:00Z")
    parser.add_argument("--end", default="2022-01-01T00:10:00Z")
    parser.add_argument("--out", default="data-pipeline/data/social/raw/social_raw.csv")
    parser.add_argument(
        "--use-stubs",
        action="store_true",
        help="If set, use stub generators instead of real API clients",
    )
    args = parser.parse_args()

    out_dir = os.path.dirname(args.out)
    _ensure_dirs(out_dir)

    if args.use_stubs:
        tw = _stub_fetch_twitter(args.symbols, args.start, args.end)
        rd = _stub_fetch_reddit(args.subreddits, args.symbols, args.start, args.end)
    else:
        tw = real_fetch_tweets(args.symbols, args.start, args.end)
        rd = real_fetch_reddit(args.subreddits, args.symbols, args.start, args.end)
        print(rd)

    df = normalize_posts([tw, rd])
    df.to_csv(args.out, index=False)
    print(f"Saved raw social data to {args.out} ({len(df)} rows)")


if __name__ == "__main__":
    main()