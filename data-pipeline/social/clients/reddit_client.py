"""
Reddit client using PRAW (read-only) to fetch submissions/comments by subreddit and symbol.

Requires env vars:
  REDDIT_CLIENT_ID
  REDDIT_CLIENT_SECRET
  REDDIT_USER_AGENT

Exports:
  fetch_reddit(subreddits: list[str], symbols: list[str], limit: int) -> pd.DataFrame
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import List, Dict, Any
import pandas as pd

try:
    import praw  # type: ignore
except Exception:
    praw = None


def _row_from_submission(s: Any, symbol: str, subreddit: str) -> Dict[str, Any]:
    created = datetime.fromtimestamp(getattr(s, "created_utc", 0), tz=timezone.utc)
    text = f"{getattr(s, 'title', '')}\n{getattr(s, 'selftext', '')}".strip()
    return {
        "id": f"rd_{s.id}",
        "text": text,
        "created_at": created,
        "author": str(getattr(s, "author", "") or ""),
        "url": getattr(s, "url", f"https://reddit.com{subreddit}/{s.id}"),
        "source": "reddit",
        "symbol": symbol,
        "tickers": [symbol],
        "lang": "en",  # Reddit doesn't provide lang easily; rely on later filter
        "metrics_likes": int(getattr(s, "score", 0)),
        "metrics_replies": int(getattr(s, "num_comments", 0)),
        "metrics_retweets": 0,
        "metrics_awards": int(getattr(s, "total_awards_received", 0)),
        "risk_flags": [],
    }


def fetch_reddit(
    subreddits: List[str],
    symbols: List[str],
    start_iso: str,
    end_iso: str,
    limit: int = 200,
) -> pd.DataFrame:
    if praw is None:
        raise RuntimeError("praw is not installed. Install with: poetry add praw")
    client_id = os.environ.get("REDDIT_CLIENT_ID")
    client_secret = os.environ.get("REDDIT_CLIENT_SECRET")
    user_agent = os.environ.get("REDDIT_USER_AGENT", "finmem-social/0.1")
    if not (client_id and client_secret):
        raise RuntimeError("Reddit credentials not set in environment")

    reddit = praw.Reddit(
        client_id=client_id,
        client_secret=client_secret,
        user_agent=user_agent,
    )

    # Parse time window (ISO with potential 'Z')
    start_dt = pd.to_datetime(start_iso, utc=True, errors="coerce")
    end_dt = pd.to_datetime(end_iso, utc=True, errors="coerce")

    rows: List[Dict[str, Any]] = []
    for sub in subreddits:
        subreddit = reddit.subreddit(sub)
        for sym in symbols:
            # Simple search by cashtag or symbol
            try:
                search_results = subreddit.search(
                    query=f"${sym}",
                    sort="new",
                    time_filter="all",
                    limit=limit,
                )
                # print("search_results", len(search_results))
                for s in search_results:
                    # print(s)
                    created = datetime.fromtimestamp(getattr(s, "created_utc", 0), tz=timezone.utc)
                    if (start_dt is not pd.NaT) and (end_dt is not pd.NaT):
                        if not (start_dt <= created <= end_dt):
                            print("skipping", created, start_dt, end_dt)
                            continue
                    rows.append(_row_from_submission(s, sym, sub))
            except Exception:
                continue
    return pd.DataFrame(rows)


