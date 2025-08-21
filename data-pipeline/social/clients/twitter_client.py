"""
Twitter (X) client using Tweepy v2 Recent Search API.

Requires env var: TWITTER_BEARER_TOKEN

Exports:
  fetch_tweets(symbols: list[str], start_iso: str, end_iso: str, max_results: int) -> pd.DataFrame

Returned columns match the normalized schema expected by the social pipeline.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import List, Dict, Any
import pandas as pd

try:
    import tweepy  # type: ignore
except Exception as exc:  # pragma: no cover
    tweepy = None


def _row_from_tweet(t: Any, symbol: str) -> Dict[str, Any]:
    public = getattr(t, "public_metrics", {}) or {}
    return {
        "id": str(t.id),
        "text": t.text,
        "created_at": getattr(t, "created_at", datetime.now(timezone.utc)),
        "author": str(getattr(t, "author_id", "")),
        "url": f"https://x.com/i/web/status/{t.id}",
        "source": "twitter",
        "symbol": symbol,
        "tickers": [symbol],
        "lang": getattr(t, "lang", ""),
        "metrics_likes": int(public.get("like_count", 0)),
        "metrics_replies": int(public.get("reply_count", 0)),
        "metrics_retweets": int(public.get("retweet_count", 0)),
        "metrics_awards": 0,
        "risk_flags": [],
    }


def fetch_tweets(symbols: List[str], start_iso: str, end_iso: str, max_results: int = 100) -> pd.DataFrame:
    """Fetch recent tweets mentioning cashtags for given symbols.

    Notes:
      - Recent search is limited (last 7 days) unless you have Elevated/Academic access.
      - max_results per request capped by API; we make one request per symbol for simplicity.
    """
    if tweepy is None:
        raise RuntimeError("tweepy is not installed. Install with: poetry add tweepy")
    bearer = os.environ.get("TWITTER_BEARER_TOKEN")
    if not bearer:
        raise RuntimeError("TWITTER_BEARER_TOKEN not set in environment")

    client = tweepy.Client(bearer_token=bearer, wait_on_rate_limit=False)
    rows: List[Dict[str, Any]] = []
    tweet_fields = [
        "created_at",
        "lang",
        "public_metrics",
        "author_id",
    ]
    for sym in symbols:
        query = f"${sym} lang:en -is:retweet"
        try:
            resp = client.search_recent_tweets(
                query=query,
                start_time=start_iso,
                end_time=end_iso,
                max_results=min(max_results, 100),
                tweet_fields=tweet_fields,
            )
            if resp.data:
                for t in resp.data:
                    rows.append(_row_from_tweet(t, sym))
        except Exception:
            # swallow per-symbol errors, continue
            continue
    return pd.DataFrame(rows)
