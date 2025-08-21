"""
02_Clean_Social.py

Purpose:
  - Load raw social parquet
  - Apply light quality filters (lang=en, non-empty text)
  - Map cashtags -> tickers (regex), ensure primary symbol present
  - Save cleaned social to Parquet

 Output:
   data-pipeline/data/social/clean/social_clean.csv
"""

import os
import re
import argparse
import pandas as pd
from typing import List

CASHTAG_RE = re.compile(r"\$([A-Z]{1,6})\b")


def _ensure_dirs(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def extract_cashtags(text: str) -> List[str]:
    if not isinstance(text, str):
        return []
    return list({m.group(1) for m in CASHTAG_RE.finditer(text)})


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean social raw Parquet and save cleaned Parquet")
    parser.add_argument("--inp", default="data-pipeline/data/social/raw/social_raw.csv")
    parser.add_argument("--out", default="data-pipeline/data/social/clean/social_clean.csv")
    parser.add_argument("--symbols", nargs="+", default=["TSLA"], help="Symbols to keep")
    args = parser.parse_args()

    out_dir = os.path.dirname(args.out)
    _ensure_dirs(out_dir)

    df = pd.read_csv(args.inp)
    # Basic filters
    df = df[df["lang"].str.lower().eq("en")]
    df = df[df["text"].astype(str).str.strip().ne("")]

    # Cashtag extraction; union with existing tickers
    extra = df["text"].apply(extract_cashtags)
    df["tickers"] = (
        df["tickers"].apply(lambda x: x if isinstance(x, list) else [])
        .combine(extra, lambda a, b: list({*(a or []), *(b or [])}))
    )

    # Keep only rows that mention any of the target symbols
    keep = df["tickers"].apply(lambda lst: any(sym in lst for sym in args.symbols))
    df = df[keep].copy()

    df.to_csv(args.out, index=False)
    print(f"Saved cleaned social data to {args.out} ({len(df)} rows)")


if __name__ == "__main__":
    main()


