"""
Batch Media Crawler
====================
Reads URLs from {filename}_links.csv (column: "url")
Writes results to {filename}_output.csv and {filename}_output.json

Usage:
    python crawler.py --file mylinks
    python crawler.py --file mylinks --workers 8 --batch 20

Supports resume: already-processed URLs are skipped on restart.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from pipeline import extract_article

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")


# =============================================================================
# Helpers
# =============================================================================

def write_json(path: str, data: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)


def _log_result(r: dict) -> None:
    text_len = len(r.get("article_text") or "")
    error_line = f"\n  error  : {r['error']}" if r.get("error") else ""
    log.info(
        "\n  url    : %s\n  title  : %s\n  author : %s\n  date   : %s\n  text   : %d chars%s",
        r["url"],
        r["title"],
        r["author"],
        r["published_date"],
        text_len,
        error_line,
    )


def safe_scrape(url: str) -> dict:
    """Wrap extract_article so ThreadPoolExecutor never sees an unhandled exception."""
    try:
        return extract_article(url)
    except Exception as exc:
        log.error("Unhandled error for %s: %s", url, exc)
        return {
            "url": url,
            "title": None,
            "author": None,
            "published_date": None,
            "article_text": None,
            "error": str(exc),
        }


# =============================================================================
# Crawler
# =============================================================================

def crawler(
    filename: str,
    max_workers: int = 8,
    batch_size: int = 10,
) -> None:
    """
    Args:
        filename    : Base name — reads {filename}_links.csv.
        max_workers : Parallel fetch threads.
        batch_size  : Flush to disk after every N articles.
    """
    input_file = f"{filename}_links.csv"
    csv_out    = f"{filename}_output.csv"
    json_out   = f"{filename}_output.json"

    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Input file not found: {input_file}")

    df = pd.read_csv(input_file)
    if "url" not in df.columns:
        raise ValueError(f"CSV must have a 'url' column. Found: {list(df.columns)}")

    links: list[str] = df["url"].dropna().str.strip().tolist()

    # ── Resume: skip already-processed URLs ───────────────────────────────────
    all_results: list[dict] = []
    if os.path.exists(json_out):
        try:
            with open(json_out, encoding="utf-8") as f:
                all_results = json.load(f)
            log.info("Resuming — loaded %d existing results", len(all_results))
        except json.JSONDecodeError:
            log.warning("Could not parse existing JSON output; starting fresh.")

    done: set[str] = {r["url"] for r in all_results if r.get("url")}
    links = [lnk for lnk in links if lnk not in done]
    log.info("Pending: %d  |  Already done: %d  |  Total: %d",
             len(links), len(done), len(links) + len(done))

    # ── Batch processing ──────────────────────────────────────────────────────
    for start in range(0, len(links), batch_size):
        batch = links[start : start + batch_size]
        batch_results: list[dict] = []

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {ex.submit(safe_scrape, lnk): lnk for lnk in batch}
            for fut in as_completed(futures):
                result = fut.result()
                batch_results.append(result)
                _log_result(result)

        # ── Persist each batch immediately (crash-safe) ───────────────────────
        all_results.extend(batch_results)

        # CSV — append mode, header only on first write
        pd.DataFrame(batch_results).to_csv(
            csv_out,
            mode="a",
            index=False,
            header=not os.path.exists(csv_out),
            encoding="utf-8",
        )

        # JSON — rewrite full array each batch
        write_json(json_out, all_results)

        log.info(
            "Batch %d/%d saved — %d rows | total %d",
            start // batch_size + 1,
            -(-len(links) // batch_size),   # ceiling division
            len(batch_results),
            len(all_results),
        )

    log.info("Done. Results in %s and %s", csv_out, json_out)


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Generic media crawler — reads {file}_links.csv"
    )
    ap.add_argument(
        "--file", required=True,
        help="Base filename (reads {file}_links.csv, writes {file}_output.*)",
    )
    ap.add_argument(
        "--workers", type=int, default=8,
        help="Number of parallel download threads (default: 8)",
    )
    ap.add_argument(
        "--batch", type=int, default=10,
        help="Flush results to disk after every N articles (default: 10)",
    )
    args = ap.parse_args()
    crawler(filename=args.file, max_workers=args.workers, batch_size=args.batch)
