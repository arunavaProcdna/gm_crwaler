"""
Generic News / Media Extraction Pipeline
=========================================
Extracts: title | author | published_date | article_text

Extraction layers (first non-null wins per field):
  1. Structured metadata  — JSON-LD → OpenGraph → Dublin Core → Microdata
  2. Dedicated news libs  — newspaper4k → goose3 → trafilatura (text only)
  3. HTML heuristics      — CSS selectors → <time> tags → "By Name" regex
  4. Basic fallbacks      — <h1> tag → <title> tag

No Selenium. No LLM. Pure HTTP + parsing.
"""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime
from typing import Any, Optional
from urllib.parse import urlparse

import requests
import trafilatura
from bs4 import BeautifulSoup
from dateutil import parser as date_parser

# ─── Optional Libraries ───────────────────────────────────────────────────────
# Install: pip install newspaper4k
try:
    from newspaper import Article as NPArticle
    HAS_NEWSPAPER = True
except ImportError:
    HAS_NEWSPAPER = False

# Install: pip install goose3
try:
    from goose3 import Goose
    HAS_GOOSE = True
except ImportError:
    HAS_GOOSE = False

# Install: pip install extruct
try:
    import extruct
    HAS_EXTRUCT = True
except ImportError:
    HAS_EXTRUCT = False

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")


# =============================================================================
# Configuration
# =============================================================================

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;"
        "q=0.9,image/avif,image/webp,*/*;q=0.8"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
    "Upgrade-Insecure-Requests": "1",
    "Cache-Control": "max-age=0",
}

# CSS selectors tried in order for author — most specific first
AUTHOR_CSS: list[str] = [
    "[class*='byline'] [class*='author']",
    "[class*='byline'] [class*='name']",
    "[class*='byline'] a",
    "[class*='author-name']",
    "[class*='author_name']",
    "[class*='authorName']",
    "[class*='AuthorName']",
    "[class*='article-author']",
    "[class*='article__author']",
    "[class*='story-byline']",
    "[class*='post-author']",
    "[class*='entry-author']",
    "[class*='writer-name']",
    "[class*='contributor-name']",
    "[itemprop='author']",
    "[rel='author']",
    "[class*='byline']",
    ".author",
    ".writer",
    ".contributor",
    ".reporter",
    "span[class*='author']",
    "div[class*='author']",
    "p[class*='author']",
    "a[class*='author']",
]

# CSS selectors tried in order for published date
DATE_CSS: list[str] = [
    "time[datetime]",
    "[itemprop='datePublished']",
    "[property='article:published_time']",
    "[class*='publish-date']",
    "[class*='published-date']",
    "[class*='publication-date']",
    "[class*='publishedDate']",
    "[class*='PublishDate']",
    "[class*='date-published']",
    "[class*='date_published']",
    "[class*='article-date']",
    "[class*='article__date']",
    "[class*='ArticleDate']",
    "[class*='post-date']",
    "[class*='entry-date']",
    "[class*='timestamp']",
    "[class*='pub-date']",
    "[data-testid*='publish']",
    "[data-testid*='date']",
    "[data-date]",
    ".date",
    ".pubdate",
]

# Matches "By John Smith", "By Jane Doe-Smith", "By Dr. John Smith"
BY_RE = re.compile(
    r"\bBy\s+"
    r"(?:Dr\.|Prof\.|Mr\.|Ms\.|Mrs\.)?\s*"
    r"([A-Z][a-zA-Z''`\-]+(?:\s+[A-Z][a-zA-Z''`\-]+){1,4})"
)

# Date in URL path: /2024/01/15/ or /2024-01-15
URL_DATE_RE = re.compile(r"/(\d{4})[/\-](\d{1,2})[/\-](\d{1,2})(?:[/\-?#]|$)")


# =============================================================================
# 1. HTTP Fetcher
# =============================================================================

def fetch_html(url: str, timeout: int = 20, retries: int = 3) -> Optional[str]:
    """
    Fetch page HTML via requests with retry + exponential backoff.
    Uses realistic browser headers to avoid basic bot-detection.
    """
    session = requests.Session()
    session.headers.update(BROWSER_HEADERS)

    for attempt in range(1, retries + 1):
        try:
            resp = session.get(url, timeout=timeout, allow_redirects=True)
            resp.raise_for_status()
            resp.encoding = resp.apparent_encoding  # auto-detect charset
            return resp.text
        except requests.exceptions.RequestException as exc:
            log.debug("Attempt %d/%d failed for %s: %s", attempt, retries, url, exc)
            if attempt < retries:
                time.sleep(2 ** attempt)  # 2s, 4s back-off

    log.warning("All %d fetch attempts failed for %s", retries, url)
    return None


# =============================================================================
# 2. Structured Data Extractor (JSON-LD, OpenGraph, Microdata, Dublin Core)
# =============================================================================

def extract_structured(html: str, url: str) -> dict[str, Optional[str]]:
    """
    Pull metadata from structured data embedded in the page.
    Uses extruct library if installed; otherwise falls back to manual parsing.
    Both paths cover JSON-LD, OpenGraph, Dublin Core, and Microdata.
    """
    if HAS_EXTRUCT:
        return _structured_via_extruct(html, url)
    return _structured_manual(html)


def _structured_via_extruct(html: str, url: str) -> dict[str, Optional[str]]:
    result: dict[str, Optional[str]] = {
        "title": None,
        "author": None,
        "published_date": None,
    }
    parsed = urlparse(url)
    base_url = f"{parsed.scheme}://{parsed.netloc}"

    try:
        data = extruct.extract(
            html,
            base_url=base_url,
            syntaxes=["json-ld", "opengraph", "microdata", "dublincore"],
        )
    except Exception as exc:
        log.debug("extruct failed (%s) — falling back to manual parser", exc)
        return _structured_manual(html)

    # ── JSON-LD ───────────────────────────────────────────────────────────────
    for item in data.get("json-ld", []):
        if isinstance(item, dict):
            _fill_from_jsonld(item, result)

    # ── OpenGraph ─────────────────────────────────────────────────────────────
    og: dict[str, str] = {
        tag.get("property", ""): tag.get("content", "")
        for tag in data.get("opengraph", [])
        if isinstance(tag, dict)
    }
    _setif(result, "title", og.get("og:title"))
    _setif(result, "published_date", og.get("article:published_time"))
    _setif(result, "author", og.get("article:author"))

    # ── Dublin Core ───────────────────────────────────────────────────────────
    dc: dict[str, str] = {
        tag.get("name", "").lower(): tag.get("content", "")
        for tag in data.get("dublincore", [])
        if isinstance(tag, dict)
    }
    _setif(result, "title", dc.get("dc.title"))
    _setif(result, "published_date", dc.get("dc.date"))
    _setif(result, "author", dc.get("dc.creator"))

    # ── Microdata ─────────────────────────────────────────────────────────────
    for item in data.get("microdata", []):
        if not isinstance(item, dict):
            continue
        props = item.get("properties", {})
        _setif(result, "title",
               _first_str(props.get("headline") or props.get("name")))
        _setif(result, "published_date",
               _first_str(props.get("datePublished") or props.get("dateCreated")))
        raw = props.get("author")
        if isinstance(raw, list):
            raw = raw[0]
        if isinstance(raw, dict):
            raw = _first_str(raw.get("name"))
        _setif(result, "author", raw if isinstance(raw, str) else None)

    return result


def _structured_manual(html: str) -> dict[str, Optional[str]]:
    """
    Manual JSON-LD + <meta> tag extraction — no extruct required.
    Covers the same fields as _structured_via_extruct.
    """
    result: dict[str, Optional[str]] = {
        "title": None,
        "author": None,
        "published_date": None,
    }
    soup = BeautifulSoup(html, "lxml")

    # ── JSON-LD ───────────────────────────────────────────────────────────────
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string or "{}")
        except (json.JSONDecodeError, TypeError):
            continue

        items: list[Any] = []
        if isinstance(data, dict):
            items = data.get("@graph", [data])
        elif isinstance(data, list):
            items = data

        for item in items:
            if isinstance(item, dict):
                _fill_from_jsonld(item, result)

    # ── <meta> tags ───────────────────────────────────────────────────────────
    # (attr, value, field)
    META_SPECS: list[tuple[str, str, str]] = [
        ("property", "og:title",                   "title"),
        ("name",     "twitter:title",               "title"),
        ("property", "article:published_time",      "published_date"),
        ("name",     "publish-date",                "published_date"),
        ("name",     "pubdate",                     "published_date"),
        ("name",     "date",                        "published_date"),
        ("name",     "DC.date",                     "published_date"),
        ("name",     "dcterms.created",             "published_date"),
        ("name",     "author",                      "author"),
        ("name",     "byl",                         "author"),
        ("property", "article:author",              "author"),
        ("name",     "DC.creator",                  "author"),
        ("name",     "article-author",              "author"),
    ]
    for attr, value, field in META_SPECS:
        if result[field]:
            continue
        tag = soup.find("meta", {attr: re.compile(f"^{re.escape(value)}$", re.I)})
        if tag:
            _setif(result, field, (tag.get("content") or "").strip())

    return result


def _fill_from_jsonld(item: dict, result: dict) -> None:
    """Extract title / author / date from one JSON-LD object in-place."""
    _setif(result, "title", item.get("headline") or item.get("name"))
    _setif(result, "published_date",
           item.get("datePublished")
           or item.get("dateCreated")
           or item.get("uploadDate"))

    author = (
        item.get("author")
        or item.get("creator")
        or item.get("contributor")
    )
    if isinstance(author, list):
        author = author[0]
    if isinstance(author, dict):
        author = author.get("name")
    _setif(result, "author", str(author).strip() if author else None)


# =============================================================================
# 3. Library Parsers (newspaper4k, goose3, trafilatura)
# =============================================================================

def extract_via_newspaper(url: str, html: str) -> dict[str, Optional[str]]:
    """
    newspaper4k: purpose-built news parser — excellent for title/author/date/text.
    Install: pip install newspaper4k
    """
    result: dict[str, Optional[str]] = {
        "title": None, "author": None,
        "published_date": None, "article_text": None,
    }
    if not HAS_NEWSPAPER:
        return result
    try:
        art = NPArticle(url)
        art.set_html(html)   # feed pre-fetched HTML — no second download
        art.parse()
        result["title"] = art.title or None
        result["article_text"] = art.text or None
        if art.publish_date:
            result["published_date"] = art.publish_date.isoformat()
        if art.authors:
            result["author"] = (
                art.authors[0]
                if len(art.authors) == 1
                else "; ".join(art.authors)
            )
    except Exception as exc:
        log.debug("newspaper4k failed: %s", exc)
    return result


def extract_via_goose(html: str) -> dict[str, Optional[str]]:
    """
    goose3: robust news/blog extractor — good secondary option.
    Install: pip install goose3
    """
    result: dict[str, Optional[str]] = {
        "title": None, "author": None,
        "published_date": None, "article_text": None,
    }
    if not HAS_GOOSE:
        return result
    try:
        with Goose({"enable_image_fetching": False}) as g:
            art = g.extract(raw_html=html)
        result["title"] = art.title or None
        result["article_text"] = art.cleaned_text or None
        if art.publish_date:
            result["published_date"] = str(art.publish_date)
        if art.authors:
            result["author"] = (
                art.authors[0]
                if len(art.authors) == 1
                else "; ".join(art.authors)
            )
    except Exception as exc:
        log.debug("goose3 failed: %s", exc)
    return result


def extract_text_via_trafilatura(html: str) -> Optional[str]:
    """
    trafilatura: best-in-class boilerplate removal for article body text.
    Works well even when newspaper4k / goose3 miss content.
    """
    try:
        return trafilatura.extract(
            html,
            include_comments=False,
            include_tables=True,
            include_links=False,
            favor_precision=True,
        )
    except Exception as exc:
        log.debug("trafilatura failed: %s", exc)
        return None


# =============================================================================
# 4. HTML Heuristics
# =============================================================================

def heuristic_author(soup: BeautifulSoup) -> Optional[str]:
    """
    Three-pass search:
      1. CSS selector sweep across common byline / author patterns.
      2. Anchor tags with rel="author".
      3. 'By Name' regex in short text containers near article top.
    """
    # Pass 1 — CSS selectors
    for selector in AUTHOR_CSS:
        try:
            for tag in soup.select(selector):
                text = _clean_author_text(tag.get_text(strip=True))
                if _is_valid_author(text):
                    return text
        except Exception:
            continue

    # Pass 2 — rel="author"
    for tag in soup.find_all("a", rel=lambda v: isinstance(v, list) and "author" in v):
        text = _clean_author_text(tag.get_text(strip=True))
        if _is_valid_author(text):
            return text

    # Pass 3 — "By Name" pattern in short elements
    for tag in soup.find_all(["p", "span", "div", "li"], limit=120):
        raw = tag.get_text(" ", strip=True)
        if len(raw) > 250:     # skip article body paragraphs
            continue
        m = BY_RE.search(raw)
        if m:
            return m.group(1)

    return None


def heuristic_date(soup: BeautifulSoup, url: str = "") -> Optional[str]:
    """
    Three-pass search:
      1. <time datetime="..."> — most reliable HTML signal.
      2. CSS selector sweep across common date wrapper patterns.
      3. Date embedded in URL path (e.g. /2024/01/15/).
    """
    # Pass 1 — <time datetime>
    for tag in soup.find_all("time", attrs={"datetime": True}):
        val = (tag.get("datetime") or "").strip()
        if val:
            return val

    # Pass 2 — CSS selectors; prefer machine-readable attributes
    for selector in DATE_CSS:
        try:
            for tag in soup.select(selector):
                val = (
                    tag.get("datetime")
                    or tag.get("content")
                    or tag.get("data-date")
                    or tag.get("data-timestamp")
                    or tag.get_text(strip=True)
                )
                if val and isinstance(val, str):
                    val = val.strip()
                    if val and len(val) > 3:
                        return val
        except Exception:
            continue

    # Pass 3 — URL date pattern
    if url:
        m = URL_DATE_RE.search(url)
        if m:
            y, mo, d = m.groups()
            return f"{y}-{int(mo):02d}-{int(d):02d}"

    return None


def heuristic_title(soup: BeautifulSoup) -> Optional[str]:
    """Fallback: first <h1> → then <title> (with site-name stripped)."""
    for h1 in soup.find_all("h1"):
        text = h1.get_text(strip=True)
        if text and len(text) > 5:
            return text

    tag = soup.find("title")
    if tag:
        text = tag.get_text(strip=True)
        # Strip site name appended after " | ", " - ", " – ", " — "
        text = re.split(r"\s[|\-–—]\s", text)[0].strip()
        if text and len(text) > 5:
            return text

    return None


# =============================================================================
# Utility Helpers
# =============================================================================

def _setif(d: dict, key: str, value: Any) -> None:
    """Set d[key] = value only when the key is currently empty/None."""
    if d.get(key):
        return
    if value and isinstance(value, str) and value.strip():
        d[key] = value.strip()


def _first_str(val: Any) -> Optional[str]:
    if isinstance(val, list):
        val = val[0] if val else None
    return str(val).strip() if val and not isinstance(val, (dict, list)) else None


def _clean_author_text(text: str) -> str:
    """Strip common 'By / Author: / Written by' prefixes."""
    text = re.sub(
        r"^(by|written by|posted by|author[:\s]*|reporter[:\s]*|staff[:\s]*)",
        "", text, flags=re.I,
    )
    return re.sub(r"\s+", " ", text).strip()


def _is_valid_author(text: str) -> bool:
    """Reject noise strings that are not plausible author names."""
    if not text or len(text) < 3 or len(text) > 80:
        return False
    if len(text.split()) > 7:      # 7+ words → probably a headline/sentence
        return False
    if re.search(r"[<>{}/\\@#]", text):   # looks like code / email / URL
        return False
    if re.search(r"\d{4}", text):  # contains a year → likely a date string
        return False
    return True


def normalize_date(value: Optional[str]) -> Optional[str]:
    """
    Parse any date representation into ISO-8601.
    Handles ISO strings, human-readable dates, Unix timestamps (s and ms).
    Returns the raw string unchanged if parsing fails.
    """
    if not value:
        return None
    value = str(value).strip()

    # Unix timestamp (seconds)
    if re.match(r"^\d{10}$", value):
        try:
            return datetime.fromtimestamp(int(value)).isoformat()
        except (OSError, ValueError, OverflowError):
            pass

    # Unix timestamp (milliseconds)
    if re.match(r"^\d{13}$", value):
        try:
            return datetime.fromtimestamp(int(value) / 1000).isoformat()
        except (OSError, ValueError, OverflowError):
            pass

    try:
        return date_parser.parse(value, fuzzy=True).isoformat()
    except (ValueError, TypeError, OverflowError):
        return value   # return as-is rather than None so nothing is lost


def _coalesce(*values: Any) -> Optional[str]:
    """Return the first non-empty string from the supplied candidates."""
    for v in values:
        if isinstance(v, list) and v:
            v = v[0]
        if v and isinstance(v, str) and v.strip():
            return v.strip()
    return None


# =============================================================================
# Main Orchestrator
# =============================================================================

def extract_article(url: str, html: Optional[str] = None) -> dict:
    """
    Full extraction pipeline for a single article URL.

    Args:
        url  : Article URL — used for fetching and URL-date detection.
        html : Pre-fetched HTML (optional).  If None the page is fetched.

    Returns dict:
        {url, title, author, published_date, article_text, error}
    """
    # ── Fetch ─────────────────────────────────────────────────────────────────
    if html is None:
        html = fetch_html(url)

    if not html:
        return _empty_result(url, "Failed to fetch page")

    soup = BeautifulSoup(html, "lxml")

    # ── Layer 1: Structured metadata ──────────────────────────────────────────
    structured = extract_structured(html, url)

    # ── Layer 2: Library parsers ──────────────────────────────────────────────
    np_data    = extract_via_newspaper(url, html)
    goose_data = extract_via_goose(html)
    text_traf  = extract_text_via_trafilatura(html)

    # ── Layer 3: HTML heuristics ──────────────────────────────────────────────
    h_author = heuristic_author(soup)
    h_date   = heuristic_date(soup, url)
    h_title  = heuristic_title(soup)

    # ── Merge — first non-empty value wins per field ──────────────────────────
    title = _coalesce(
        structured.get("title"),
        np_data.get("title"),
        goose_data.get("title"),
        h_title,
    )
    author = _coalesce(
        structured.get("author"),
        np_data.get("author"),
        goose_data.get("author"),
        h_author,
    )
    raw_date = _coalesce(
        structured.get("published_date"),
        np_data.get("published_date"),
        goose_data.get("published_date"),
        h_date,
    )
    article_text = _coalesce(
        text_traf,
        np_data.get("article_text"),
        goose_data.get("article_text"),
    )

    # Strip repeated title prefix from article body
    if article_text and title and article_text.startswith(title):
        article_text = article_text[len(title):].lstrip()

    # Warn if text is suspiciously short (JS-rendered site may need Selenium)
    if article_text and len(article_text) < 100:
        log.warning(
            "Very short article text (%d chars) for %s — "
            "site may require JavaScript rendering.",
            len(article_text), url,
        )

    return {
        "url": url,
        "title": title,
        "author": author,
        "published_date": normalize_date(raw_date),
        "article_text": article_text,
        "error": None,
    }


def _empty_result(url: str, error: str = "") -> dict:
    return {
        "url": url,
        "title": None,
        "author": None,
        "published_date": None,
        "article_text": None,
        "error": error,
    }
