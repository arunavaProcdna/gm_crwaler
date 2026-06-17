from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Iterable
from urllib.parse import urljoin

import pandas as pd
import requests
import trafilatura
from bs4 import BeautifulSoup
from dateutil import parser as date_parser
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

try:
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.chrome.service import Service
except Exception:  # selenium is optional fallback only
    webdriver = None
    Options = None
    Service = None


USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.4 Safari/605.1.15",
]

BAD_AUTHOR_PATTERNS = re.compile(
    r"\b(staff|editorial|news desk|wire|agency|press trust|reuters|ap|associated press)\b",
    re.I,
)

@dataclass
class ArticleRow:
    link: str
    title: str | None = None
    published_date: str | None = None
    author: str | None = None
    article_text: str | None = None
    extraction_method: str | None = None
    error: str | None = None


def clean_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, list):
        value = ", ".join(str(v) for v in value if v)
    value = re.sub(r"\s+", " ", str(value)).strip()
    return value or None


def unique(values: Iterable[str | None]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        value = clean_text(value)
        if not value:
            continue
        key = value.casefold()
        if key not in seen:
            seen.add(key)
            out.append(value)
    return out


def normalize_date(value: Any) -> str | None:
    value = clean_text(value)
    if not value:
        return None
    try:
        return date_parser.parse(value, fuzzy=True).isoformat()
    except Exception:
        return value


def get_nested(obj: Any, path: str) -> list[Any]:
    """Read dot paths from JSON-LD, supporting lists at any level."""
    nodes = [obj]
    for key in path.split("."):
        next_nodes: list[Any] = []
        for node in nodes:
            if isinstance(node, list):
                next_nodes.extend(node)
            elif isinstance(node, dict):
                value = node.get(key)
                if isinstance(value, list):
                    next_nodes.extend(value)
                elif value is not None:
                    next_nodes.append(value)
        nodes = next_nodes
    return nodes


def flatten_jsonld(data: Any) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if isinstance(data, list):
        for x in data:
            items.extend(flatten_jsonld(x))
    elif isinstance(data, dict):
        if isinstance(data.get("@graph"), list):
            items.extend(x for x in data["@graph"] if isinstance(x, dict))
        items.append(data)
    return items


def jsonld_values(soup: BeautifulSoup, paths: list[str]) -> list[str]:
    values: list[str] = []
    for script in soup.find_all("script", type=re.compile(r"ld\+json", re.I)):
        raw = script.string or script.get_text() or ""
        raw = raw.strip()
        if not raw:
            continue
        try:
            data = json.loads(raw)
        except Exception:
            continue
        for item in flatten_jsonld(data):
            for path in paths:
                for node in get_nested(item, path):
                    if isinstance(node, dict):
                        values.extend([node.get("name"), node.get("url")])
                    else:
                        values.append(str(node))
    return unique(values)


def meta_values(soup: BeautifulSoup, names: list[str]) -> list[str]:
    values: list[str] = []
    for name in names:
        selector = f'meta[name="{name}"], meta[property="{name}"], meta[itemprop="{name}"]'
        for tag in soup.select(selector):
            values.append(tag.get("content"))
    return unique(values)


def itemprop_values(soup: BeautifulSoup, names: list[str]) -> list[str]:
    values: list[str] = []
    for name in names:
        for tag in soup.find_all(attrs={"itemprop": re.compile(f"^{re.escape(name)}$", re.I)}):
            values.append(tag.get("content") or tag.get("datetime") or tag.get_text(" ", strip=True))
    return unique(values)


def css_values(soup: BeautifulSoup, selectors: list[str]) -> list[str]:
    values: list[str] = []
    for selector in selectors:
        for tag in soup.select(selector):
            values.append(tag.get("content") or tag.get("datetime") or tag.get("title") or tag.get_text(" ", strip=True))
    return unique(values)


def extract_title(soup: BeautifulSoup, url: str) -> str | None:
    candidates = []
    candidates += jsonld_values(soup, ["headline", "name"])
    candidates += meta_values(soup, ["og:title", "twitter:title", "title", "sailthru.title"])
    candidates += itemprop_values(soup, ["headline", "name"])
    if soup.title:
        candidates.append(soup.title.get_text(" ", strip=True))
    h1 = soup.find("h1")
    if h1:
        candidates.append(h1.get_text(" ", strip=True))
    candidates = [re.sub(r"\s+[|\-–—]\s+[^|\-–—]{2,80}$", "", c).strip() for c in candidates if c]
    return unique(candidates)[0] if unique(candidates) else None


def extract_author(soup: BeautifulSoup) -> str | None:
    candidates = []
    candidates += jsonld_values(soup, ["author.name", "creator.name", "contributor.name", "author"])
    candidates += meta_values(soup, [
        "author", "byl", "byline", "article:author", "og:article:author",
        "twitter:creator", "parsely-author", "sailthru.author", "dc.creator",
    ])
    candidates += itemprop_values(soup, ["author", "creator"])
    candidates += css_values(soup, [
        '[rel="author"]', '.author', '.byline', '[class*="author"]', '[class*="byline"]',
        'a[href*="/author/"]', 'a[href*="/authors/"]', 'a[href*="/contributor/"]',
        'a[href*="/profile/"]',
    ])

    cleaned: list[str] = []
    for c in candidates:
        c = re.sub(r"^(by|written by|reported by|author)\s+", "", c.strip(), flags=re.I)
        c = re.sub(r"\s+[,|].*$", "", c).strip()
        if 2 <= len(c) <= 80 and not BAD_AUTHOR_PATTERNS.fullmatch(c):
            cleaned.append(c)
    values = unique(cleaned)
    return values[0] if values else None


def extract_published_date(soup: BeautifulSoup) -> str | None:
    candidates = []
    candidates += jsonld_values(soup, ["datePublished", "dateCreated", "dateModified", "uploadDate"])
    candidates += meta_values(soup, [
        "article:published_time", "article:published", "og:published_time",
        "publish-date", "publishdate", "pubdate", "date", "dc.date", "dc.date.issued",
        "datePublished", "parsely-pub-date", "sailthru.date", "ptime",
    ])
    candidates += itemprop_values(soup, ["datePublished", "dateCreated", "dateModified"])
    candidates += css_values(soup, ["time[datetime]", "[datetime]", ".date", ".timestamp", '[class*="date"]', '[class*="time"]'])
    for c in unique(candidates):
        parsed = normalize_date(c)
        if parsed:
            return parsed
    return None


def extract_article_text(html: str, url: str | None = None) -> str | None:
    text = trafilatura.extract(
        html,
        url=url,
        include_comments=False,
        include_tables=True,
        include_links=False,
        favor_precision=False,
    )
    if clean_text(text):
        return text.strip()

    soup = BeautifulSoup(html, "lxml")
    article = soup.find("article") or soup.find("main")
    if article:
        return article.get_text("\n", strip=True)
    return None


def extract_metadata(html: str, url: str) -> ArticleRow:
    soup = BeautifulSoup(html, "lxml")

    # Trafilatura metadata is a strong generic baseline. We still keep our own fallbacks.
    tf_meta = trafilatura.extract_metadata(html)
    title = clean_text(getattr(tf_meta, "title", None)) if tf_meta else None
    author = clean_text(getattr(tf_meta, "author", None)) if tf_meta else None
    date = normalize_date(getattr(tf_meta, "date", None)) if tf_meta else None

    title = title or extract_title(soup, url)
    author = author or extract_author(soup)
    date = date or extract_published_date(soup)
    text = extract_article_text(html, url)

    if text and title and text.casefold().startswith(title.casefold()):
        text = text[len(title):].lstrip()

    return ArticleRow(
        link=url,
        title=title,
        published_date=date,
        author=author,
        article_text=text,
        extraction_method="trafilatura+html_metadata_fallbacks",
    )


def build_session() -> requests.Session:
    session = requests.Session()
    retries = Retry(
        total=3,
        connect=3,
        read=3,
        backoff_factor=0.7,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "HEAD"),
    )
    adapter = HTTPAdapter(max_retries=retries, pool_connections=50, pool_maxsize=50)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


def fetch_html_requests(url: str, timeout: int = 20) -> str:
    session = build_session()
    headers = {
        "User-Agent": random.choice(USER_AGENTS),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    resp = session.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    return resp.text


def fetch_html_selenium(url: str, chromedriver_path: str | None = None, timeout: int = 30) -> str:
    if webdriver is None or Options is None:
        raise RuntimeError("selenium is not installed")
    options = Options()
    options.add_argument("--headless=new")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-gpu")
    options.add_argument(f"--user-agent={random.choice(USER_AGENTS)}")
    options.page_load_strategy = "eager"

    if chromedriver_path:
        driver = webdriver.Chrome(service=Service(chromedriver_path), options=options)
    else:
        driver = webdriver.Chrome(options=options)
    try:
        driver.set_page_load_timeout(timeout)
        driver.get(url)
        time.sleep(2)
        return driver.page_source
    finally:
        driver.quit()


def scrape_one(url: str, use_selenium_fallback: bool = True, chromedriver_path: str | None = None) -> ArticleRow:
    try:
        html = fetch_html_requests(url)
        row = extract_metadata(html, url)
        # JS fallback only when the static page looks empty or metadata failed badly.
        if use_selenium_fallback and not (row.title and (row.article_text or row.published_date)):
            html = fetch_html_selenium(url, chromedriver_path=chromedriver_path)
            row = extract_metadata(html, url)
        return row
    except Exception as first_error:
        if use_selenium_fallback:
            try:
                html = fetch_html_selenium(url, chromedriver_path=chromedriver_path)
                return extract_metadata(html, url)
            except Exception as second_error:
                return ArticleRow(link=url, error=f"requests: {first_error}; selenium: {second_error}")
        return ArticleRow(link=url, error=str(first_error))


def load_existing(json_output: str) -> list[dict[str, Any]]:
    if not os.path.exists(json_output):
        return []
    try:
        with open(json_output, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_outputs(rows: list[dict[str, Any]], csv_output: str, json_output: str) -> None:
    pd.DataFrame(rows).to_csv(csv_output, index=False, encoding="utf-8", quoting=csv.QUOTE_MINIMAL)
    with open(json_output, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


def crawler(filename: str, url_column: str = "url", max_workers: int = 5, batch_size: int = 25,
            use_selenium_fallback: bool = True, chromedriver_path: str | None = None) -> None:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    input_file = f"{filename}_links.csv"
    csv_output = f"{filename}_output.csv"
    json_output = f"{filename}_output.json"

    df = pd.read_csv(input_file)
    urls = unique(df[url_column].dropna().astype(str).tolist())

    rows = load_existing(json_output)
    done = {r.get("link") for r in rows if r.get("link")}
    urls = [u for u in urls if u not in done]

    for start in range(0, len(urls), batch_size):
        batch = urls[start:start + batch_size]
        batch_rows: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(scrape_one, u, use_selenium_fallback, chromedriver_path): u for u in batch}
            for future in as_completed(futures):
                row = asdict(future.result())
                batch_rows.append(row)
                print(f"{row['link']} | title={bool(row['title'])} author={bool(row['author'])} date={bool(row['published_date'])} text_len={len(row.get('article_text') or '')} error={row.get('error')}")

        rows.extend(batch_rows)
        save_outputs(rows, csv_output, json_output)
        print(f"Saved {len(rows)} total rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("filename", help="Prefix of <filename>_links.csv")
    parser.add_argument("--url-column", default="url")
    parser.add_argument("--max-workers", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--no-selenium", action="store_true")
    parser.add_argument("--chromedriver-path", default=None)
    args = parser.parse_args()

    crawler(
        filename=args.filename,
        url_column=args.url_column,
        max_workers=args.max_workers,
        batch_size=args.batch_size,
        use_selenium_fallback=not args.no_selenium,
        chromedriver_path=args.chromedriver_path,
    )