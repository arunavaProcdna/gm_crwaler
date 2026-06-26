from __future__ import annotations

# =============================================================================
# Imports
# =============================================================================

import pandas as pd
print("hellow world")
import json
import re
from typing import Callable, Any
import trafilatura
from bs4 import BeautifulSoup, Tag
from dateutil import parser as date_parser
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options

Extractor = Callable[[BeautifulSoup], list[str]]

def is_invalid_author(author):
    if not isinstance(author, str):
        return False

    author = author.strip().lower()

    return (
        author.startswith(("http://", "https://", "www."))
        or "linkedin.com" in author
        or "facebook.com" in author
        or "twitter.com" in author
        or "/" in author and "." in author
    )

# =============================================================================
# Selenium Utilities
# =============================================================================
# Functions used for opening webpages and retrieving rendered HTML.
# Required for sites that load content dynamically via JavaScript.
# =============================================================================
import json

def save_debug_json(data, filename="debug.json"):
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)

    print(f"Saved debug data to {filename}")
    
    
    
def open_page_using_driver_headless():
    chrome_driver_path = 'utils/chromedriver'
    service = Service(executable_path=chrome_driver_path)
    options = Options()

    options.add_argument("--headless=new")
    options.add_argument("--disable-gpu")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")

    user_agent = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/137.0.0.0 Safari/537.36"
    )
    options.add_argument(f"user-agent={user_agent}")

    try:
        driver = webdriver.Chrome(service=service, options=options)
        return driver
    except Exception as e:
        print(f"[FATAL] ChromeDriver launch failed: {e}")
        raise


def make_html_from_driver(driver):
    """Get the page source HTML from the Selenium WebDriver."""
    return driver.page_source


# =============================================================================
# Article Text Extraction
# =============================================================================

def extract_article_text(html: str) -> str | None:
    text = trafilatura.extract(
        html,
        include_comments=False,
        include_tables=True,
        include_links=False,
        favor_precision=True,
    )

    if text:
        print(f"Extracted article text with Trafilatura (length: {len(text)})")
        return text

    soup = BeautifulSoup(html, "lxml")
    article = soup.find("article")
    if article:
        return article.get_text("\n", strip=True)

    return soup.get_text("\n", strip=True)


def _unique(values: list[str]) -> list[str]:
    seen = set()
    result = []
    for value in values:
        value = value.strip()
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result


# =============================================================================
# Metadata Source Extractors
# =============================================================================

def _names_from_node(node: Any) -> list[str]:
    if isinstance(node, list):
        names = []
        for item in node:
            names.extend(_names_from_node(item))
        return names
    if isinstance(node, dict):
        name = node.get("name")
        if isinstance(name, str) and name.strip():
            return [name.strip()]
        return []
    if isinstance(node, str) and node.strip():
        return [node.strip()]
    return []


def _walk_dot_path(item: Any, path: str) -> Any:
    node = item
    for key in path.split("."):
        if isinstance(node, list):
            node = node[0] if node else None
        if isinstance(node, dict):
            node = node.get(key)
        else:
            return None
    return node


def from_json_ld(*dot_paths: str) -> Extractor:
    def _extract(soup: BeautifulSoup) -> list[str]:
        values = []
        for script in soup.find_all("script", type="application/ld+json"):
            try:
                data = json.loads(script.string or "{}")
            except (json.JSONDecodeError, TypeError, AttributeError):
                continue
            if isinstance(data, dict):
                items = data.get("@graph", [data])
            elif isinstance(data, list):
                items = data
            else:
                items = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                for path in dot_paths:
                    node = _walk_dot_path(item, path)
                    values.extend(_names_from_node(node))
        return _unique(values)
    return _extract


def from_meta(*specs: str) -> Extractor:
    def _extract(soup: BeautifulSoup) -> list[str]:
        values = []
        for spec in specs:
            attr, value = spec.split("::", 1)
            tags = soup.find_all(
                "meta",
                {attr: re.compile(f"^{re.escape(value)}$", re.I)},
            )
            for tag in tags:
                content = (tag.get("content") or "").strip()
                if content:
                    values.append(content)
        return _unique(values)
    return _extract


def from_itemprop(*names: str) -> Extractor:
    def _extract(soup: BeautifulSoup) -> list[str]:
        values = []
        for name in names:
            tags = soup.find_all(
                attrs={"itemprop": re.compile(f"^{re.escape(name)}$", re.I)}
            )
            for tag in tags:
                value = next(
                    filter(
                        None,
                        [
                            (tag.get("content") or "").strip(),
                            (tag.get("datetime") or "").strip(),
                            tag.get_text(strip=True),
                        ],
                    ),
                    None,
                )
                if value:
                    values.append(value)
        return _unique(values)
    return _extract


def from_time_element() -> Extractor:
    def _extract(soup: BeautifulSoup) -> list[str]:
        values = []
        for tag in soup.find_all("time", attrs={"datetime": True}):
            value = (tag.get("datetime") or "").strip()
            if value:
                values.append(value)
        return _unique(values)
    return _extract


# =============================================================================
# Metadata Extraction Pipeline
# =============================================================================

PIPELINE: dict[str, list[Extractor]] = {
    "title": [
        from_json_ld("headline", "name"),
        from_meta(
            "property::og:title",
            "name::twitter:title",
            "name::title",
        ),
        from_itemprop("headline", "name"),
    ],
    "author": [
        from_json_ld(
            "author.name",
            "creator.name",
            "contributor.name",
            "author",
        ),
        from_meta(
            "name::author",
            "name::byl",
            "name::article-author",
            "property::article:author",
            "property::og:article:author",
        ),
        from_itemprop("author"),
    ],
    "published_date": [
        from_json_ld(
            "datePublished",
            "dateCreated",
            "uploadDate",
        ),
        from_meta(
            "property::article:published_time",
            "name::publish-date",
            "name::date",
            "name::pubdate",
            "name::publishedDate",
            "itemprop::datePublished",
        ),
        from_itemprop(
            "datePublished",
            "dateCreated",
        ),
        from_time_element(),
    ],
}


# =============================================================================
# Date Normalization
# =============================================================================

def _normalize_date(value: str | None) -> str | None:
    if not value:
        return None
    try:
        return date_parser.parse(value).isoformat()
    except (ValueError, TypeError):
        return value


# =============================================================================
# DOM Helpers — strip header/footer noise
# =============================================================================

# Semantic tags and common class/id substrings that indicate header or footer
_STRUCTURAL_NOISE_TAGS = {"header", "footer", "nav", "aside"}
_STRUCTURAL_NOISE_PATTERNS = re.compile(
    r"(^|\b)(header|footer|navbar|nav-|navigation|sidebar|side-bar|"
    r"breadcrumb|menu|top-bar|bottom-bar|site-footer|site-header|"
    r"page-footer|page-header|global-nav|main-nav|primary-nav|"
    r"secondary-nav|utility-nav|skip-link|cookie|ad-|advertisement|"
    r"promo|banner|masthead|flyout|modal|overlay|popup|widget|"
    r"newsletter|subscribe|related|recommended|trending|most-read|"
    r"comments|comment-section|social-share|share-bar|tag-list|"
    r"pagination|pager|breadcrumbs)(\b|$)",
    re.I,
)


def _is_structural_noise(tag: Tag) -> bool:
    """Return True if the tag looks like a header, footer, or nav element."""
    if tag.name in _STRUCTURAL_NOISE_TAGS:
        return True
    for attr in ("class", "id"):
        values = tag.get(attr) or []
        if isinstance(values, str):
            values = [values]
        combined = " ".join(values)
        if _STRUCTURAL_NOISE_PATTERNS.search(combined):
            return True
    return False


def _has_noisy_ancestor(tag: Tag) -> bool:
    """Return True if any ancestor of *tag* is structural noise."""
    for parent in tag.parents:
        if not isinstance(parent, Tag):
            continue
        if _is_structural_noise(parent):
            return True
    return False


def _content_tags(soup: BeautifulSoup) -> list[Tag]:
    """
    Return all leaf-ish block/inline tags that are NOT inside header/footer/nav.
    We look at p, span, div, li, a, time, small, em, strong, cite.
    """
    candidates = soup.find_all(
        ["p", "span", "div", "li", "a", "time", "small", "em", "strong", "cite"]
    )
    return [tag for tag in candidates if not _has_noisy_ancestor(tag)]


# =============================================================================
# Fallback: Title-proximity search
# =============================================================================
# When structured extraction fails we find the tag that contains the article
# title, then search nearby siblings/cousins for author or date signals.
# =============================================================================

def _find_title_tag(soup: BeautifulSoup, title: str) -> Tag | None:
    """Find the first tag whose full text equals (or starts with) the title."""
    title_clean = title.strip().lower()
    
    
    
    for tag in soup.find_all(["h1", "h2", "h3", "h4"]):
        tag_text = tag.get_text()

        normalized_tag = re.sub(r'[^a-z0-9]', '', tag_text.lower())
        normalized_title = re.sub(r'[^a-z0-9]', '', title_clean.lower())

        if normalized_tag[:5] == normalized_title[:5]:
            print("normal_tag",normalized_tag)
            print("normalized_title",normalized_title)
            print("MATCH FOUND",tag)
            return tag
            
        
        
    # Broader fallback: any tag containing the title text
    for tag in soup.find_all(True):
        if tag.get_text(strip=True).lower() == title_clean:
            return tag
    return None


def _siblings_and_cousins(tag: Tag, depth: int = 3) -> list[Tag]:
    """
    Collect nearby tags: next/previous siblings of *tag* and of its
    ancestors up to *depth* levels up.
    """
    collected: list[Tag] = []
    node = tag
    for _ in range(depth):
        for sibling in list(node.next_siblings) + list(node.previous_siblings):
            if isinstance(sibling, Tag):
                collected.append(sibling)
                collected.extend(
                    t for t in sibling.find_all(True) if isinstance(t, Tag)
                )
        if node.parent and isinstance(node.parent, Tag):
            node = node.parent
        else:
            break
    return collected


# =============================================================================
# Fallback Date Extraction — regex over tag text
# =============================================================================

# Covers patterns like:
#   5 July 2025 / July 5, 2025 / 05-07-2025 / 2025-07-05 / Jul 5 2025 etc.
_MONTHS = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
_DATE_PATTERNS = [
    # "5 July 2025" / "05 July, 2025"
    re.compile(
        rf"\b(\d{{1,2}})\s+{_MONTHS},?\s+(\d{{4}})\b",
        re.I,
    ),
    # "July 5, 2025" / "July 5 2025"
    re.compile(
        rf"\b{_MONTHS}\s+(\d{{1,2}}),?\s+(\d{{4}})\b",
        re.I,
    ),
    # ISO-ish "2025-07-05" or "2025/07/05"
    re.compile(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b"),
    # "05/07/2025" or "07-05-2025"
    re.compile(r"\b(\d{1,2})[/\-\.](\d{1,2})[/\-\.](\d{4})\b"),
    # "Jul 5, 2025"
    re.compile(
        rf"\b{_MONTHS}\.?\s+(\d{{1,2}}),?\s+(\d{{4}})\b",
        re.I,
    ),
]


def _extract_date_from_text(text: str) -> str | None:
    for pattern in _DATE_PATTERNS:
        match = pattern.search(text)
        if match:
            raw = match.group(0)
            try:
                return date_parser.parse(raw, fuzzy=True).isoformat()
            except (ValueError, OverflowError):
                return raw
    return None


# =============================================================================
# Fallback Author Extraction — class/href + "by" prefix heuristics
# =============================================================================

# Keywords that appear in author-related class names, ids, or hrefs
_AUTHOR_CREDENTIALS = (
    r"(?:MD|PhD|DO|MBBS|MSc|MS|RN|MPH|"
    r"FAAN|FACP|FRCP|PharmD|DDS|DVM)"
)
_AUTHOR_ATTR_PATTERN = re.compile(
    r"(^|\b)(author|byline|by-line|contributor|writer|journalist|reporter|"
    r"staff|correspondent|columnist|editor|profile|bio|pen-name)(\b|$)",
    re.I,
)

# Text prefixes that introduce an author name
_AUTHOR_PREFIX_PATTERN = re.compile(
    r"^\s*(?:by|written\s+by|authored?\s+by|reported\s+by|from|posted\s+by"
    r"|published\s+by|contributed\s+by|author:?)\s*[:\-–—]?\s*",
    re.I,
)

# A plausible author name: 2–6 words, each capitalised, total ≤ 60 chars
_AUTHOR_NAME_PATTERN = re.compile(
    rf"""
    ^
    [A-Z][a-zÀ-ÿ'\-\.]+
    (?:\s+[A-Z][a-zÀ-ÿ'\-\.]+){{1,5}}
    (?:,\s*{_AUTHOR_CREDENTIALS})*
    $
    """,
    re.X,
)

# Maximum character length we accept as a name (not an article blurb)
_MAX_AUTHOR_LEN = 80


def _tag_looks_like_author(tag: Tag) -> bool:
    """
    Return True if the tag's attributes (class, id, href, rel) suggest
    it contains an author name.
    """
    for attr in ("class", "id"):
        
        
        
        values = tag.get(attr) or []
        # print("values",values)
        if isinstance(values, str):
            values = [values]
        combined = " ".join(values)
        if _AUTHOR_ATTR_PATTERN.search(combined):
            print("returnign true",values)
            return True
    # <a href="/author/john-doe"> or <a rel="author">
    href = tag.get("href") or ""
    if _AUTHOR_ATTR_PATTERN.search(href):
        return True
    rel = tag.get("rel") or []
    if isinstance(rel, str):
        rel = [rel]
    if any(_AUTHOR_ATTR_PATTERN.search(r) for r in rel):
        return True
    return False


def _clean_author_text(text: str) -> str | None:
    """
    Strip 'by / written by / …' prefixes and return the bare name,
    or None if the result doesn't look like a person's name.
    """
    text = text.strip()
    if len(text) > _MAX_AUTHOR_LEN:
        return None
    # Remove prefix keywords
    stripped = _AUTHOR_PREFIX_PATTERN.sub("", text).strip()
    if not stripped:
        return None
    # Accept if it matches the capitalised-words name pattern
    if _AUTHOR_NAME_PATTERN.match(stripped):
        return stripped
    # Also accept if the original had an author prefix (the remainder may be
    # all-caps or mixed, e.g. "JOHN DOE" or "John DOE")
    if _AUTHOR_PREFIX_PATTERN.match(text) and 2 <= len(stripped.split()) <= 6:
        return stripped
    return None


# =============================================================================
# DOM Fallback Orchestration
# =============================================================================

def _fallback_from_dom(
    soup: BeautifulSoup,
    title: str | None,
    need_author: bool,
    need_date: bool,
) -> dict[str, str | None]:
    """
    When structured metadata is missing, scan content-area tags for
    author and/or date.  Uses title-proximity if a title is available,
    otherwise scans all content tags.
    """
    result: dict[str, str | None] = {"author": None, "published_date": None}

    if not need_author and not need_date:
        return result

    # Decide which tags to inspect
    if title:
        
        title_tag = _find_title_tag(soup, title)
        
        
        if title_tag:
            nearby = _siblings_and_cousins(title_tag, depth=3)
            # print("title tag",nearby)
            # Also include content tags in the same article container
            article = title_tag.find_parent("article") or title_tag.find_parent(
                lambda t: isinstance(t, Tag)
                and (
                    "article" in " ".join(t.get("class") or []).lower()
                    or "content" in " ".join(t.get("class") or []).lower()
                    or "post" in " ".join(t.get("class") or []).lower()
                    or "story" in " ".join(t.get("class") or []).lower()
                )
            )
            if article:
                nearby += [
                    t for t in article.find_all(True) if isinstance(t, Tag)
                ]
                
            save_debug_json(
                [str(tag) for tag in nearby],
                "nearby_tags.json"
            )
            candidates = nearby
        else:
            candidates = _content_tags(soup)
    else:
        candidates = _content_tags(soup)

    # Deduplicate while preserving order
    seen_ids: set[int] = set()
    unique_candidates: list[Tag] = []
    for tag in candidates:
        tid = id(tag)
        if tid not in seen_ids:
            seen_ids.add(tid)
            unique_candidates.append(tag)

    for tag in unique_candidates:
        text = tag.get_text(separator=" ", strip=True)
        if not text:
            continue

        # ---- DATE ----
        if need_date and result["published_date"] is None:
            # 1. <time datetime="…"> handled already by pipeline; skip
            # 2. Attribute-level datetime on any tag
            dt_attr = (tag.get("datetime") or tag.get("data-date") or "").strip()
            if dt_attr:
                parsed = _normalize_date(dt_attr)
                if parsed:
                    result["published_date"] = parsed
                    need_date = False
            # 3. Regex over visible text
            if need_date:
                found = _extract_date_from_text(text)
                if found:
                    result["published_date"] = found
                    need_date = False

        # ---- AUTHOR ----
        if need_author and result["author"] is None:
            # Strategy A: tag attributes scream "author"
            if _tag_looks_like_author(tag):
                print("returrned correct  tag",tag)
                name = _clean_author_text(text)
                if name:
                    result["author"] = name
                    need_author = False
                    continue

            # Strategy B: text starts with "by …" or "written by …"
            if _AUTHOR_PREFIX_PATTERN.match(text):
                name = _clean_author_text(text)
                if name:
                    result["author"] = name
                    need_author = False

        if not need_author and not need_date:
            break

    return result


# =============================================================================
# Main Metadata Extraction
# =============================================================================

def extract_metadata(html: str) -> dict[str, str | list[str] | None]:
    soup = BeautifulSoup(html, "lxml")

    def run(field: str) -> list[str]:
        for extractor in PIPELINE[field]:
            values = extractor(soup)
            if values:
                return values
        return []

    title_values = run("title")
    author_values = run("author")
    date_values = run("published_date")
    print("author values",author_values)
    authors: str | list[str] | None = author_values or None
    if isinstance(authors, list) and len(authors) == 1:
        authors = authors[0]

    article_text = extract_article_text(html)

    if article_text and title_values:
        title = title_values[0].strip()
        if article_text.startswith(title):
            article_text = article_text[len(title):].lstrip()

    # ------------------------------------------------------------------
    # DOM fallback: kick in when author or date is still missing
    # ------------------------------------------------------------------
    if is_invalid_author(authors):
         authors = None
    need_author = authors is None or (isinstance(authors, str) and re.search(r"(https?://\S+|www\.\S+|/[a-z0-9_\-/]+)", authors, re.I))
    need_date = not bool(date_values)

    if need_author or need_date:
        print(
            f"[FALLBACK] Trying DOM extraction — "
            f"need_author={need_author}, need_date={need_date}"
        )
        fallback = _fallback_from_dom(
            soup,
            title=title_values[0] if title_values else None,
            need_author=need_author,
            need_date=need_date,
        )
        if need_author and fallback["author"]:
            print(f"[FALLBACK] Found author: {fallback['author']}")
            authors = fallback["author"]
        if need_date and fallback["published_date"]:
            print(f"[FALLBACK] Found date: {fallback['published_date']}")
            date_values = [fallback["published_date"]]

    return {
        "title": title_values[0] if title_values else None,
        "author": authors,
        "published_date": _normalize_date(
            date_values[0] if date_values else None
        ),
        "article_text": article_text,
    }


# =============================================================================
# Script Entry Point
# =============================================================================

if __name__ == "__main__":

    df = pd.read_json("sample_data.json")
    links = df["link"].tolist()[:100]

    data = []
    i = 1

    for link in links:
        try:
            driver = open_page_using_driver_headless()
            print(f"Processing link:{i} {link}")
            i += 1
            driver.get(link)
            html = make_html_from_driver(driver)

            result = extract_metadata(html)

            print("\n" + "=" * 100)
            print("TITLE:")
            print(result["title"])

            print("\nAUTHORS:")
            print(result["author"])

            print("\nPUBLISHED DATE:")
            print(result["published_date"])


            data.append({
                "link": link,
                "title": result["title"],
                "author": result["author"],
                "published_date": result["published_date"],
                "article_text": result["article_text"],
            })

            driver.quit()

        except Exception as e:
            print(f"[ERROR] Failed to process link: {link}. Error: {e}")

    df_result = pd.DataFrame(data)
    df_result.to_excel("sample_on_all_sources.xlsx", index=False)
    df_result.to_json("sample_on_all_sources.json", orient="records", indent=4)