"""
src/web_retrieval/page_scraper.py
──────────────────────────────────
Fetches and extracts clean text from a URL using Trafilatura (primary)
and BeautifulSoup4 (fallback). Splits content into discrete passages.
Caches results to avoid re-fetching the same page.
"""
from __future__ import annotations
import json
import hashlib
from pathlib import Path
import trafilatura
import requests
from bs4 import BeautifulSoup
from src.config_loader import cfg

CACHE_DIR = Path(cfg["storage"]["evidence_cache_dir"])
CACHE_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}


def _cache_path(url: str) -> Path:
    key = hashlib.md5(url.encode()).hexdigest()
    return CACHE_DIR / f"{key}.json"


def _load_cache(url: str, ttl_days: int = 7) -> list[str] | None:
    p = _cache_path(url)
    if p.exists():
        import time
        file_age_days = (time.time() - p.stat().st_mtime) / 86400.0
        if file_age_days > ttl_days:
            try:
                p.unlink()
            except Exception:
                pass
            return None
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def _save_cache(url: str, passages: list[str]):
    with open(_cache_path(url), "w", encoding="utf-8") as f:
        json.dump(passages, f, ensure_ascii=False)


def _extract_with_trafilatura(url: str) -> str:
    try:
        downloaded = trafilatura.fetch_url(url)
        text = trafilatura.extract(
            downloaded,
            include_comments=False,
            include_tables=True,
            no_fallback=False,
        )
        return text or ""
    except Exception:
        return ""


def _extract_with_bs4(url: str) -> str:
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "lxml")
        # Remove scripts, styles, nav, footer
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        return soup.get_text(separator=" ", strip=True)
    except Exception:
        return ""


def _split_passages(text: str, max_passages: int) -> list[str]:
    """Split text into sentence-level passages, trim length."""
    import re
    sentences = re.split(r'(?<=[.!?])\s+', text)
    # Group into passages of ~3 sentences
    passages = []
    for i in range(0, len(sentences), 3):
        chunk = " ".join(sentences[i:i+3]).strip()
        if len(chunk) > 40:  # skip very short fragments
            passages.append(chunk)
    return passages[:max_passages]


def scrape(url: str) -> list[str]:
    """
    Fetch and parse a web page into a list of clean text passages.
    Uses cache to avoid re-fetching. Returns [] on failure.
    """
    # Check cache first
    cached = _load_cache(url)
    if cached is not None:
        return cached

    max_passages = cfg["web_retrieval"]["max_passages_per_page"]

    # Try Trafilatura first, then BS4 fallback
    text = _extract_with_trafilatura(url)
    if len(text) < 100:
        text = _extract_with_bs4(url)

    if not text or len(text) < 50:
        return []

    passages = _split_passages(text, max_passages)
    _save_cache(url, passages)
    return passages
