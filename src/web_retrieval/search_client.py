"""
src/web_retrieval/search_client.py
───────────────────────────────────
Web search with strict Authoritative Domain Whitelist filtering.
Supported engines: DuckDuckGo (free) | Tavily (API key required)
Fallback: Direct Wikipedia Search API
ALL results are filtered — only verified authoritative domains pass through.
"""
from __future__ import annotations
import logging
from urllib.parse import urlparse
from src.config_loader import cfg, TAVILY_API_KEY, is_authoritative

logger = logging.getLogger(__name__)


def _search_duckduckgo(query: str, max_results: int) -> list[dict]:
    try:
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS
        raw_results = []
        with DDGS(timeout=6) as ddgs:
            for r in ddgs.text(query, max_results=max_results * 3):
                raw_results.append({
                    "url": r.get("href", ""),
                    "title": r.get("title", ""),
                    "snippet": r.get("body", ""),
                })
        return raw_results
    except Exception as e:
        logger.warning("Search service failed (%s)", type(e).__name__)
        return []


def _search_tavily(query: str, max_results: int) -> list[dict]:
    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=TAVILY_API_KEY)
        response = client.search(query=query, max_results=max_results * 2)
        return [
            {
                "url": r.get("url", ""),
                "title": r.get("title", ""),
                "snippet": r.get("content", ""),
            }
            for r in response.get("results", [])
        ]
    except Exception as e:
        logger.warning("Search service failed (%s)", type(e).__name__)
        return []


WIKIPEDIA_HEADERS = {
    "User-Agent": "HybridLLMHallucinationDetector/1.0 (https://github.com/prashanthpolisetty/Hybrid-LLM-Hallucination-Detection)"
}


def _search_wikipedia(query: str, max_results: int) -> list[dict]:
    """Authoritative fallback using direct Wikipedia Search API with proper User-Agent."""
    try:
        url = "https://en.wikipedia.org/w/api.php"
        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json",
            "srlimit": max_results * 2,
        }
        import requests
        res = requests.get(url, params=params, headers=WIKIPEDIA_HEADERS, timeout=6)
        if res.status_code == 200:
            data = res.json()
            hits = data.get("query", {}).get("search", [])
            return [
                {
                    "url": f"https://en.wikipedia.org/wiki/{hit['title'].replace(' ', '_')}",
                    "title": hit.get("title", ""),
                    "snippet": hit.get("snippet", ""),
                }
                for hit in hits
            ]
    except Exception as e:
        logger.warning("Search service failed (%s)", type(e).__name__)
    return []


def search(query: str, max_results: int | None = None) -> list[dict]:
    """
    Search the web for a claim query and return ONLY results from
    authoritative whitelisted domains.
    Deduplicates URLs and preserves source provenance.
    """
    if not query or not query.strip():
        return []

    clean_query = query.strip()
    limit = max_results or cfg["web_retrieval"]["max_results_per_claim"]
    engine = cfg["web_retrieval"]["search_engine"]

    raw = []
    if engine == "tavily" and TAVILY_API_KEY:
        raw = _search_tavily(clean_query, limit)
    else:
        raw = _search_duckduckgo(clean_query, limit)

    # Filter strictly by whitelist
    filtered = []
    seen_urls = set()

    for r in raw:
        url = r.get("url", "").strip()
        if url and is_authoritative(url):
            # Normalize URL to prevent duplicates (e.g., trailing slash, mobile vs desktop)
            norm_url = url.rstrip("/")
            if norm_url not in seen_urls:
                seen_urls.add(norm_url)
                filtered.append(r)

    # Fallback to direct Wikipedia search if search engine returned 0 authoritative links
    if not filtered:
        logger.info(f"Primary search returned 0 authoritative links for '{clean_query}'. Using Wikipedia API fallback.")
        wiki_results = _search_wikipedia(clean_query, limit)
        for r in wiki_results:
            url = r.get("url", "").strip()
            if url and is_authoritative(url):
                norm_url = url.rstrip("/")
                if norm_url not in seen_urls:
                    seen_urls.add(norm_url)
                    filtered.append(r)

    return filtered[:limit]
