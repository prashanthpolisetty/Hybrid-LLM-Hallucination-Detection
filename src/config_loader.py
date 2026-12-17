"""
src/config_loader.py
────────────────────
Loads configs/config.yaml and .env once at startup.
All modules import from here: from src.config_loader import cfg, is_authoritative
"""
import os
import yaml
import logging
from pathlib import Path
from urllib.parse import urlparse
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# ── Resolve project root (2 levels up from this file) ──────────
ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / ".env"
CONFIG_FILE = ROOT / "configs" / "config.yaml"

# ── Load .env (API keys, etc.) ──────────────────────────────────
load_dotenv(ENV_FILE)


def _load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ── Public singleton config dict ───────────────────────────────
cfg: dict = _load_yaml(CONFIG_FILE)

# ── Convenience helpers ────────────────────────────────────────
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "")

HOSTED = os.getenv("HOSTED_APP") == "1"
CPU_CHAT = HOSTED and not GEMINI_API_KEY
if CPU_CHAT:
    from src.llm.space_cpu import MODEL
    cfg["llm"]["gemini_model"] = MODEL
elif GEMINI_API_KEY and os.getenv("GEMINI_MODEL"):
    cfg["llm"]["gemini_model"] = os.environ["GEMINI_MODEL"]

# Authoritative domain whitelist (normalized lowercase, stripped trailing dots)
_exact_domains: list[str] = [
    d.strip().lower().rstrip(".") for d in cfg["web_retrieval"]["authoritative_domains"]
]
_suffix_domains: list[str] = [
    s.strip().lower() for s in cfg["web_retrieval"]["domain_suffixes_allowed"]
]


def is_authoritative(url: str) -> bool:
    """
    Validates whether a URL belongs strictly to an approved authoritative domain.

    Security & Correctness Rules:
      1. Scheme must be http or https.
      2. Hostname must be parsed cleanly and converted to lowercase, stripping any trailing dot.
      3. An approved domain matches ONLY if:
         - hostname == approved_domain (exact match), OR
         - hostname.endswith('.' + approved_domain) (legitimate subdomain).
      4. Substring attacks (e.g. 'wikipedia.org.malicious.com' or 'fakewikipedia.org')
         are REJECTED.
      5. Top-level suffix matching (.gov, .edu) requires hostname == suffix or ending in '.' + suffix.
    """
    if not url or not isinstance(url, str):
        return False

    url_str = url.strip()
    if not url_str:
        return False

    try:
        # Prepend scheme if missing for robust URL parsing (case-insensitive check)
        url_lower = url_str.lower()
        if not (url_lower.startswith("http://") or url_lower.startswith("https://")):
            url_str = "https://" + url_str

        parsed = urlparse(url_str)
        hostname = parsed.hostname
        if not hostname:
            return False

        # Normalize hostname (lowercase, strip trailing dots, strip port)
        hostname = hostname.lower().rstrip(".")

        # Reject hostnames containing spaces, colons or invalid chars
        if " " in hostname or not hostname:
            return False

        # 1. Exact match or legitimate subdomain match against approved domains
        for allowed in _exact_domains:
            if hostname == allowed or hostname.endswith("." + allowed):
                return True

        # 2. Strict TLD suffix match (.gov, .edu)
        for suffix in _suffix_domains:
            suffix_clean = suffix.lstrip(".")
            # Hostname must either equal the suffix or end in '.suffix'
            if hostname.endswith("." + suffix_clean):
                return True

        return False

    except Exception as e:
        logger.debug(f"Error validating domain for url '{url}': {e}")
        return False
