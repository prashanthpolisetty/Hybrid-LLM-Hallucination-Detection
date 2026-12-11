"""
src/llm/client.py
─────────────────
Dual-stage LLM interface:
  Phase 1 → Google Gemini API via LangChain
  Phase 2 → Local 3B-7B model via Ollama (for hallucination stress-testing)

Includes:
  - Wall-clock timeouts per request
  - Graceful quota degradation (429 → exponential back-off → stop early)
  - Session-level prompt cache (identical prompts reuse the previous response)
  - Quota-exhausted flag: once 429 is hit, self-consistency samples are capped at 1
"""
from __future__ import annotations
import hashlib
import logging
import concurrent.futures
from src.config_loader import cfg, GEMINI_API_KEY

logger = logging.getLogger(__name__)

# ── Session-level response cache ──────────────────────────────────────────────
# Maps sha256(prompt) → response string.  Lives for the duration of the process.
# Prevents re-calling the LLM for identical claim-extraction or answer-generation
# prompts that appear in the same session (e.g. identical preset examples rerun).
_response_cache: dict[str, str] = {}

# ── Quota-exhausted guard ──────────────────────────────────────────────────────
# Set to True the first time a 429 / quota error is received.
# When True, generate_samples() immediately returns at most 1 sample,
# skipping further API calls for the rest of this process lifetime.
_quota_exhausted: bool = False


def _resolve_model_identity(phase: int | None = None, model_name: str | None = None) -> tuple[int, str]:
    """Resolves (active_phase, resolved_model_name) for caching and client routing."""
    active_phase = phase or cfg["llm"]["phase"]
    if active_phase == 1:
        return 1, cfg["llm"]["gemini_model"]
    if active_phase == 2:
        return 2, model_name or cfg["llm"]["local_model"]
    return active_phase, model_name or "unknown"


def _cache_key(prompt: str, phase: int | None = None, model_name: str | None = None) -> str:
    active_phase, resolved_model = _resolve_model_identity(phase=phase, model_name=model_name)
    raw = f"{active_phase}:{resolved_model}:{prompt}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _cached_or_none(prompt: str, phase: int | None = None, model_name: str | None = None) -> str | None:
    return _response_cache.get(_cache_key(prompt, phase=phase, model_name=model_name))


def _build_gemini():
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(
        model=cfg["llm"]["gemini_model"],
        google_api_key=GEMINI_API_KEY,
        temperature=cfg["llm"]["temperature"],
        max_output_tokens=cfg["llm"]["max_tokens"],
    )


def _build_ollama(model_name: str | None = None):
    """
    Builds a local Ollama chat LLM client.
    Default model: qwen2.5:7b (user-installed, 4.7 GB).
    NOTE: nomic-embed-text is an EMBEDDING model — it cannot be used here for generation.
          It is used separately in src/evidence/ranker.py and src/consistency/self_consistency.py.
    """
    from langchain_community.chat_models import ChatOllama
    resolved_model = model_name or cfg["llm"]["local_model"]  # defaults to qwen2.5:7b
    logger.info(f"Using local Ollama chat model: {resolved_model}")
    return ChatOllama(
        model=resolved_model,
        temperature=cfg["llm"]["temperature"],
    )


def get_llm(phase: int | None = None, model_name: str | None = None):
    """
    Returns the LLM client for the configured phase.
    Phase 1 → Gemini (default)
    Phase 2 → Ollama local model (model_name overrides config default)
    """
    active_phase = phase or cfg["llm"]["phase"]
    if active_phase == 1:
        if not GEMINI_API_KEY:
            raise EnvironmentError(
                "GEMINI_API_KEY is not set. Add it to your .env file."
            )
        return _build_gemini()
    elif active_phase == 2:
        return _build_ollama(model_name=model_name)
    else:
        raise ValueError(f"Unknown LLM phase: {active_phase}. Must be 1 or 2.")


def _invoke_with_timeout(llm, message, timeout: float = 20.0) -> str:
    """Executes llm.invoke with a strict wall-clock timeout."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(llm.invoke, [message])
        try:
            response = future.result(timeout=timeout)
            return response.content.strip()
        except concurrent.futures.TimeoutError:
            raise TimeoutError(f"LLM request timed out after {timeout} seconds.")


def generate(
    prompt: str,
    temperature: float | None = None,
    phase: int | None = None,
    timeout: float = 20.0,
    model_name: str | None = None,
) -> str:
    """
    Generate a single response from the active LLM with:
      - Session-level cache (same prompt → same response, no API call)
      - Automatic retry on transient failures
      - Strict wall-clock timeout
      - Clear quota error handling with exponential back-off
      - Optional model_name override for Phase 2 Ollama calls
    """
    global _quota_exhausted
    import time
    from langchain_core.messages import HumanMessage

    # ── Cache hit: skip API call entirely ─────────────────────────────────────
    cached = _cached_or_none(prompt, phase=phase, model_name=model_name)
    if cached is not None:
        logger.debug("Cache hit — returning cached LLM response.")
        return cached

    llm = get_llm(phase, model_name=model_name)
    if temperature is not None:
        llm.temperature = temperature

    message = HumanMessage(content=prompt)

    for attempt in range(2):
        try:
            result = _invoke_with_timeout(llm, message, timeout=timeout)
            _response_cache[_cache_key(prompt, phase=phase, model_name=model_name)] = result
            return result
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "quota" in err_str.lower():
                _quota_exhausted = True
                logger.warning("Gemini quota hit — setting quota_exhausted flag.")
                if attempt == 0:
                    time.sleep(3.0)
                    continue
                raise RuntimeError(
                    "Gemini API rate limit reached (HTTP 429). The free-tier quota was temporarily exceeded. "
                    "Please wait a few seconds and try again, or switch to Local Ollama (qwen2.5:7b) in the Model selector."
                ) from e
            if attempt == 1 or isinstance(e, TimeoutError):
                raise e
            time.sleep(1.0)
    return ""


def generate_samples(
    prompt: str,
    n: int,
    phase: int | None = None,
    timeout_per_sample: float = 12.0,
    model_name: str | None = None,
) -> list[str]:
    """
    Generate N stochastic samples from the same LLM for self-consistency.
    Uses consistency_temperature for randomness.

    Rate-limit protections:
      - If _quota_exhausted is True (a 429 was seen earlier), generates at most 1 sample.
      - Paces requests with 0.6s sleep between calls.
      - Stops early on quota / timeout errors and returns what was collected.
      - model_name: Ollama model override for Phase 2 (e.g. "qwen2.5:7b").
    """
    global _quota_exhausted
    import time
    from langchain_core.messages import HumanMessage

    effective_n = 1 if _quota_exhausted else n

    llm = get_llm(phase, model_name=model_name)
    temp = cfg["llm"]["consistency_temperature"]
    llm.temperature = temp

    message = HumanMessage(content=prompt)
    samples = []

    for i in range(effective_n):
        try:
            if i > 0:
                time.sleep(0.6)
            sample_text = _invoke_with_timeout(llm, message, timeout=timeout_per_sample)
            if sample_text:
                samples.append(sample_text)
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "quota" in err_str.lower():
                _quota_exhausted = True
                logger.warning(f"Self-consistency sample {i+1}/{effective_n} hit quota — stopping early.")
            else:
                logger.warning(f"Self-consistency sample {i+1}/{effective_n} failed: {e}")
            break

    return samples if samples else [prompt]
