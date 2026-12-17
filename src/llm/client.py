"""
src/llm/client.py
─────────────────
Dual-stage LLM interface:
  Phase 1 → Google Gemini API via LangChain
  Phase 2 → Local 3B-7B model via Ollama (for hallucination stress-testing)

Stochastic calls always bypass the deterministic cache.
"""
from __future__ import annotations
import hashlib
import logging
import concurrent.futures
from src.config_loader import cfg, GEMINI_API_KEY, CPU_CHAT, HOSTED

from collections import OrderedDict
from contextvars import ContextVar
from threading import Lock
from time import monotonic

logger = logging.getLogger(__name__)
_pool = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="generation")
_metrics = ContextVar("generation_metrics", default=None)
_response_cache = OrderedDict()
_lock = Lock()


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
    raw = repr((active_phase, resolved_model, cfg["llm"]["temperature"], cfg["llm"]["max_tokens"], prompt))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _build_gemini():
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(
        model=cfg["llm"]["gemini_model"],
        google_api_key=GEMINI_API_KEY,
        temperature=cfg["llm"]["temperature"],
        max_retries=0,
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
        if CPU_CHAT:
            from src.llm import space_cpu
            return getattr(space_cpu, "hosted_chat", space_cpu.CPUChat)()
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
    """Limit caller wait. A running synchronous provider call may finish later."""
    if CPU_CHAT:
        timeout = max(timeout, 120)
    metrics = _metrics.get()
    if metrics is not None:
        metrics["llm_attempts"] += 1
    if getattr(llm, "managed_gpu", False):
        # Stay on the Gradio request thread so ZeroGPU keeps its request context.
        return llm.invoke([message]).content.strip()
    future = _pool.submit(llm.invoke, [message])
    try:
        content = future.result(timeout=timeout).content
    except concurrent.futures.TimeoutError:
        future.cancel()
        raise TimeoutError("LLM request timed out") from None
    if isinstance(content, list):
        content = "".join(part if isinstance(part, str) else part.get("text", "")
                          for part in content)
    return content.strip()


def generate(
    prompt: str,
    temperature: float | None = None,
    phase: int | None = None,
    timeout: float = 20.0,
    model_name: str | None = None,
) -> str:
    import time
    from langchain_core.messages import HumanMessage

    cacheable = not HOSTED and (temperature if temperature is not None else cfg["llm"]["temperature"]) == 0
    key = _cache_key(prompt, phase, model_name)
    if cacheable:
        with _lock:
            entry = _response_cache.get(key)
            if entry and entry[0] > monotonic():
                _response_cache.move_to_end(key)
                return entry[1]

    llm = get_llm(phase, model_name=model_name)
    if temperature is not None:
        llm.temperature = temperature
    message = HumanMessage(content=prompt)
    for attempt in range(2):
        try:
            result = _invoke_with_timeout(llm, message, timeout)
            if not result:
                raise ValueError("Empty LLM response")
            if cacheable:
                with _lock:
                    _response_cache[key] = (monotonic() + 3600, result)
                    if len(_response_cache) > 128:
                        _response_cache.popitem(last=False)
            return result
        except Exception as exc:
            if attempt or isinstance(exc, (TimeoutError, ValueError)):
                raise
            time.sleep(3 if "429" in str(exc) else 1)


def generate_samples(prompt: str, n: int, phase: int | None = None,
                     timeout_per_sample: float = 12.0, model_name: str | None = None) -> list[str]:
    from langchain_core.messages import HumanMessage

    llm = get_llm(phase, model_name=model_name)
    llm.temperature = cfg["llm"]["consistency_temperature"]
    message = HumanMessage(content=prompt)
    if n > 1 and llm.temperature > 0 and getattr(llm, "managed_gpu", False) is True:
        metrics = _metrics.get()
        if metrics is not None:
            metrics["llm_attempts"] += 1
        return [text for text in llm.draw(prompt, n) if text]
    samples = []
    for _ in range(n):
        try:
            sample = _invoke_with_timeout(llm, message, timeout_per_sample)
            if sample:
                samples.append(sample)
        except Exception as exc:
            logger.warning("Stopped sampling (%s)", type(exc).__name__)
            break
    return samples
