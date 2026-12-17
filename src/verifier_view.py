"""Presentation for the hosted Space. All model and network content is untrusted."""
from html import escape
from urllib.parse import urlsplit, unquote

from src.config_loader import is_authoritative

LABELS = {"HIGH": ("bad", "Contradicted"), "LOW": ("good", "Supported"),
          "UNVERIFIED": ("warn", "Unverified")}
STEPS = ("Answer", "Claims", "Cross-check", "Evidence", "Verdict")


def header():
    """Decorative orbital mesh. The status timeline below uses only pipeline events."""
    rings = "".join(f'<i style="--az:{15*i}deg"></i>' for i in range(12))
    return f"""
    <div class="vf mast">
      <div class="brand"><span class="mark" aria-hidden="true"></span>Hybrid LLM Verifier</div>
      <span class="tag">Research demo</span>
    </div>
    <section class="vf intro">
      <div class="hero-copy">
        <div class="eyebrow">AI fact-checking</div>
        <h1>Check the <em>facts.</em></h1>
        <p>Ask a question. See the AI answer, then check each claim against the sources.</p>
      </div>
      <div class="orb" aria-hidden="true">
        <div class="halo"></div><div class="halo outer"></div>
        <div class="planet"><div class="gridspin">{rings}</div>
        <div class="sweep"></div></div>
        <div class="orbit"><i></i></div><div class="orbit second"><i></i></div>
        <div class="pin"><span></span></div>
      </div>
    </section>"""


def progress(index=-1, message="Ready for a question", seconds=None):
    items = []
    for i, title in enumerate(STEPS):
        state = "done" if i < index else "now" if i == index else ""
        mark = "✓" if i < index else str(i + 1)
        current = ' aria-current="step"' if state == "now" else ""
        items.append(f'<li class="step {state}"{current}><b>{mark}</b>{title}</li>')
    elapsed = "" if seconds is None and index < 0 else f'<span class="elapsed" aria-hidden="true">{seconds or 0:.1f} s</span>'
    running = 0 <= index < len(STEPS)
    state = "active" if running else "complete" if index == len(STEPS) else "idle"
    indicator = f"Step {index+1} / {len(STEPS)}" if running else "Complete" if state == "complete" else "Ready" if seconds is None else "Interrupted"
    return (f'<section class="vf pipeline {state}"><div class="line"><b>Verification process</b>'
            f'<span class="phase">{indicator}</span></div><ol class="track">{"".join(items)}</ol>'
            f'<div class="line status-text"><span role="status">{escape(message)}</span>{elapsed}</div></section>')


def draft(answer, claims):
    if not answer:
        return ""
    lines = "".join(f'<li>{escape(c["text"])}</li>' for c in claims)
    return (f'<section class="vf paper draft"><div class="kicker">Draft · awaiting verification</div>'
            f'<div class="answer">{escape(answer)}</div>'
            + (f'<ol>{lines}</ol>' if len(claims) > 1 else "") + "</section>")


def citation(item, related=()):
    url = item.get("source_url", "")
    if not url or not url.startswith(("https://", "http://")) or not is_authoritative(url):
        return ""
    parts = urlsplit(url)
    title = unquote(parts.path.rstrip("/").split("/")[-1]).replace("_", " ")
    name = parts.hostname + (" / " + title[:75] if title else "")
    passages = [item, *related]
    def position(entry):
        return {"entailment": "Supports", "contradiction": "Contradicts"}.get(entry.get("verdict"), "Neutral")
    label = position(item) if len({position(e) for e in passages}) == 1 else "Mixed"
    body = "".join(f'<p><b>{position(e)}</b> · {escape(e["passage"])}</p>' for e in passages)
    action = "Read passage" if not related else f"Read {len(passages)} passages"
    return (f'<div class="citation"><span class="relation {label.lower()}">{label}</span> '
            f'<a href="{escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">{escape(name)} ↗</a>'
            f'<details><summary>{action}</summary>{body}</details></div>')


def meter(label, value, tone):
    percent = max(0, min(100, round(value * 100)))
    return (f'<div class="meter {tone}"><div class="line"><span>{label}</span><b>{percent}%</b></div>'
            f'<div class="rail" aria-hidden="true"><i style="width:{percent}%"></i></div></div>')


def claim_view(claim, number):
    tone, label = LABELS[claim["risk_label"]]
    evidence = sorted(claim["evidence"], key=lambda e: max(e["entailment_prob"], e["contradiction_prob"]), reverse=True)
    grouped = {}
    for item in evidence:
        grouped.setdefault(item["source_url"], []).append(item)
    links = "".join(citation(items[0], items[1:]) for items in grouped.values())
    score = claim["consistency"]["consistency_score"]
    similarity = "Unavailable" if score is None else f"{score:.2f}"
    bars = ""
    if evidence:
        bars = (meter("Support", max(e["entailment_prob"] for e in evidence), "pos")
                + meter("Contradiction", max(e["contradiction_prob"] for e in evidence), "neg"))
    risk = claim.get("risk_score")
    risk_meter = meter("Detector risk score", risk, "neg") if risk is not None else ""
    return (f'<section class="vf paper claim-card" style="--delay:{min(number, 5)*65}ms"><div class="line"><b>Claim {number}</b>'
            f'<span class="pill {tone}">{label}</span></div>'
            f'<div class="claim">{escape(claim["claim_text"])}</div>'
            f'<p>{escape(claim["explanation"])}</p>'
            f'{risk_meter}{bars}{links}<details class="signals"><summary>Model signals</summary>'
            f'<p>Mean sample similarity · {similarity} (cosine similarity)</p>'
            + '<p>Each bar shows the strongest score across passages. Scores can come from different pages and do not estimate factual accuracy.</p></details></section>')


def report(result):
    tone, label = LABELS[result["overall_risk_label"]]
    claims = result["claim_results"]
    metrics = result["metrics"]
    sources = {e["source_url"] for c in claims for e in c["evidence"] if is_authoritative(e["source_url"])}
    supported = sum(c["risk_label"] == "LOW" for c in claims)
    summary = f"{supported} of {len(claims)} supported" if claims else "No factual claims extracted"
    stats = [(summary, "Claims"), (len(sources), "Cited pages"), (metrics["llm_attempts"], "Generation calls")]
    domains = {urlsplit(url).hostname for url in sources}
    stats[1] = (f"{len(sources)} · {len(domains)} " + ("domain" if len(domains) == 1 else "domains"), "Cited pages")
    risk = {"HIGH": "High", "LOW": "Low", "UNVERIFIED": "Unknown"}[result["overall_risk_label"]]
    stats.insert(0, (risk, "Answer risk"))
    html = '<div class="report-grid"><div class="overview">'
    html += (f'<section class="vf paper verdict {tone}-edge"><div class="line"><b>Original answer</b>'
            f'<span class="pill {tone}">{label}</span></div>'
            f'<div class="answer">{escape(result["original_answer"])}</div>')
    if result.get("corrected_answer"):
        post = result["post_verification"]
        title = "Verified correction" if post["verified"] else "Proposed correction · unverified"
        html += (f'<div class="fix"><b>{title}</b><div class="claim">{escape(result["corrected_answer"])}</div>'
                 f'<p>{escape(post["summary"])}</p></div>')
    elif tone == "bad":
        html += "<p>Correction unavailable. Review the conflicting passages below.</p>"
    html += '<div class="stats">' + "".join(f'<div>{key}<strong>{value}</strong></div>' for value, key in stats) + '</div></section>'

    html += '<details class="vf paper"><summary>Processing times and sample answers</summary>'
    for key, name in (("original_answer_ms", "Original answer"), ("consistency_ms", "Sample comparison"),
                      ("retrieval_ms", "Web retrieval"), ("nli_ms", "Evidence inference")):
        html += f'<div class="line"><span>{name}</span><b>{metrics[key]/1000:.2f} s</b></div>'
    html += "<p>Retrieval and sample comparison overlap. The hosted model requests two samples in one batch.</p>"
    if claims:
        for i, sample in enumerate(claims[0]["consistency"]["samples"], 1):
            html += f'<p><b>Sample {i}</b> · {escape(sample)}</p>'
    html += '</details></div><div class="analysis">'
    if claims:
        html += '<div class="vf evidence-head">Claim analysis</div>'
        html += "".join(claim_view(c, i) for i, c in enumerate(claims, 1))
    return html + '</div></div>'
