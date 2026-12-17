"""Presentation for the hosted Space. All model and network content is untrusted."""
from html import escape
from urllib.parse import urlsplit, unquote

from src.config_loader import is_authoritative

LABELS = {"HIGH": ("bad", "Contradicted"), "LOW": ("good", "Supported"),
          "UNVERIFIED": ("warn", "Unverified")}
STEPS = ("Answer", "Claims", "Cross-check", "Evidence", "Verdict")


def progress(index=-1, message="Ready for a question", seconds=None):
    items = []
    for i, title in enumerate(STEPS):
        state = "done" if i < index else "now" if i == index else ""
        mark = "✓" if i < index else str(i + 1)
        items.append(f'<div class="step {state}"><b>{mark}</b>{title}</div>')
    elapsed = "" if seconds is None else f"<span>{seconds:.1f} s</span>"
    return (f'<div class="vf"><div class="track">{"".join(items)}</div>'
            f'<div class="line" role="status"><span>{escape(message)}</span>{elapsed}</div></div>')


def draft(answer, claims):
    if not answer:
        return ""
    lines = "".join(f'<li>{escape(c["text"])}</li>' for c in claims)
    return (f'<section class="vf paper"><div class="kicker">Draft · awaiting verification</div>'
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
    return (f'<div class="citation"><span>{label}</span> '
            f'<a href="{escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">{escape(name)} ↗</a>'
            f'<details><summary>{action}</summary>{body}</details></div>')


def claim_view(claim, number):
    tone, label = LABELS[claim["risk_label"]]
    evidence = sorted(claim["evidence"], key=lambda e: max(e["entailment_prob"], e["contradiction_prob"]), reverse=True)
    grouped = {}
    for item in evidence:
        grouped.setdefault(item["source_url"], []).append(item)
    links = "".join(citation(items[0], items[1:]) for items in grouped.values())
    score = claim["consistency"]["consistency_score"]
    similarity = "Unavailable" if score is None else f"{score:.2f}"
    return (f'<section class="vf paper"><div class="line"><b>Claim {number}</b>'
            f'<span class="pill {tone}">{label}</span></div>'
            f'<div class="claim">{escape(claim["claim_text"])}</div>'
            f'<p>{escape(claim["explanation"])}</p>'
            f'{links}<details class="signals"><summary>Model signals</summary>'
            f'<p>Mean sample similarity · {similarity} (cosine similarity)</p>'
            + (f'<p>Strongest support · {max(e["entailment_prob"] for e in evidence):.0%} &nbsp; '
               f'Strongest contradiction · {max(e["contradiction_prob"] for e in evidence):.0%}</p>'
               if evidence else "<p>No evidence scores available.</p>")
            + '<p>These scores measure model agreement and passage relevance to the claim. They do not measure the probability that a claim is true.</p></details></section>')


def report(result):
    tone, label = LABELS[result["overall_risk_label"]]
    claims = result["claim_results"]
    metrics = result["metrics"]
    sources = {e["source_url"] for c in claims for e in c["evidence"] if is_authoritative(e["source_url"])}
    supported = sum(c["risk_label"] == "LOW" for c in claims)
    summary = f"{supported} of {len(claims)} supported" if claims else "No factual claims extracted"
    stats = [(summary, "Claims"), (len(sources), "Cited pages"), (metrics["llm_attempts"], "Generation calls")]
    html = (f'<section class="vf paper"><div class="line"><b>Original answer</b>'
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
    html += "".join(claim_view(c, i) for i, c in enumerate(claims, 1))
    html += '<details class="vf paper"><summary>Processing times and sample answers</summary>'
    for key, name in (("original_answer_ms", "Original answer"), ("consistency_ms", "Sample comparison"),
                      ("retrieval_ms", "Web retrieval"), ("nli_ms", "Evidence inference")):
        html += f'<div class="line"><span>{name}</span><b>{metrics[key]/1000:.2f} s</b></div>'
    html += "<p>Retrieval and sample comparison overlap. The hosted model requests two samples in one batch.</p>"
    if claims:
        for i, sample in enumerate(claims[0]["consistency"]["samples"], 1):
            html += f'<p><b>Sample {i}</b> · {escape(sample)}</p>'
    return html + '</details>'
