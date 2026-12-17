"""Gradio entry point for the hosted verifier. This path requires no paid API."""
import os
import logging
import time
os.environ["HOSTED_APP"] = "1"

import gradio as gr
import spaces
import torch
torch.set_num_threads(2)
from src.llm import space_cpu
from src.pipeline import run_pipeline


@spaces.GPU(duration=45)
def generate_on_gpu(prompt, temperature, count):
    chat = space_cpu.CPUChat()
    chat.device = "cuda"
    chat.temperature = temperature
    return chat.draw(prompt, count)


_cpu_until = 0.0


class HostedChat:
    managed_gpu = True
    temperature = 0.0

    def invoke(self, messages):
        from types import SimpleNamespace
        return SimpleNamespace(content=self.draw(messages[-1].content, 1)[0])

    def draw(self, prompt, count):
        global _cpu_until
        if time.monotonic() >= _cpu_until:
            try:
                return generate_on_gpu(prompt, self.temperature, count)
            except Exception as exc:
                # A free accelerator can disappear between requests. Use ordinary
                # CPU inference for the next five minutes without retrying the GPU.
                logging.warning("ZeroGPU unavailable (%s). Switching to CPU.", type(exc).__name__)
                _cpu_until = time.monotonic() + 300
        cpu = space_cpu.CPUChat()
        cpu.temperature = self.temperature
        return cpu.draw(prompt, count)


space_cpu.hosted_chat = HostedChat


from pathlib import Path
from src.verifier_view import draft, progress, report


def check(question):
    question = (question or "").strip()
    if not 1 <= len(question) <= 500:
        raise gr.Error("Enter a question of up to 500 characters.")
    start = time.monotonic()
    answer, claims = "", []
    seen = set()
    any_high = False
    yield progress(0, "Generating a draft answer…"), ""
    try:
        for event in run_pipeline(question, phase=1):
            data = event["data"]
            key = event["stage"], event["status"]
            if key == ("xgboost_scoring", "done") and data["risk_label"] == "HIGH":
                any_high = True
            if key in seen:
                continue
            seen.add(key)
            if key == ("llm_generation", "done"):
                answer = data["answer"]
                index, text = 1, "Identifying factual claims…"
            elif key == ("claim_extraction", "done"):
                claims = data["claims"]
                index, text = 2, f"Claims found · {len(claims)}. Comparing model samples and searching the web…"
            elif key == ("self_consistency", "done"):
                index, text = 2, "Sample check complete. Collecting web passages…"
            elif key == ("nli_verification", "start"):
                index, text = 3, "Comparing each claim with the retrieved passages…"
            elif key == ("xgboost_scoring", "start"):
                index, text = 4, "Combining evidence and consistency signals…"
            elif key == ("mitigation", "start") and any_high:
                index, text = 4, "Drafting a correction from the evidence…"
            elif key == ("post_verification", "start") and any_high:
                index, text = 4, "Checking the proposed correction…"
            elif event["stage"] == "complete":
                yield progress(5, "Verification complete", data["metrics"]["total_ms"]/1000), report(data)
                return
            else:
                continue
            yield progress(index, text, time.monotonic() - start), draft(answer, claims)
    except Exception:
        logging.exception("Verification could not finish")
        yield progress(-1, "Verification interrupted. Please retry.", time.monotonic() - start), draft(answer, claims)


with gr.Blocks(title="Hybrid LLM Verifier") as demo:
    gr.HTML("""<header class="vf mast"><div class="brand"><span class="mark">✓</span>
    <span>Hybrid LLM Verifier</span></div><span class="tag">Research demo</span></header>
    <section class="vf intro"><h1>Check an AI answer</h1>
    <p>Ask a question. See which claims the sources support, contradict or leave open.</p></section>""")
    with gr.Row(elem_id="compose"):
        question = gr.Textbox(label="Question", show_label=False, container=False, lines=1,
                              placeholder="Ask a factual question…", max_lines=4, scale=5, elem_id="ask")
        button = gr.Button("Check answer →", variant="primary", scale=1, min_width=155, elem_id="verify")
    gr.Examples([["What is the capital of Australia?"], ["Who first walked on the Moon?"],
                 ["Why does ice float?"]], inputs=question, label="Try a question")
    steps = gr.HTML(progress())
    output = gr.HTML("")
    gr.HTML("""<div class="vf note">Qwen 2.5 · MiniLM · DeBERTa NLI · Evidence rules<br>
    Search providers may receive your question. Avoid private information. First run may take a minute.</div>""")
    gr.on(triggers=[button.click, question.submit], fn=check, inputs=question,
          outputs=[steps, output], concurrency_limit=1, show_progress="minimal")

if __name__ == "__main__":
    demo.queue(max_size=5).launch(css=Path(__file__).with_name("src").joinpath("verifier.css").read_text())
