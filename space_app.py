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
def generate_on_gpu(prompt, temperature):
    from types import SimpleNamespace
    chat = space_cpu.CPUChat()
    chat.device = "cuda"
    chat.temperature = temperature
    return chat.invoke([SimpleNamespace(content=prompt)]).content


_cpu_until = 0.0


class HostedChat:
    managed_gpu = True
    temperature = 0.0

    def invoke(self, messages):
        from types import SimpleNamespace
        global _cpu_until
        if time.monotonic() >= _cpu_until:
            try:
                return SimpleNamespace(content=generate_on_gpu(messages[-1].content, self.temperature))
            except Exception as exc:
                # A free accelerator can disappear between requests. Use ordinary
                # CPU inference for the next five minutes without retrying the GPU.
                logging.warning("ZeroGPU unavailable (%s). Switching to CPU.", type(exc).__name__)
                _cpu_until = time.monotonic() + 300
        cpu = space_cpu.CPUChat()
        cpu.temperature = self.temperature
        return cpu.invoke(messages)


space_cpu.hosted_chat = HostedChat


def check(question):
    question = question.strip()
    if not 1 <= len(question) <= 500:
        raise gr.Error("Enter a question of up to 500 characters.")
    yield "Generating an answer…", "", "", []
    for event in run_pipeline(question, phase=1):
        data = event["data"]
        if event["stage"] == "llm_generation" and event["status"] == "done":
            yield "Checking claims against independent answers and web evidence…", data["answer"], "", []
        if event["stage"] != "complete":
            continue
        rows = []
        for claim in data["claim_results"]:
            sources = list(dict.fromkeys(item["source_url"] for item in claim["evidence"]))
            rows.append([claim["claim_text"], claim["risk_label"], claim["explanation"],
                         "\n".join(sources) or "No source found"])
        metrics = data["metrics"]
        verdict = {"LOW": "Supported", "HIGH": "Contradiction detected",
                   "UNVERIFIED": "Insufficient or conflicting evidence"}[data["overall_risk_label"]]
        status = f"{verdict} · {metrics['total_ms']/1000:.1f}s · {metrics['llm_attempts']} generation attempts"
        correction = data["corrected_answer"]
        if correction:
            correction = data["post_verification"]["summary"] + "\n\n" + correction
        yield status, data["original_answer"], correction or "No correction issued.", rows


with gr.Blocks(title="Hybrid LLM Verifier") as demo:
    gr.Markdown("# Hybrid LLM Verifier\nAsk a factual question. Compare the answer with retrieved evidence and independent model samples.")
    question = gr.Textbox(label="Question", placeholder="Who first walked on the Moon?", max_lines=4)
    button = gr.Button("Check answer", variant="primary")
    gr.Examples([["What is the capital of Australia?"], ["Who first walked on the Moon?"]], inputs=question)
    status = gr.Textbox(label="Verification status", interactive=False)
    original = gr.Textbox(label="Original model answer", interactive=False)
    correction = gr.Textbox(label="Proposed correction and verification", interactive=False)
    table = gr.Dataframe(headers=["Claim", "Risk", "Reason", "Sources"], interactive=False, wrap=True)
    gr.Markdown("Research demo by Polisetty Prashanth · Qwen 2.5 · MiniLM · DeBERTa NLI · Evidence rules. "
                "Queries may reach search providers. Avoid private information. First run downloads model weights.")
    gr.on(triggers=[button.click, question.submit], fn=check, inputs=question,
          outputs=[status, original, correction, table], concurrency_limit=1)

if __name__ == "__main__":
    demo.queue(max_size=5).launch()
