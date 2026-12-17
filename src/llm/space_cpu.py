"""Small, keyless hosted fallback. Keep a single CPU model per process."""
from functools import lru_cache
from threading import Lock
from types import SimpleNamespace

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
_lock = Lock()


@lru_cache(maxsize=1)
def load():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL).eval()
    return tokenizer, model


class CPUChat:
    temperature = 0.0
    device = "cpu"

    def invoke(self, messages):
        return SimpleNamespace(content=self.draw(messages[-1].content, 1)[0])

    def draw(self, text, count):
        import torch
        with _lock, torch.inference_mode():
            tokenizer, model = load()
            model.to(self.device)
            prompt = tokenizer.apply_chat_template(
                [{"role": "system", "content": "Answer concisely in English. Use at most 2 sentences."},
                 {"role": "user", "content": text}],
                tokenize=False, add_generation_prompt=True,
            )
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=3072).to(self.device)
            options = {"temperature": self.temperature} if self.temperature > 0 else {}
            tokens = model.generate(**inputs, max_new_tokens=80, num_return_sequences=count, do_sample=bool(options), **options)
            return [s.strip() for s in tokenizer.batch_decode(
                tokens[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)]
