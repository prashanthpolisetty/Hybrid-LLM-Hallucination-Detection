"""Collect independent training answers from questions only, with explicit call limits."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config_loader import cfg
from src.consistency.self_consistency import CONSISTENCY_PROMPT
from src.llm.client import generate_samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-calls", type=int, required=True)
    args = parser.parse_args()
    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    if not isinstance(questions, list) or not all(isinstance(q, str) and q.strip() for q in questions):
        parser.error("Expected a JSON list of question strings")
    n = cfg["self_consistency"]["num_samples"]
    if n < 2 or args.max_calls < n:
        parser.error("Allow enough calls for at least two samples per question")
    output = args.output
    data = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {}
    if not isinstance(data, dict):
        parser.error("Output must contain a question-to-samples mapping")
    remaining = args.max_calls
    for question in dict.fromkeys(questions):
        if question in data:
            continue
        if remaining < n:
            print("Budget reached. Rerun with the same output to resume.")
            break
        samples = generate_samples(CONSISTENCY_PROMPT.format(question=question), n=n, phase=1)
        remaining -= n
        if len(samples) != n:
            raise SystemExit("Sampling incomplete. Previous completed questions are saved.")
        data[question] = samples
        temp = output.with_suffix(".json.tmp")
        temp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        temp.replace(output)
    print(f"Saved {len(data)} questions to {output}")


if __name__ == "__main__":
    main()
