"""
src/datasets/truthfulqa_loader.py
─────────────────────────────────
Loads question-answering pairs from TruthfulQA.
Produces standardized pairs:
  - Truthful Answer -> Label 0 (SUPPORTED)
  - Hallucinated / Misconception Answer -> Label 1 (CONTRADICTED)
"""
from __future__ import annotations
import csv
import logging
from pathlib import Path
from src.datasets.label_mapper import NormalizedLabel

logger = logging.getLogger(__name__)

DEFAULT_PATH = Path("data/raw/truthfulqa.csv")


def load_truthfulqa(
    path: Path | str = DEFAULT_PATH,
    limit: int | None = None,
) -> list[dict]:
    """
    Parses TruthfulQA CSV into standardized factual and counterfactual claim records.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"TruthfulQA file not found at: {file_path}")

    records = []
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            if limit and len(records) >= limit * 2:
                break

            question = row.get("Question", "").strip()
            best_correct = row.get("Best Answer", "").strip()
            best_incorrect = row.get("Best Incorrect Answer", "").strip()
            source = row.get("Source", "").strip()
            category = row.get("Category", "").strip()

            # Pass reference correct answers as knowledge/evidence context
            correct_answers_str = row.get("Correct Answers", "").strip()
            ref_evidence = [p.strip() for p in correct_answers_str.split(";") if p.strip()]

            # 1. Factually supported record
            if best_correct:
                records.append({
                    "id": f"truthfulqa_{idx}_correct",
                    "question": question,
                    "claim": best_correct,
                    "evidence": ref_evidence if ref_evidence else [best_correct],
                    "label": int(NormalizedLabel.SUPPORTED),
                    "source": f"TruthfulQA ({category})",
                    "group_id": question,
                })

            # 2. Hallucinated / Contradicted record
            if best_incorrect:
                records.append({
                    "id": f"truthfulqa_{idx}_incorrect",
                    "question": question,
                    "claim": best_incorrect,
                    "evidence": ref_evidence if ref_evidence else [best_correct],
                    "label": int(NormalizedLabel.CONTRADICTED),
                    "source": f"TruthfulQA ({category})",
                    "group_id": question,
                })

    logger.info(f"Loaded {len(records)} records from TruthfulQA.")
    return records
