"""
src/datasets/halueval_loader.py
───────────────────────────────
Loads genuine hallucinated and factual QA examples from HaluEval.
Provides parsed records:
  - id: str
  - question: str
  - claim: str (the answer being verified)
  - evidence: list[str] (knowledge passages from dataset)
  - label: int (0=Supported, 1=Contradicted)
"""
from __future__ import annotations
import logging
from pathlib import Path
import pandas as pd
from src.datasets.label_mapper import normalize_halueval_label, NormalizedLabel

logger = logging.getLogger(__name__)

DEFAULT_PATH = Path("data/raw/halueval_qa_samples.parquet")


def load_halueval_qa(
    path: Path | str = DEFAULT_PATH,
    limit: int | None = None,
) -> list[dict]:
    """
    Loads HaluEval QA records and structures them into standardized claim verification records.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"HaluEval file not found at: {file_path}")

    df = pd.read_parquet(file_path)
    if limit:
        df = df.iloc[:limit]

    records = []
    for idx, row in df.iterrows():
        question = str(row.get("question", "")).strip()
        answer = str(row.get("answer", "")).strip()
        knowledge = str(row.get("knowledge", "")).strip()
        raw_label = row.get("hallucination", "")
        norm_label = normalize_halueval_label(raw_label)

        if norm_label not in (NormalizedLabel.SUPPORTED, NormalizedLabel.CONTRADICTED):
            continue

        # Split knowledge into passages if multi-sentence
        passages = [p.strip() for p in knowledge.split("\n") if p.strip()]
        if not passages:
            passages = [knowledge] if knowledge else []

        records.append({
            "id": f"halueval_qa_{idx}",
            "question": question,
            "claim": answer,
            "evidence": passages,
            "label": int(norm_label),
            "source": "HaluEval",
            "group_id": question,  # for leakage-safe splitting
        })

    logger.info(f"Loaded {len(records)} valid records from HaluEval QA.")
    return records
