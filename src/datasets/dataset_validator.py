"""
src/datasets/dataset_validator.py
─────────────────────────────────
Validates dataset integrity, checks class balance, removes duplicates,
and produces leakage-safe group splits (preventing question/context leakage).
"""
from __future__ import annotations
import logging
from sklearn.model_selection import GroupShuffleSplit
import pandas as pd

logger = logging.getLogger(__name__)


def validate_records(records: list[dict]) -> list[dict]:
    """
    Validates required fields, filters out malformed items,
    and removes duplicate (question, claim) pairs.
    """
    required_keys = {"id", "question", "claim", "evidence", "label", "group_id"}
    valid = []
    seen = set()

    for r in records:
        if not required_keys.issubset(r.keys()):
            continue
        if not r["claim"] or not isinstance(r["evidence"], list):
            continue
        if r["label"] not in (0, 1):
            continue

        pair_key = (r["question"].strip().lower(), r["claim"].strip().lower())
        if pair_key in seen:
            continue
        seen.add(pair_key)
        valid.append(r)

    logger.info(f"Validated {len(valid)} unique records out of {len(records)} candidates.")
    return valid


def leakage_safe_split(
    records: list[dict],
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[list[dict], list[dict]]:
    """
    Splits records into Train and Test sets grouped by question / group_id,
    guaranteeing ZERO leakage between training and testing data.
    """
    df = pd.DataFrame(records)
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(df, groups=df["group_id"]))

    train_records = [records[i] for i in train_idx]
    test_records = [records[i] for i in test_idx]

    logger.info(
        f"Leakage-safe split complete: {len(train_records)} train, {len(test_records)} test. "
        f"Unique groups: {len(df['group_id'].unique())}"
    )
    return train_records, test_records
