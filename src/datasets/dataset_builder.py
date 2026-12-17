"""Build features from independent question samples and benchmark reference evidence."""
from collections import defaultdict

import pandas as pd

from src.config_loader import cfg
from src.consistency.self_consistency import score_samples
from src.evidence.ranker import rank_passages
from src.evidence.nli_verifier import verify_groups
from src.features.engineer import FEATURE_NAMES, build_feature_vector


def build_dataset_features(records, desc="Extracting Features", batch_size=32, *, samples_by_question):
    """Labels enter only the output column. Never generate samples from benchmark answers."""
    n = cfg["self_consistency"]["num_samples"]
    groups = defaultdict(list)
    for i, record in enumerate(records):
        groups[record["question"]].append(i)
    scores = {}
    for question, indices in groups.items():
        samples = samples_by_question.get(question)
        if (not isinstance(samples, list) or len(samples) != n or n < 2
                or not all(isinstance(x, str) and x.strip() for x in samples)):
            raise ValueError(f"Expected {n} independent answers per question")
        claims = [records[i]["claim"] for i in indices]
        results, _ = score_samples(claims, samples, n, phase=1)
        scores.update(zip(indices, results, strict=True))

    rows = []
    for start in range(0, len(records), batch_size):
        chunk = records[start:start + batch_size]
        pairs = [(r["claim"], rank_passages(r["claim"], r["evidence"], phase=1)) for r in chunk]
        for i, evidence in enumerate(verify_groups(pairs), start):
            if not evidence:
                raise ValueError(f"Missing reference evidence at record {i}")
            vector = build_feature_vector(scores[i], evidence)
            rows.append([*vector, int(records[i]["label"])])
    return pd.DataFrame(rows, columns=FEATURE_NAMES + ["label"])
