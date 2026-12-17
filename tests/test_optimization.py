"""Offline regression tests. No provider, model download or HTTP client needed."""
import json
import sys
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.consistency.self_consistency import score_samples
from src.datasets.dataset_builder import build_dataset_features
from src.llm import client
from src.mitigation.corrector import verify_correction
from src.pipeline import run_pipeline


class Optimization(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        client._response_cache.clear()
        self.addCleanup(client._response_cache.clear)
        stack.enter_context(patch.dict(sys.modules, {
            "langchain_core.messages": SimpleNamespace(HumanMessage=SimpleNamespace)
        }))
        self.llm = Mock()
        self.llm.invoke.return_value = SimpleNamespace(content="Example answer.")
        stack.enter_context(patch("src.llm.client.get_llm", return_value=self.llm))
        self.encoder = Mock()
        self.encoder.encode.side_effect = lambda texts, **kw: np.ones((len(texts), 3))
        for path in ["src.consistency.self_consistency", "src.evidence.ranker"]:
            stack.enter_context(patch(path + ".get_encoder", return_value=self.encoder))
        self.nli = Mock()
        self.nli.predict.side_effect = lambda pairs, **kw: [[0.01, 0.98, 0.01]] * len(pairs)
        stack.enter_context(patch("src.evidence.nli_verifier._get_encoder", return_value=self.nli))
        stack.enter_context(patch("src.evidence.nli_verifier._label_mapping",
                                  {0: "contradiction", 1: "entailment", 2: "neutral"}))
        for name in ["search", "scrape", "extract_claims", "save_query", "save_claim", "save_evidence"]:
            setattr(self, name, stack.enter_context(patch("src.pipeline." + name)))
        stack.enter_context(patch("src.claims.extractor.extract_claims", self.extract_claims))
        stack.enter_context(patch("src.detector.predictor._load_models"))
        stack.enter_context(patch("src.detector.predictor._model", None))
        self.search.return_value = [{"url": "https://nasa.gov/page#frag"}]
        self.scrape.return_value = ["Reference text."]

    def execute(self, n):
        self.extract_claims.return_value = [{"id": str(i), "text": f"Claim {i}"} for i in range(n)]
        result = list(run_pipeline(f"Question {n}?"))[-1]["data"]
        json.dumps(result, allow_nan=False)
        return result

    def test_shared_sampling_and_source_reuse(self):
        for n in (1, 3, 5, 10, 20):
            with self.subTest(claims=n):
                self.llm.reset_mock()
                self.scrape.reset_mock()
                self.nli.reset_mock()
                result = self.execute(n)
                self.assertEqual(result["overall_risk_label"], "LOW")
                self.assertEqual(self.llm.invoke.call_count, 3)
                self.assertEqual(result["metrics"]["llm_attempts"], 3)
                self.scrape.assert_called_once_with("https://nasa.gov/page")
                self.assertEqual(self.nli.predict.call_count, 1)
                self.assertEqual(len(result["claim_results"]), n)

    def test_one_correction(self):
        self.nli.predict.side_effect = [[[0.99, 0, 0.01]] * 5, [[0, 0.99, 0.01]] * 5]
        result = self.execute(5)
        self.assertEqual(result["overall_risk_label"], "HIGH")
        self.assertEqual(self.llm.invoke.call_count, 4)
        self.assertTrue(result["post_verification"]["verified"])

    def test_failed_or_partial_sampling(self):
        for samples in ([], ["only one"]):
            with patch("src.consistency.self_consistency.generate_samples", return_value=samples):
                result = self.execute(2)
                self.assertEqual(result["overall_risk_label"], "UNVERIFIED")
                self.assertIsNone(result["claim_results"][0]["consistency"]["stability"])

    def test_empty_claims(self):
        result = self.execute(0)
        self.assertEqual(result["overall_risk_label"], "UNVERIFIED")
        self.assertFalse(result["post_verification"]["verified"])
        self.assertEqual(self.llm.invoke.call_count, 1)

    def test_source_isolation_and_failure(self):
        self.search.side_effect = lambda text: [{"url": "https://nasa.gov/" + text[-1]}]
        def page(url):
            if url.endswith("1"):
                raise TimeoutError()
            return ["Evidence " + url[-1]]
        self.scrape.side_effect = page
        claims = self.execute(3)["claim_results"]
        self.assertEqual(claims[0]["evidence"][0]["passage"], "Evidence 0")
        self.assertEqual(claims[1]["retrieval_status"], "retrieval_failed")
        self.assertEqual(claims[2]["evidence"][0]["source_url"], "https://nasa.gov/2")

    def test_partial_correction(self):
        self.extract_claims.return_value = [{"id": "1", "text": "A"}, {"id": "2", "text": "B"}]
        self.nli.predict.side_effect = [[[0, 1, 0], [0, 0, 1]]]
        result = verify_correction("A and B", [{"passage": "Reference"}])
        self.assertEqual(result["status"], "partially_verified")
        self.assertFalse(result["verified"])

    def test_neutral(self):
        self.nli.predict.side_effect = [[[0, 0, 1]]]
        self.assertEqual(self.execute(1)["overall_risk_label"], "UNVERIFIED")

    def test_independent_sampling_on_cache_hit(self):
        self.execute(3)
        self.assertEqual(self.execute(3)["metrics"]["llm_attempts"], 2)

    def test_sentence_groups(self):
        self.encoder.encode.side_effect = None
        self.encoder.encode.return_value = np.array([[1,0],[0,1],[0,1],[1,0],[1,0]])
        results, _ = score_samples(["A", "B"], ["B. A.", "A."], 2)
        self.assertEqual([r["consistency_score"] for r in results], [1, 0.5])

    def test_labels_cannot_change_features(self):
        record = dict(question="Q", claim="C", evidence=["Reference"])
        rows = [dict(record, label=i) for i in range(2)]
        df = build_dataset_features(rows, samples_by_question={"Q": ["One", "Two"]})
        np.testing.assert_array_equal(df.iloc[0, :-1], df.iloc[1, :-1])
        self.assertEqual(df.label.tolist(), [0, 1])
        with self.assertRaises(ValueError):
            build_dataset_features(rows, samples_by_question={})
