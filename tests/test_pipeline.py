"""
tests/test_pipeline.py
──────────────────────
End-to-end pipeline, Stage 8 post-correction verification, mitigation guard,
and LLM cache-key isolation tests (mocked LLM & web retrieval).
"""
from __future__ import annotations
import unittest
from unittest.mock import patch

from src.llm.client import _cache_key
from src.llm.embedder import get_encoder
from src.mitigation.corrector import correct_multiple, verify_correction
from src.pipeline import run_pipeline


class TestLLMCacheIsolation(unittest.TestCase):
    def test_cache_key_isolates_phase_and_model(self):
        prompt = "Who was the first person on the Moon?"
        k_gemini = _cache_key(prompt, phase=1)
        k_ollama_default = _cache_key(prompt, phase=2, model_name="qwen2.5:7b")
        k_ollama_alt = _cache_key(prompt, phase=2, model_name="llama3.2:3b")

        self.assertNotEqual(k_gemini, k_ollama_default)
        self.assertNotEqual(k_ollama_default, k_ollama_alt)
        self.assertEqual(k_ollama_default, _cache_key(prompt, phase=2, model_name="qwen2.5:7b"))


class TestMitigationAndPostVerification(unittest.TestCase):
    def test_correct_multiple_skips_llm_when_no_evidence(self):
        with patch("src.mitigation.corrector.generate") as mock_gen:
            out = correct_multiple(
                question="Who landed on Mars in 1985?",
                original_answer="Apollo 18 astronauts landed on Mars in 1985.",
                flagged_claims=[{"claim_id": "C1", "claim_text": "Apollo 18 landed on Mars.", "evidence": []}],
                phase=2,
                model_name="qwen2.5:7b",
            )
            mock_gen.assert_not_called()
            self.assertTrue(out.startswith("Correction unavailable:"))

    def test_correct_multiple_forwards_model_name(self):
        with patch("src.mitigation.corrector.generate", return_value="Apollo 11 landed on the Moon in 1969.") as mock_gen:
            out = correct_multiple(
                question="Did Apollo 18 land on Mars?",
                original_answer="Apollo 18 landed on Mars in 1985.",
                flagged_claims=[{
                    "claim_id": "C1",
                    "claim_text": "Apollo 18 landed on Mars in 1985.",
                    "evidence": [{"passage": "Apollo 11 landed on the Moon in 1969.", "source_url": "https://nasa.gov/ap11"}],
                }],
                phase=2,
                model_name="qwen2.5:7b",
            )
            self.assertEqual(out, "Apollo 11 landed on the Moon in 1969.")
            _, kwargs = mock_gen.call_args
            self.assertEqual(kwargs.get("phase"), 2)
            self.assertEqual(kwargs.get("model_name"), "qwen2.5:7b")

    def test_verify_correction_skips_unavailable_message(self):
        res = verify_correction("Correction unavailable: Authoritative evidence could not be retrieved.", [])
        self.assertEqual(res["status"], "skipped")
        self.assertFalse(res["verified"])

    def test_verify_correction_passes_supported_rewrite(self):
        evidence = [{"passage": "Neil Armstrong walked on the Moon in 1969 during Apollo 11.", "similarity": 0.9, "source_url": "https://nasa.gov/ap11"}]
        res = verify_correction("Neil Armstrong walked on the Moon in 1969.", evidence, question="Who walked on the Moon?")
        self.assertEqual(res["status"], "verified")
        self.assertTrue(res["verified"])
        self.assertEqual(res["contradicted_claims"], 0)
        self.assertGreaterEqual(res["max_entailment_prob"], 0.6)

    def test_verify_correction_flags_contradicted_rewrite(self):
        evidence = [{"passage": "Apollo 11 landed on the Moon in July 1969; no crewed mission has landed on Mars.", "similarity": 0.9, "source_url": "https://nasa.gov/ap11"}]
        res = verify_correction("Apollo 18 landed astronauts on Mars in 1985.", evidence)
        self.assertEqual(res["status"], "contradicted")
        self.assertFalse(res["verified"])
        self.assertGreaterEqual(res["contradicted_claims"], 1)


class TestEndToEndPipeline(unittest.TestCase):
    @patch("src.pipeline.save_evidence")
    @patch("src.pipeline.save_claim", return_value=1)
    @patch("src.pipeline.save_query", return_value=1)
    @patch("src.evidence.ranker.get_encoder", side_effect=lambda phase=None: get_encoder(phase=1))
    @patch("src.pipeline.correct_multiple")
    @patch("src.pipeline.scrape")
    @patch("src.pipeline.search")
    @patch("src.pipeline.evaluate_claim_consistency")
    @patch("src.pipeline.generate")
    def test_pipeline_high_risk_triggers_mitigation_and_stage8(
        self,
        mock_gen,
        mock_cons,
        mock_search,
        mock_scrape,
        mock_correct,
        mock_ranker_enc,
        mock_save_q,
        mock_save_c,
        mock_save_e,
    ):
        mock_gen.return_value = "Albert Einstein won the Nobel Prize in 1921 for General Relativity."
        mock_cons.side_effect = lambda question, texts, **kw: ([{"consistency_score": 0.30, "contradiction_freq": 0.70, "stability": 0.40, "samples": []}] * len(texts), None)
        mock_search.return_value = [{"url": "https://en.wikipedia.org/wiki/Albert_Einstein", "title": "Albert Einstein"}]
        mock_scrape.return_value = [
            "Albert Einstein received the 1921 Nobel Prize in Physics for his discovery of the law of the photoelectric effect, not for relativity."
        ]
        mock_correct.return_value = "Albert Einstein received the 1921 Nobel Prize in Physics for the photoelectric effect."

        events = list(run_pipeline("Why did Einstein win the Nobel Prize?", phase=2, model_name="qwen2.5:7b"))
        stages = [e["stage"] for e in events]

        self.assertIn("post_verification", stages)
        complete_event = next(e for e in events if e["stage"] == "complete")
        payload = complete_event["data"]

        self.assertEqual(payload["overall_risk_label"], "HIGH")
        self.assertEqual(payload["corrected_answer"], mock_correct.return_value)
        self.assertTrue(payload["post_verification"]["verified"])
        self.assertEqual(payload["post_verification"]["status"], "verified")

        claim = payload["claim_results"][0]
        self.assertNotIn("confidence_interval", claim)

        # Verify model_name was propagated to consistency, correction, and storage
        _, cons_kwargs = mock_cons.call_args
        self.assertEqual(cons_kwargs.get("model_name"), "qwen2.5:7b")
        _, corr_kwargs = mock_correct.call_args
        self.assertEqual(corr_kwargs.get("model_name"), "qwen2.5:7b")
        _, save_kwargs = mock_save_q.call_args
        self.assertEqual(save_kwargs.get("llm_model"), "qwen2.5:7b")

    @patch("src.pipeline.save_evidence")
    @patch("src.pipeline.save_claim", return_value=1)
    @patch("src.pipeline.save_query", return_value=1)
    @patch("src.pipeline.search")
    @patch("src.pipeline.evaluate_claim_consistency")
    @patch("src.pipeline.generate")
    def test_pipeline_missing_evidence_returns_unverified(
        self,
        mock_gen,
        mock_cons,
        mock_search,
        mock_save_q,
        mock_save_c,
        mock_save_e,
    ):
        mock_gen.return_value = "Xyzzyx was founded in 2024 on Planet Q."
        mock_cons.side_effect = lambda question, texts, **kw: ([{"consistency_score": 0.90, "contradiction_freq": 0.0, "stability": 0.95, "samples": []}] * len(texts), None)
        mock_search.return_value = []

        events = list(run_pipeline("When was Xyzzyx founded?", phase=1))
        payload = next(e["data"] for e in events if e["stage"] == "complete")

        self.assertEqual(payload["overall_risk_label"], "UNVERIFIED")
        self.assertIsNone(payload["corrected_answer"])
        self.assertEqual(payload["post_verification"]["status"], "not_required")
        self.assertEqual(payload["claim_results"][0]["model_used"], "evidence_gated")


if __name__ == "__main__":
    unittest.main()
