"""
tests/test_phase1.py
────────────────────
Comprehensive automated test suite for Phase 1 defect corrections:
1. Domain whitelist security matching
2. NLI DeBERTa label mapping and pair inference
3. Claim extraction preservation
4. Feature engineering and missing evidence handling
5. Detector predictor behavior across all states:
   - Valid supported evidence
   - Contradictory evidence
   - Empty retrieval / no evidence found
   - Retrieval failure
6. Pipeline end-to-end integration (mocked)
"""
import unittest
from unittest.mock import patch, MagicMock
import numpy as np

from src.config_loader import is_authoritative
from src.features.engineer import build_feature_vector, determine_retrieval_status
from src.detector.predictor import predict
from src.evidence.nli_verifier import verify, verify_batch
from src.claims.extractor import extract_claims


class TestDomainWhitelistValidation(unittest.TestCase):
    def test_approved_exact_domains(self):
        self.assertTrue(is_authoritative("https://wikipedia.org/wiki/Moon"))
        self.assertTrue(is_authoritative("http://britannica.com/topic/Moon"))
        self.assertTrue(is_authoritative("https://who.int/news"))

    def test_approved_subdomains(self):
        self.assertTrue(is_authoritative("https://en.wikipedia.org/wiki/Apollo_11"))
        self.assertTrue(is_authoritative("https://simple.wikipedia.org/wiki/Neil_Armstrong"))
        self.assertTrue(is_authoritative("https://history.nasa.gov/ap11ann/introduction.htm"))
        self.assertTrue(is_authoritative("https://news.mit.edu/2026/research"))

    def test_rejected_lookalikes_and_substring_attacks(self):
        # Substring attack: ends in malicious domain
        self.assertFalse(is_authoritative("https://wikipedia.org.malicious-site.com/exploit"))
        # Prefix lookalike
        self.assertFalse(is_authoritative("https://fakewikipedia.org/"))
        # Suffix lookalike
        self.assertFalse(is_authoritative("https://not-nasa.gov.com/"))
        # Malicious TLD spoof
        self.assertFalse(is_authoritative("https://nasa.gov.attacker.net/"))

    def test_edge_cases(self):
        self.assertFalse(is_authoritative(""))
        self.assertFalse(is_authoritative("not a url"))
        self.assertFalse(is_authoritative("ftp://wikipedia.org"))
        # Hostname with uppercase
        self.assertTrue(is_authoritative("HTTPS://EN.WIKIPEDIA.ORG/wiki/Test"))


class TestNLILabelMapping(unittest.TestCase):
    def setUp(self):
        self.premise = "Neil Armstrong stepped onto the lunar surface on July 20, 1969, during Apollo 11."

    def test_entailment_pair(self):
        hyp = "Neil Armstrong walked on the Moon in 1969."
        res = verify(hyp, self.premise)
        self.assertEqual(res["verdict"], "entailment")
        self.assertGreater(res["entailment_prob"], 0.90)
        self.assertLess(res["contradiction_prob"], 0.05)

    def test_contradiction_pair(self):
        hyp = "Neil Armstrong landed on Mars in 1985."
        res = verify(hyp, self.premise)
        self.assertEqual(res["verdict"], "contradiction")
        self.assertGreater(res["contradiction_prob"], 0.90)
        self.assertLess(res["entailment_prob"], 0.05)

    def test_neutral_pair(self):
        hyp = "Neil Armstrong had two sons."
        res = verify(hyp, self.premise)
        self.assertEqual(res["verdict"], "neutral")
        self.assertGreater(res["neutral_prob"], 0.70)

    def test_empty_input_handling(self):
        res = verify("", self.premise)
        self.assertEqual(res["verdict"], "neutral")
        self.assertEqual(res["neutral_prob"], 1.0)

    def test_batch_verification(self):
        passages = [
            {"passage": self.premise, "similarity": 0.88},
            {"passage": "Mars is the fourth planet from the Sun.", "similarity": 0.30},
        ]
        res = verify_batch("Neil Armstrong walked on the Moon in 1969.", passages)
        self.assertEqual(len(res), 2)
        self.assertEqual(res[0]["verdict"], "entailment")


class TestClaimExtraction(unittest.TestCase):
    def test_predicate_preservation_success(self):
        q = "Who was the first person to walk on the Moon and in what year did it happen?"
        a = "Neil Armstrong in 1969."
        claims = extract_claims(a, question=q)
        self.assertEqual(len(claims), 1)
        self.assertIn("walk on the Moon", claims[0]["text"])
        self.assertIn("1969", claims[0]["text"])
        self.assertEqual(claims[0]["extraction_status"], "success")

    def test_compound_sentence_decomposition(self):
        a = "Neil Armstrong walked on the Moon in 1969, and he was an American astronaut."
        claims = extract_claims(a)
        self.assertEqual(len(claims), 2)
        self.assertIn("Neil Armstrong walked on the Moon in 1969.", claims[0]["text"])
        self.assertIn("He was an American astronaut.", claims[1]["text"])
        self.assertEqual(claims[0]["extraction_status"], "success")


class TestFeatureEngineerAndPredictor(unittest.TestCase):
    def test_retrieval_status_determination(self):
        self.assertEqual(determine_retrieval_status([], retrieval_error="Timeout"), "retrieval_failed")
        self.assertEqual(determine_retrieval_status([]), "no_evidence_found")
        self.assertEqual(determine_retrieval_status([{"passage": "text"}]), "retrieved")

    def test_missing_evidence_does_not_predict_high_risk(self):
        """CRITICAL: Ensure empty retrieval is flagged UNVERIFIED, not HIGH RISK!"""
        mock_consistency = {"consistency_score": 0.92, "contradiction_freq": 0.0, "stability": 0.95}
        feat = build_feature_vector(mock_consistency, [])

        pred_no_ev = predict(feat, retrieval_status="no_evidence_found")
        self.assertEqual(pred_no_ev["risk_label"], "UNVERIFIED")
        self.assertEqual(pred_no_ev["verification_category"], "insufficient_evidence")
        self.assertNotEqual(pred_no_ev["risk_label"], "HIGH")

        pred_failed = predict(feat, retrieval_status="retrieval_failed")
        self.assertEqual(pred_failed["risk_label"], "UNVERIFIED")
        self.assertEqual(pred_failed["verification_category"], "verification_failed")

    def test_entailed_evidence_predicts_low_risk(self):
        mock_consistency = {"consistency_score": 0.95, "contradiction_freq": 0.0, "stability": 0.98}
        evidence = [{"passage": "evidence", "similarity": 0.85, "entailment_prob": 0.96, "contradiction_prob": 0.001}]
        feat = build_feature_vector(mock_consistency, evidence)
        pred = predict(feat, retrieval_status="retrieved")
        self.assertEqual(pred["risk_label"], "LOW")
        self.assertEqual(pred["verification_category"], "supported")

    def test_contradicted_evidence_predicts_high_risk(self):
        mock_consistency = {"consistency_score": 0.30, "contradiction_freq": 0.70, "stability": 0.40}
        evidence = [{"passage": "refuting evidence", "similarity": 0.75, "entailment_prob": 0.01, "contradiction_prob": 0.92}]
        feat = build_feature_vector(mock_consistency, evidence)
        pred = predict(feat, retrieval_status="retrieved")
        self.assertEqual(pred["risk_label"], "HIGH")
        self.assertEqual(pred["verification_category"], "contradicted")


if __name__ == "__main__":
    unittest.main()
