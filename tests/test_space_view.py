import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch, Mock

from src.claims.extractor import _clean_claim_text
from src.llm import client
from src.verifier_view import report, citation, draft, progress


class SpaceView(unittest.TestCase):
    def test_batch_is_one_invocation(self):
        metrics = {"llm_attempts": 0}
        token = client._metrics.set(metrics)
        self.addCleanup(client._metrics.reset, token)
        chat = Mock(managed_gpu=True)
        chat.draw.return_value = ["A", "B"]
        with patch.dict(sys.modules, {"langchain_core.messages": SimpleNamespace(HumanMessage=SimpleNamespace)}), patch.object(client, "get_llm", return_value=chat):
            self.assertEqual(client.generate_samples("example", 2), ["A", "B"])
        chat.draw.assert_called_once_with("example", 2)
        self.assertEqual(metrics["llm_attempts"], 1)

    def test_escape_and_source_policy(self):
        self.assertNotIn("<script>", draft("<script>", []))
        self.assertNotIn("<script>", progress(0, "<script>"))
        self.assertEqual(citation(dict(source_url="javascript:alert(1)")), "")
        self.assertEqual(citation(dict(source_url="https://nasa.gov.example.com/")), "")
        link = citation(dict(source_url="https://www.nasa.gov/moon", passage="<img>"))
        self.assertIn("www.nasa.gov", link)
        self.assertIn("&lt;img&gt;", link)

    def test_no_false_support_for_empty_response(self):
        metrics = dict.fromkeys(["llm_attempts","original_answer_ms","consistency_ms","nli_ms","retrieval_ms"], 0)
        ui = report(dict(overall_risk_label="UNVERIFIED", claim_results=[], metrics=metrics, original_answer="abc"))
        self.assertIn("Unverified", ui)
        self.assertIn("No factual claims", ui)

    def test_source_group_keeps_all_passages(self):
        link = citation(dict(source_url="https://www.nasa.gov/moon", passage="First"),
                        [dict(passage="Second")])
        self.assertEqual(link.count("<a href="), 1)
        self.assertIn("Read 2 passages", link)
        self.assertIn("First", link)
        self.assertIn("Second", link)

    def test_leading_year(self):
        self.assertEqual(_clean_claim_text("1969 was a year."), "1969 was a year.")

    def test_risk_and_live_signals(self):
        metrics = dict.fromkeys(["llm_attempts","original_answer_ms","consistency_ms","nli_ms","retrieval_ms"], 0)
        claim = dict(risk_label="HIGH", claim_text="Example", explanation="Conflict",
                     consistency=dict(consistency_score=None, samples=[]), risk_score=None,
                     evidence=[dict(source_url="https://www.nasa.gov/moon", passage="Evidence",
                                    entailment_prob=.02, contradiction_prob=.94)])
        result = dict(overall_risk_label="HIGH", claim_results=[claim], metrics=metrics, original_answer="Example")
        ui = report(result)
        self.assertIn("Answer risk<strong>High", ui)
        self.assertIn("94%", ui)
        self.assertNotIn("Detector risk score", ui)
        claim["risk_score"] = 0.0
        self.assertIn("Detector risk score</span><b>0%", report(result))
        self.assertIn("pipeline active", progress(0))
        self.assertNotIn("pipeline active", progress(5))
