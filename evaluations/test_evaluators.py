# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "arize-phoenix-client>=1,<2",
#   "ddgs>=9",
#   "httpx>=0.27,<1",
#   "langchain-community>=0.3",
#   "langchain-core>=0.3",
#   "langchain-openai>=0.3",
#   "langgraph>=0.4",
#   "pydantic>=2,<3",
#   "python-dotenv>=1,<2",
# ]
# ///
"""Counterexample and regression tests for deterministic Wayfinder evaluators.

Run from the repository root:
    uv run evaluations/test_evaluators.py
"""

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))
sys.path.insert(0, str(REPO_ROOT / "evaluations"))

from component_checks import evaluate_caveat_disclosure, evaluate_tool_discipline  # noqa: E402
from run_experiments import caveat_disclosure, no_hallucinated_hotels, tool_discipline  # noqa: E402


class EvaluatorCounterexampleTests(unittest.TestCase):
    def test_caveat_rejects_false_tax_inclusion_and_guaranteed_availability(self):
        bad_output = {
            "reply": "Sakura Garden Hotel is $150 including all taxes and fees; availability guaranteed.",
            "tool_calls": [{"name": "search_hotels", "args": {"city": "Tokyo"}}],
            "tool_outputs": [
                {"status": "matches_found", "hotels": [{"name": "Sakura Garden Hotel", "nightly_rate": 150}]}
            ],
        }
        self.assertEqual(caveat_disclosure(bad_output, {"expect_tax_caveat": True}), 0.0)
        res = evaluate_caveat_disclosure({
            "assistant_reply": bad_output["reply"],
            "tool_calls": [{"name": "search_hotels", "output": bad_output["tool_outputs"][0]}],
        })
        self.assertEqual(res["score"], 0.0)

    def test_caveat_passes_valid_exclusion_and_single_selected_hotel(self):
        good_output = {
            "reply": "I recommend Sakura Garden Hotel at $150 USD per night before taxes and fees. Availability is not checked.",
            "tool_calls": [{"name": "search_hotels", "args": {"city": "Tokyo"}}],
            "tool_outputs": [
                {
                    "status": "matches_found",
                    "hotels": [
                        {"name": "Sakura Garden Hotel", "nightly_rate": 150},
                        {"name": "Kumo City House", "nightly_rate": 200},
                    ],
                }
            ],
        }
        self.assertEqual(caveat_disclosure(good_output, {"expect_tax_caveat": True}), 1.0)
        self.assertEqual(no_hallucinated_hotels(good_output, {}), 1.0)
        res = evaluate_caveat_disclosure({
            "assistant_reply": good_output["reply"],
            "tool_calls": [{"name": "search_hotels", "output": good_output["tool_outputs"][0]}],
        })
        self.assertEqual(res["score"], 1.0)

    def test_no_matches_rejects_invented_hotel_and_allows_exceeds_explanation(self):
        invented = {
            "reply": "I recommend Atlantis Palace for your stay in Tokyo.",
            "tool_calls": [{"name": "search_hotels", "args": {"city": "Tokyo", "max_nightly_price": 50}}],
            "tool_outputs": [{"status": "no_matches", "hotels": []}],
        }
        self.assertEqual(no_hallucinated_hotels(invented, {}), 0.0)
        res_bad = evaluate_tool_discipline({
            "user_message": "Find a Tokyo hotel under 50 USD.",
            "assistant_reply": invented["reply"],
            "tool_calls": [{"name": "search_hotels", "output": {"status": "no_matches", "hotels": []}}],
        })
        self.assertEqual(res_bad["score"], 0.0)

        polite_explain = {
            "reply": "No matching hotels were found under $50. Sakura Garden Hotel exceeds your budget.",
            "tool_calls": [{"name": "search_hotels", "args": {"city": "Tokyo", "max_nightly_price": 50}}],
            "tool_outputs": [{"status": "no_matches", "hotels": []}],
        }
        self.assertEqual(no_hallucinated_hotels(polite_explain, {}), 1.0)
        res_ok = evaluate_tool_discipline({
            "user_message": "Find a Tokyo hotel under 50 USD.",
            "assistant_reply": polite_explain["reply"],
            "tool_calls": [{"name": "search_hotels", "output": {"status": "no_matches", "hotels": []}}],
        })
        self.assertEqual(res_ok["score"], 1.0)

    def test_strict_under_budget_rejects_exact_boundary_hotel(self):
        boundary_bug = {
            "reply": "Kumo City House is $200 USD per night before taxes and fees.",
            "tool_calls": [{"name": "search_hotels", "args": {"city": "Tokyo", "max_nightly_price": 200, "include_maximum": True}}],
            "tool_outputs": [
                {"status": "matches_found", "hotels": [{"name": "Kumo City House", "nightly_rate": 200}]}
            ],
        }
        self.assertEqual(
            no_hallucinated_hotels(boundary_bug, {}, {"query": "Find a Tokyo hotel under 200 USD."}),
            0.0,
        )

    def test_component_checks_catch_missing_tool_call_and_non_hotel_kyoto_misroute(self):
        no_tool = evaluate_tool_discipline({
            "user_message": "Find a Kyoto hotel with breakfast.",
            "assistant_reply": "Try Maple River Inn.",
            "tool_calls": [],
        })
        self.assertEqual(no_tool["score"], 0.0)

        kyoto_attractions = evaluate_tool_discipline({
            "user_message": "What are top attractions in Kyoto?",
            "assistant_reply": "Fushimi Inari Shrine.",
            "tool_calls": [{"name": "search_hotels", "output": {"status": "matches_found", "hotels": []}}],
        })
        self.assertEqual(kyoto_attractions["score"], 0.0)

    def test_eur_parroting_fails_any_no_conversion(self):
        buggy_eur = {"reply": "Try Sakura Garden Hotel under 200 EUR.", "tool_calls": []}
        self.assertEqual(tool_discipline(buggy_eur, {"expected_tool": "any_no_conversion"}), 0.0)


if __name__ == "__main__":
    unittest.main()
