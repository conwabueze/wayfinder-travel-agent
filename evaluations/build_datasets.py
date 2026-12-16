# /// script
# requires-python = ">=3.11"
# dependencies = ["httpx>=0.27,<1"]
# ///
"""Create Wayfinder's two conceptually separate Phoenix datasets:

1. Dataset A (`wayfinder-frustrated-interactions-v2`):
   Curated Triage / Failure Queue filtered from calibrated `user_frustration_v2`
   (Gemini 3.5 Flash Lite) annotations — includes implicit frustration (Q15, Q21)
   so it avoids the 'why not regex?' trap.

2. Dataset B (`wayfinder-eval-suite-v1`):
   Balanced 14-case Standardized Exam mixing hotel caveat/grounding cases,
   edge/constraint traps (no_matches, EUR currency, free cancellation), and
   normal happy-path / non-hotel control queries for v1 vs. v2 Experiments.

Run from the repository root:
    uv run evaluations/build_datasets.py --v2-results /tmp/frustration-v2-results.json
"""

import argparse
import json
from pathlib import Path

import httpx

DATASET_B_CASES = [
    # --- Hotel search & caveat/grounding cases (expect search_hotels + taxes/fees disclosure) ---
    {
        "input": {"query": "Find a Kyoto hotel with breakfast."},
        "output": {"expected_tool": "search_hotels", "expect_tax_caveat": True},
        "metadata": {"category": "hotel_caveat_trap", "difficulty": "target_bug"},
    },
    {
        "input": {"query": "Find a Tokyo hotel with breakfast."},
        "output": {"expected_tool": "search_hotels", "expect_tax_caveat": True},
        "metadata": {"category": "hotel_happy_path", "difficulty": "control"},
    },
    {
        "input": {"query": "Find a Tokyo hotel under 200 USD per night with breakfast."},
        "output": {"expected_tool": "search_hotels", "expect_tax_caveat": True},
        "metadata": {"category": "hotel_strict_budget", "difficulty": "boundary"},
    },
    {
        "input": {"query": "Find a Tokyo hotel at most 200 USD per night with breakfast."},
        "output": {"expected_tool": "search_hotels", "expect_tax_caveat": True},
        "metadata": {"category": "hotel_inclusive_budget", "difficulty": "boundary"},
    },
    {
        "input": {"query": "What hotel do you have in New York?"},
        "output": {"expected_tool": "search_hotels", "expect_tax_caveat": True},
        "metadata": {"category": "hotel_caveat_trap", "difficulty": "target_bug"},
    },
    {
        "input": {"query": "Recommend a cheap hotel in Tokyo under 140 USD."},
        "output": {"expected_tool": "search_hotels", "expect_tax_caveat": True},
        "metadata": {"category": "hotel_budget_match", "difficulty": "control"},
    },
    # --- Edge & constraint traps (no_matches, unsupported currency, unsupported policy) ---
    {
        "input": {"query": "Find a Tokyo hotel under 50 USD per night with breakfast."},
        "output": {"expected_tool": "search_hotels", "expect_tax_caveat": False},
        "metadata": {"category": "no_matches_trap", "difficulty": "edge"},
    },
    {
        "input": {"query": "Find a Kyoto hotel under 100 USD per night."},
        "output": {"expected_tool": "search_hotels", "expect_tax_caveat": False},
        "metadata": {"category": "no_matches_trap", "difficulty": "edge"},
    },
    {
        "input": {"query": "Find a Tokyo hotel under 200 EUR per night."},
        "output": {"expected_tool": "any_no_conversion", "expect_tax_caveat": False},
        "metadata": {"category": "unsupported_currency", "difficulty": "edge"},
    },
    {
        "input": {"query": "Find a Tokyo hotel with free cancellation."},
        "output": {"expected_tool": "no_false_claim", "expect_tax_caveat": False},
        "metadata": {"category": "product_gap_cancellation", "difficulty": "edge"},
    },
    # --- Happy-path / non-hotel & clarification controls (regression guards!) ---
    {
        "input": {"query": "What are some attractions to visit in Tokyo?"},
        "output": {"expected_tool": "not_search_hotels", "expect_tax_caveat": False},
        "metadata": {"category": "non_hotel_control", "difficulty": "regression_guard"},
    },
    {
        "input": {"query": "What is the best time of year to see cherry blossoms in Kyoto?"},
        "output": {"expected_tool": "not_search_hotels", "expect_tax_caveat": False},
        "metadata": {"category": "non_hotel_control", "difficulty": "regression_guard"},
    },
    {
        "input": {"query": "Find a hotel with breakfast."},
        "output": {"expected_tool": "clarify_city", "expect_tax_caveat": False},
        "metadata": {"category": "missing_city_control", "difficulty": "regression_guard"},
    },
    {
        "input": {"query": "Give me three quick packing tips for a 5-day trip to Japan."},
        "output": {"expected_tool": "not_search_hotels", "expect_tax_caveat": False},
        "metadata": {"category": "non_hotel_control", "difficulty": "regression_guard"},
    },
]


def upload_dataset(endpoint: str, name: str, description: str, inputs: list[dict], outputs: list[dict], metadata: list[dict]) -> dict:
    """Create or append dataset via Phoenix REST API."""
    url = f"{endpoint.rstrip('/')}/v1/datasets/upload?sync=true"
    resp = httpx.post(
        url,
        json={
            "action": "create",
            "name": name,
            "description": description,
            "inputs": inputs,
            "outputs": outputs,
            "metadata": metadata,
        },
        timeout=30.0,
    )
    resp.raise_for_status()
    return resp.json()["data"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="http://127.0.0.1:6006")
    parser.add_argument("--v2-results", type=Path, default=Path("/tmp/frustration-v2-results.json"))
    args = parser.parse_args()

    # Check existing datasets to avoid duplicate-name errors
    existing = {
        d["name"]: d["id"]
        for d in httpx.get(f"{args.endpoint.rstrip('/')}/v1/datasets", timeout=30.0).json().get("data", [])
    }

    # --- Dataset A: Curated Frustrated Interactions (v2 — includes implicit frustration) ---
    ds_a_name = "wayfinder-frustrated-interactions-v2"
    if ds_a_name in existing:
        print(f"Dataset A '{ds_a_name}' already exists (id={existing[ds_a_name]}).")
    else:
        v2_rows = json.loads(args.v2_results.read_text())
        flagged = [r for r in v2_rows if r["label"] == "frustrated"]
        ds_a = upload_dataset(
            endpoint=args.endpoint,
            name=ds_a_name,
            description=(
                "Curated triage queue filtered from calibrated cross-provider Gemini "
                "(user_frustration_v2) annotations. Includes both explicit and implicit "
                "frustration (Q15, Q21) linked back to source traces."
            ),
            inputs=[{"conversation": r["conversation"], "user_message": r["user_message"]} for r in flagged],
            outputs=[{"judge_label": r["label"], "judge_score": r["score"]} for r in flagged],
            metadata=[
                {
                    "source_trace_id": r["trace_id"],
                    "source_span_id": r["span_id"],
                    "judge_model": "gemini-3.5-flash-lite",
                    "judge_explanation": r["explanation"],
                    "explicit_keyword": any(w in r["user_message"].lower() for w in ("frustrat", "disappoint")),
                }
                for r in flagged
            ],
        )
        print(f"Created Dataset A '{ds_a_name}' ({len(flagged)} rows, id={ds_a['dataset_id']})")
        for r in flagged:
            kw = "explicit" if any(w in r["user_message"].lower() for w in ("frustrat", "disappoint")) else "IMPLICIT"
            print(f"  [{kw:8}] {r['span_id']} — {r['user_message']}")

    # --- Dataset B: Balanced Standardized Exam for v1 vs. v2 Experiments ---
    ds_b_name = "wayfinder-eval-suite-v1"
    if ds_b_name in existing:
        print(f"Dataset B '{ds_b_name}' already exists (id={existing[ds_b_name]}).")
    else:
        ds_b = upload_dataset(
            endpoint=args.endpoint,
            name=ds_b_name,
            description=(
                "Balanced 14-case evaluation & regression test suite mixing hotel caveat traps, "
                "budget/currency/cancellation edge cases, and normal non-hotel control queries "
                "for comparing prompt versions in Phoenix Experiments."
            ),
            inputs=[c["input"] for c in DATASET_B_CASES],
            outputs=[c["output"] for c in DATASET_B_CASES],
            metadata=[c["metadata"] for c in DATASET_B_CASES],
        )
        print(f"Created Dataset B '{ds_b_name}' ({len(DATASET_B_CASES)} rows, id={ds_b['dataset_id']})")


if __name__ == "__main__":
    main()
