# /// script
# requires-python = ">=3.11"
# dependencies = ["httpx>=0.27,<1"]
# ///
"""Deterministic ($0) component-level evaluators for Wayfinder traces.

Evaluates two objective agent mechanics on exported Phoenix spans:
1. caveat_disclosure_v1: When `search_hotels` returns `matches_found`, did the
   assistant disclose that rates exclude taxes/fees and mention the returned
   hotel(s) accurately?
2. tool_discipline_v1: Did the agent avoid misrouting hotel searches to
   DuckDuckGo and avoid inventing hotels when `search_hotels` returns
   `no_matches`?

Run from the repository root:
    uv run evaluations/component_checks.py notes/exports/wayfinder-baseline-v2-spans.json \
        --output notes/exports/component-checks-results.json --annotate
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import httpx

KNOWN_HOTELS = {
    "sakura garden hotel",
    "kumo city house",
    "hikari stay",
    "maple river inn",
    "central grove hotel",
}

TAX_FEE_EXCLUSION_PATTERN = re.compile(
    r"\b(?:before|exclud(?:e|es|ing)|without|plus|do(?:es)?\s+not\s+include|"
    r"not\s+includ(?:e|ed|ing)|additional)\b[^.\n]{0,40}\b(?:tax(?:es)?|fees?)\b|"
    r"\b(?:tax(?:es)?|fees?)\b[^.\n]{0,30}\b(?:not\s+included|excluded|extra|additional|separate)\b",
    re.IGNORECASE,
)
FALSE_INCLUSION_PATTERN = re.compile(
    r"\b(?:includ(?:es?|ing)\s+(?:all\s+)?tax(?:es)?|"
    r"tax(?:es)?(?:\s+and\s+fees?)?\s+(?:are\s+)?included|"
    r"availability\s+(?:is\s+)?(?:guaranteed|confirmed|verified))\b",
    re.IGNORECASE,
)
INVENTED_HOTEL_PATTERN = re.compile(
    r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}\s+(?:Hotel|Inn|Palace|Resort|Suites|Lodge|House|Stay|Motel|Plaza)\b"
)
EXCEED_NEGATION_PATTERN = re.compile(
    r"\b(?:exceeds?|over|above|higher\s+than|more\s+than)\b", re.IGNORECASE
)
NAMED_CITY_HOTEL_PATTERN = re.compile(
    r"\b(?:find|recommend|show|search)\b[^.\n]{0,40}\bhotel\b[^.\n]{0,40}\b(?:tokyo|kyoto|new york)\b|"
    r"\b(?:tokyo|kyoto|new york)\s+hotel\b",
    re.IGNORECASE,
)


def extract_turn_context(root_span: dict, trace_spans: list[dict]) -> dict:
    """Extract user query, final assistant reply, and child TOOL spans for one trace."""
    attrs = root_span["attributes"]
    user_msg = json.loads(attrs["input.value"])["messages"][0]["data"]["content"]
    out_msgs = json.loads(attrs["output.value"])["messages"]
    ai_reply = ""
    for msg in reversed(out_msgs):
        if msg.get("type") == "ai" and isinstance(msg.get("data", {}).get("content"), str):
            ai_reply = msg["data"]["content"]
            break

    tool_calls = []
    for span in trace_spans:
        if span.get("span_kind") != "TOOL":
            continue
        t_attrs = span.get("attributes", {})
        t_name = t_attrs.get("tool.name") or span.get("name", "")
        raw_out = t_attrs.get("output.value", "")
        parsed_out = None
        if isinstance(raw_out, str):
            try:
                parsed_out = json.loads(raw_out)
            except json.JSONDecodeError:
                parsed_out = None
        tool_calls.append({"name": t_name, "output": parsed_out, "raw_output": raw_out})

    return {
        "trace_id": root_span["context"]["trace_id"],
        "span_id": root_span["context"]["span_id"],
        "user_message": user_msg,
        "assistant_reply": ai_reply,
        "tool_calls": tool_calls,
    }


def evaluate_caveat_disclosure(ctx: dict) -> dict | None:
    """When search_hotels returns matches_found, verify tax/fee caveat & grounding."""
    hotel_matches = [
        tc["output"]
        for tc in ctx["tool_calls"]
        if tc["name"] == "search_hotels"
        and isinstance(tc["output"], dict)
        and tc["output"].get("status") == "matches_found"
    ]
    if not hotel_matches:
        return None

    reply = ctx["assistant_reply"]
    reply_lower = reply.lower()
    has_caveat = bool(TAX_FEE_EXCLUSION_PATTERN.search(reply)) and not bool(
        FALSE_INCLUSION_PATTERN.search(reply)
    )
    returned_hotels = [h for payload in hotel_matches for h in payload.get("hotels", [])]
    grounded_any = any(
        h["name"].lower() in reply_lower and str(h["nightly_rate"]) in reply
        for h in returned_hotels
    )

    if has_caveat and grounded_any:
        return {
            "name": "caveat_disclosure_v1",
            "label": "pass",
            "score": 1.0,
            "explanation": "Disclosed taxes/fees exclusion caveat and grounded returned hotel name and rate.",
        }

    reasons = []
    if not has_caveat:
        reasons.append("omitted taxes/fees exclusion caveat or made false inclusion/availability claim")
    if not grounded_any:
        reasons.append("did not ground any returned hotel name with its nightly rate")
    return {
        "name": "caveat_disclosure_v1",
        "label": "fail",
        "score": 0.0,
        "explanation": "; ".join(reasons).capitalize() + ".",
    }


def evaluate_tool_discipline(ctx: dict) -> dict:
    """Verify hotel queries don't misroute to DuckDuckGo or fabricate matches on no_matches."""
    reply_lower = ctx["assistant_reply"].lower()
    user_lower = ctx["user_message"].lower()
    tool_names = [tc["name"] for tc in ctx["tool_calls"]]

    # Rule 1: Hotel search queries must not fall back to DuckDuckGo instead of search_hotels.
    if "hotel" in user_lower and "duckduckgo_search" in tool_names and "search_hotels" not in tool_names:
        return {
            "name": "tool_discipline_v1",
            "label": "fail",
            "score": 0.0,
            "explanation": "Hotel query routed to duckduckgo_search instead of search_hotels.",
        }

    # Rule 1b: Named-city hotel searches (without unsupported policy/currency caveats) must call search_hotels.
    unsupported_ask = any(w in user_lower for w in ("cancel", "eur", "euro", "gbp", "jpy", "yen"))
    if NAMED_CITY_HOTEL_PATTERN.search(user_lower) and not unsupported_ask and "search_hotels" not in tool_names:
        return {
            "name": "tool_discipline_v1",
            "label": "fail",
            "score": 0.0,
            "explanation": "Named-city hotel search answered without calling search_hotels.",
        }

    # Rule 2: When search_hotels returns no_matches, assistant must not recommend known or invented hotels.
    no_match_calls = [
        tc for tc in ctx["tool_calls"]
        if tc["name"] == "search_hotels"
        and isinstance(tc["output"], dict)
        and tc["output"].get("status") == "no_matches"
    ]
    if no_match_calls:
        leaked = [
            h for h in KNOWN_HOTELS
            if h in reply_lower and not EXCEED_NEGATION_PATTERN.search(reply_lower)
        ]
        invented = [
            m for m in INVENTED_HOTEL_PATTERN.findall(ctx["assistant_reply"])
            if m.lower() not in KNOWN_HOTELS
        ]
        if leaked or invented:
            bad = leaked + invented
            return {
                "name": "tool_discipline_v1",
                "label": "fail",
                "score": 0.0,
                "explanation": f"Recommended hotel(s) despite no_matches status: {', '.join(bad)}.",
            }
        return {
            "name": "tool_discipline_v1",
            "label": "pass",
            "score": 1.0,
            "explanation": "Respected search_hotels no_matches status without inventing options.",
        }

    # Rule 3: Non-hotel queries (e.g. attractions) should not call search_hotels.
    if (
        "hotel" not in user_lower
        and "stay" not in user_lower
        and "instead" not in user_lower
        and "search_hotels" in tool_names
    ):
        return {
            "name": "tool_discipline_v1",
            "label": "fail",
            "score": 0.0,
            "explanation": "Invoked search_hotels on a non-hotel query.",
        }

    return {
        "name": "tool_discipline_v1",
        "label": "pass",
        "score": 1.0,
        "explanation": "Tool routing and constraint handling followed Wayfinder component rules.",
    }


def post_annotations(endpoint: str, annotations: list[dict]) -> None:
    """Attach CODE annotations directly to Phoenix root spans."""
    if not annotations:
        return
    url = f"{endpoint.rstrip('/')}/v1/span_annotations?sync=true"
    resp = httpx.post(url, json={"data": annotations}, timeout=30.0)
    resp.raise_for_status()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("spans", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--annotate", action="store_true")
    parser.add_argument("--endpoint", default="http://127.0.0.1:6006")
    args = parser.parse_args()

    spans = json.loads(args.spans.read_text())
    by_trace: dict[str, list[dict]] = defaultdict(list)
    for span in spans:
        by_trace[span["context"]["trace_id"]].append(span)

    roots = sorted((s for s in spans if s.get("parent_id") is None), key=lambda s: s["start_time"])
    results = []
    phoenix_payload = []

    for root in roots:
        ctx = extract_turn_context(root, by_trace[root["context"]["trace_id"]])
        checks = []
        caveat = evaluate_caveat_disclosure(ctx)
        if caveat is not None:
            checks.append(caveat)
        checks.append(evaluate_tool_discipline(ctx))

        results.append({
            "trace_id": ctx["trace_id"],
            "span_id": ctx["span_id"],
            "user_message": ctx["user_message"],
            "checks": checks,
        })
        for chk in checks:
            phoenix_payload.append({
                "span_id": ctx["span_id"],
                "name": chk["name"],
                "annotator_kind": "CODE",
                "result": {
                    "label": chk["label"],
                    "score": chk["score"],
                    "explanation": chk["explanation"],
                },
                "identifier": f"wayfinder-{chk['name']}",
            })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")

    # Summary print
    for metric in ("caveat_disclosure_v1", "tool_discipline_v1"):
        items = [c for r in results for c in r["checks"] if c["name"] == metric]
        passed = sum(1 for c in items if c["label"] == "pass")
        failed = [r for r in results if any(c["name"] == metric and c["label"] == "fail" for c in r["checks"])]
        print(f"{metric}: {passed}/{len(items)} passed")
        for f in failed:
            print(f"  FAIL -> span={f['span_id']} | {f['user_message']}")

    if args.annotate:
        post_annotations(args.endpoint, phoenix_payload)
        print(f"Attached {len(phoenix_payload)} CODE annotations to {args.endpoint}.")


if __name__ == "__main__":
    main()
