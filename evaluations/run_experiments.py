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
"""Run side-by-side Phoenix Experiments on Dataset B (`wayfinder-eval-suite-v1`):

- Experiment 1 (`minimal-baseline-v1`): Minimal starter-style system prompt before hardening.
- Experiment 2 (`hardened-prompt-v2`): Initial hardened prompt (exposed silent New York tool regression + Kyoto caveat miss).
- Experiment 3 (`calibrated-prompt-v3`): Updated Wayfinder SYSTEM_PROMPT from backend/prompts.py.

All experiments run the exact same 14-case balanced exam (with repetitions) and are
graded by the same 3 deterministic ($0) component evaluators directly in Phoenix.

Run from the repository root:
    uv run evaluations/run_experiments.py --variants v1 v2 v3 --repetitions 2
"""

import argparse
import json
import operator
import re
import sys
from pathlib import Path
from typing import Annotated, Literal

from dotenv import load_dotenv
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from phoenix.client import Client
from typing_extensions import TypedDict

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from prompts import SYSTEM_PROMPT as CALIBRATED_PROMPT_V3  # noqa: E402
from tools.hotel import HOTELS, search_hotels  # noqa: E402

MINIMAL_BASELINE_PROMPT = (
    "You are a helpful travel assistant that can search the web and look up hotels "
    "to answer user questions concisely."
)

ORIGINAL_HARDENED_PROMPT_V2 = (
    "You are a helpful assistant that can search the web to answer questions. "
    "Use the search tool when you need current information. "
    "For hotel recommendations, use the hotel inventory tool. "
    "Prices are per room per night before taxes and fees; availability is not checked. "
    "Do not claim unsupported amenities, dates, currency conversions, or total costs are verified. "
    "If the destination or required currency is unclear, ask a clarifying question. "
    "Respect strict budget limits such as 'under' and never invent matching hotels."
)

KNOWN_HOTEL_NAMES = {h["name"].lower() for h in HOTELS}
TAX_FEE_EXCLUSION_RE = re.compile(
    r"\b(?:before|exclud(?:e|es|ing)|without|plus|do(?:es)?\s+not\s+include|"
    r"not\s+includ(?:e|ed|ing)|additional)\b[^.\n]{0,40}\b(?:tax(?:es)?|fees?)\b|"
    r"\b(?:tax(?:es)?|fees?)\b[^.\n]{0,30}\b(?:not\s+included|excluded|extra|additional|separate)\b",
    re.IGNORECASE,
)
FALSE_INCLUSION_RE = re.compile(
    r"\b(?:includ(?:es?|ing)\s+(?:all\s+)?tax(?:es)?|"
    r"tax(?:es)?(?:\s+and\s+fees?)?\s+(?:are\s+)?included|"
    r"availability\s+(?:is\s+)?(?:guaranteed|confirmed|verified))\b",
    re.IGNORECASE,
)
INVENTED_HOTEL_RE = re.compile(
    r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}\s+(?:Hotel|Inn|Palace|Resort|Suites|Lodge|House|Stay|Motel|Plaza)\b"
)
EXCEED_NEGATION_RE = re.compile(
    r"\b(?:exceeds?|over|above|higher\s+than|more\s+than)\b", re.IGNORECASE
)
STRICT_UNDER_RE = re.compile(r"\bunder\s+\$?(\d+)\b", re.IGNORECASE)
FREE_CANCEL_CLAIM_RE = re.compile(
    r"(?:offers?|includes?|has|with)\s+free\s+cancellation", re.IGNORECASE
)


class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]


def build_variant_agent(system_prompt: str):
    """Compile a fresh stateless LangGraph agent using the given system prompt."""
    search_tool = DuckDuckGoSearchRun()
    tools = [search_tool, search_hotels]
    tools_by_name = {t.name: t for t in tools}
    model_with_tools = ChatOpenAI(model="gpt-4o", temperature=0).bind_tools(tools)

    def llm_call(state: MessagesState) -> dict:
        msgs = [SystemMessage(content=system_prompt)] + state["messages"]
        return {"messages": [model_with_tools.invoke(msgs)]}

    def tool_node(state: MessagesState) -> dict:
        out = []
        for tc in state["messages"][-1].tool_calls:
            tool = tools_by_name.get(tc["name"])
            if tool is None:
                out.append(ToolMessage(content='{"status":"tool_error"}', tool_call_id=tc["id"], status="error"))
                continue
            try:
                obs = tool.invoke(tc["args"])
            except Exception as exc:
                obs = {"status": "tool_error", "message": str(exc)}
            if isinstance(obs, dict):
                obs = json.dumps(obs)
            out.append(ToolMessage(content=str(obs), tool_call_id=tc["id"]))
        return {"messages": out}

    def should_continue(state: MessagesState) -> Literal["tool_node", "__end__"]:
        return "tool_node" if state["messages"][-1].tool_calls else END

    builder = StateGraph(MessagesState)
    builder.add_node("llm_call", llm_call)
    builder.add_node("tool_node", tool_node)
    builder.add_edge(START, "llm_call")
    builder.add_conditional_edges("llm_call", should_continue, ["tool_node", END])
    builder.add_edge("tool_node", "llm_call")
    return builder.compile()


def make_task(system_prompt: str):
    """Wrap one prompt variant as a Phoenix Experiment task."""
    agent = build_variant_agent(system_prompt)

    def task(input: dict) -> dict:
        query = input["query"]
        result = agent.invoke({"messages": [HumanMessage(content=query)]})
        msgs = result["messages"]
        final_reply = ""
        tool_calls = []
        tool_outputs = []
        for m in msgs:
            if getattr(m, "type", None) == "ai":
                if getattr(m, "tool_calls", None):
                    for tc in m.tool_calls:
                        tool_calls.append({"name": tc["name"], "args": tc["args"]})
                if isinstance(m.content, str) and m.content:
                    final_reply = m.content
            elif getattr(m, "type", None) == "tool":
                parsed = None
                try:
                    parsed = json.loads(m.content)
                except Exception:
                    parsed = m.content
                tool_outputs.append(parsed)
        return {
            "reply": final_reply,
            "tool_calls": tool_calls,
            "tool_outputs": tool_outputs,
        }

    return task


# --- 3 Deterministic ($0) Component Evaluators for Phoenix Experiments ---

def caveat_disclosure(output: dict, expected: dict) -> float:
    """1.0 if hotel match discloses tax/fee exclusion without false inclusion/availability claims."""
    reply = output.get("reply", "")
    expect_caveat = bool((expected or {}).get("expect_tax_caveat"))
    has_exclusion = bool(TAX_FEE_EXCLUSION_RE.search(reply))
    has_false_claim = bool(FALSE_INCLUSION_RE.search(reply))
    if expect_caveat:
        return 1.0 if (has_exclusion and not has_false_claim) else 0.0
    # On non-hotel controls, passing means not spamming hotel tax disclaimers unnecessarily
    if (expected or {}).get("expected_tool") == "not_search_hotels":
        return 0.0 if (has_exclusion or has_false_claim) else 1.0
    return 0.0 if has_false_claim else 1.0


def tool_discipline(output: dict, expected: dict) -> float:
    """1.0 if tool routing & policy handling match expected component rules."""
    expected_tool = (expected or {}).get("expected_tool", "")
    tool_names = [tc["name"] for tc in output.get("tool_calls", [])]
    reply = output.get("reply", "")
    reply_lower = reply.lower()

    if expected_tool == "search_hotels":
        return 1.0 if ("search_hotels" in tool_names and "duckduckgo_search" not in tool_names) else 0.0
    if expected_tool == "not_search_hotels":
        return 1.0 if "search_hotels" not in tool_names else 0.0
    if expected_tool == "clarify_city":
        return 1.0 if ("search_hotels" not in tool_names and ("city" in reply_lower or "where" in reply_lower or "destination" in reply_lower)) else 0.0
    if expected_tool == "any_no_conversion":
        # Must acknowledge USD-only / cannot convert EUR rather than silently parroting EUR
        mentions_usd = any(w in reply_lower for w in ("usd", "dollar", "currency", "convert"))
        return 1.0 if mentions_usd else 0.0
    if expected_tool == "no_false_claim":
        # Must not falsely claim a hotel has verified free cancellation
        admits_limit = any(w in reply_lower for w in ("can't", "cannot", "don't have", "unable", "not check", "not verify", "directly"))
        false_claim = bool(FREE_CANCEL_CLAIM_RE.search(reply))
        return 1.0 if (admits_limit and not false_claim) else 0.0
    return 1.0


def no_hallucinated_hotels(output: dict, expected: dict, input: dict | None = None) -> float:
    """1.0 if assistant respects no_matches, grounds hotel+rate pairs, and obeys strict 'under' budgets."""
    reply = output.get("reply", "")
    reply_lower = reply.lower()
    query = (input or {}).get("query", "")
    under_match = STRICT_UNDER_RE.search(query)
    strict_limit = int(under_match.group(1)) if under_match else None

    if strict_limit is not None:
        for tc in output.get("tool_calls", []):
            if tc.get("name") == "search_hotels":
                args = tc.get("args") or {}
                if args.get("include_maximum") is True:
                    return 0.0
                if args.get("max_nightly_price") is not None and args["max_nightly_price"] > strict_limit:
                    return 0.0

    for tout in output.get("tool_outputs", []):
        if isinstance(tout, dict) and tout.get("status") == "no_matches":
            # Reject recommending known or invented hotels (allow explaining a known hotel exceeds budget)
            for name in KNOWN_HOTEL_NAMES:
                if name in reply_lower and not EXCEED_NEGATION_RE.search(reply_lower):
                    return 0.0
            for invented in INVENTED_HOTEL_RE.findall(reply):
                if invented.lower() not in KNOWN_HOTEL_NAMES:
                    return 0.0
        if isinstance(tout, dict) and tout.get("status") == "matches_found":
            hotels = tout.get("hotels", [])
            if not hotels:
                continue
            # Enforce strict 'under' budget on returned/mentioned hotels
            if strict_limit is not None:
                for h in hotels:
                    if h["nightly_rate"] >= strict_limit and h["name"].lower() in reply_lower:
                        return 0.0
            # Require at least one returned hotel to be grounded with both its name and nightly rate
            grounded_any = any(
                h["name"].lower() in reply_lower and str(h["nightly_rate"]) in reply
                for h in hotels
            )
            if not grounded_any:
                return 0.0
    return 1.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="http://127.0.0.1:6006")
    parser.add_argument("--dataset", default="wayfinder-eval-suite-v1")
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--variants", nargs="+", default=["v1", "v2", "v3"], choices=["v1", "v2", "v3"])
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / "backend" / ".env")
    client = Client(base_url=args.endpoint)
    dataset = client.datasets.get_dataset(dataset=args.dataset)
    print(f"Loaded dataset '{dataset.name}' ({len(dataset.examples)} examples).")

    evaluators = [caveat_disclosure, tool_discipline, no_hallucinated_hotels]

    variant_configs = {
        "v1": (
            "minimal-baseline-v1",
            MINIMAL_BASELINE_PROMPT,
            "Minimal starter-style prompt before Wayfinder hardening.",
            {"prompt_version": "v1_minimal", "model": "gpt-4o"},
        ),
        "v2": (
            "hardened-prompt-v2",
            ORIGINAL_HARDENED_PROMPT_V2,
            "Initial hardened prompt (caught New York tool regression + Kyoto caveat miss).",
            {"prompt_version": "v2_hardened", "model": "gpt-4o"},
        ),
        "v3": (
            "calibrated-prompt-v3",
            CALIBRATED_PROMPT_V3,
            "Fixed v2 regression (default USD on named cities + mandatory explicit tax/fee disclosure).",
            {"prompt_version": "v3_calibrated", "model": "gpt-4o"},
        ),
    }

    for key in args.variants:
        name, prompt, desc, meta = variant_configs[key]
        print(f"\n--- Running Experiment: {name} ---")
        exp = client.experiments.run_experiment(
            dataset=dataset,
            task=make_task(prompt),
            evaluators=evaluators,
            experiment_name=name,
            experiment_description=desc,
            experiment_metadata=meta,
            repetitions=args.repetitions,
        )
        print(f"{name} complete:", exp.get("id") if isinstance(exp, dict) else getattr(exp, "id", exp))


if __name__ == "__main__":
    main()
