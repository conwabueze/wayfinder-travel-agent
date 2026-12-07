"""Checks for handling tool requests and reporting recoverable failures."""

import json
import os
import unittest
from unittest.mock import Mock, patch

# Construct the model client without a real credential or network request.
os.environ["OPENAI_API_KEY"] = "test-placeholder"

from langchain_core.messages import AIMessage
from langchain_core.tools import ToolException

from agent import tool_node


def state_with_call(name, args, call_id="call-test"):
    return {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[{"name": name, "args": args, "id": call_id}],
            )
        ]
    }


class ToolNodeTests(unittest.TestCase):
    def test_unknown_tool_returns_matched_error_message(self):
        result = tool_node(state_with_call("unknown_tool", {}))["messages"]
        self.assertEqual(len(result), 1)
        message = result[0]
        self.assertEqual(message.tool_call_id, "call-test")
        self.assertEqual(message.status, "error")
        self.assertEqual(json.loads(message.content)["error"], "unknown_tool")

    def test_invalid_arguments_return_matched_error_message(self):
        result = tool_node(state_with_call("search_hotels", {"city": "Tokyo", "max_nightly_price": -1}))
        message = result["messages"][0]
        self.assertEqual(message.tool_call_id, "call-test")
        self.assertEqual(message.status, "error")
        self.assertEqual(json.loads(message.content)["error"], "invalid_arguments")

    def test_expected_tool_failure_returns_matched_error_message(self):
        failing = Mock()
        failing.invoke.side_effect = ToolException("temporarily unavailable")
        with patch.dict("agent.tools_by_name", {"flaky_tool": failing}):
            result = tool_node(state_with_call("flaky_tool", {}))
        message = result["messages"][0]
        self.assertEqual(message.tool_call_id, "call-test")
        self.assertEqual(message.status, "error")
        self.assertEqual(json.loads(message.content)["error"], "tool_unavailable")

    def test_unexpected_exception_is_not_silenced(self):
        failing = Mock()
        failing.invoke.side_effect = RuntimeError("programming error")
        with patch.dict("agent.tools_by_name", {"broken_tool": failing}):
            with self.assertRaisesRegex(RuntimeError, "programming error"):
                tool_node(state_with_call("broken_tool", {}))


if __name__ == "__main__":
    unittest.main()
