"""
tests/fakes.py - a fake LLM so graph tests run offline, free and deterministically.

FakeLLM(outputs) returns the given outputs in order, one per model call
(structured-output calls AND tool-calling calls share the same queue).
If an output is an Exception, it is raised instead (to test error handling).
When the queue is empty, it raises, which nodes treat as an LLM failure.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda


class FakeLLM:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0

    def _next(self, _inputs):
        self.calls += 1
        if not self.outputs:
            raise RuntimeError("FakeLLM ran out of scripted outputs")
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out

    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(self._next)

    def bind_tools(self, tools, **kwargs):
        return RunnableLambda(self._next)


def tool_call_message(*calls: dict) -> AIMessage:
    """Build the AIMessage a model returns when it decides to call tools."""
    return AIMessage(
        content="",
        tool_calls=[{"name": "search_jobs", "args": args, "id": f"call_{i}", "type": "tool_call"}
                    for i, args in enumerate(calls)],
    )
