"""Offline tests: replay a scripted Agent SDK stream through the tracer.

The script mirrors what a real root -> subagent handoff produces: stream events
for the root only, per-block AssistantMessages for the subagent (sharing one
message id, with parallel tool results in between), the Agent tool's result
carrying the subagent's last-turn usage, and a helper model that appears only
in the run's per-model totals.
"""

import unittest

from claude_agent_sdk import (
    AssistantMessage,
    ResultMessage,
    StreamEvent,
    SystemMessage,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)

from sentry_claude_agent import AgentTracer, total_input_tokens


class FakeSpan:
    def __init__(self, name, attributes=None, parent_span=None, **_):
        self.name = name
        self.attrs = dict(attributes or {})
        self.parent = parent_span
        self.status = "ok"
        self.ended = False
        self.children = []
        if parent_span is not None:
            parent_span.children.append(self)

    def set_attribute(self, key, value):
        self.attrs[key] = value

    def end(self, end_timestamp=None):
        self.ended = True


def ev(kind, parent=None, **body):
    return StreamEvent(uuid="u", session_id="sess-1", event={"type": kind, **body},
                       parent_tool_use_id=parent)


def script():
    return [
        SystemMessage(subtype="init", data={"tools": ["Agent", "WebSearch"], "mcp_servers": []}),
        # root turn 1: hand off to research
        ev("message_start", message={"id": "r1", "model": "opus", "usage": {
            "input_tokens": 2, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 50,
            "output_tokens": 1}}),
        AssistantMessage(content=[ToolUseBlock(id="t1", name="Agent", input={
            "subagent_type": "research", "prompt": "find X"})], model="opus",
            message_id="r1", session_id="sess-1"),
        ev("message_delta", delta={"stop_reason": "tool_use"}, usage={"output_tokens": 40}),
        ev("message_stop"),
        # subagent turn 1: two parallel tools, blocks split around a result
        AssistantMessage(content=[ToolUseBlock(id="w1", name="WebSearch", input={"query": "x"})],
                         model="opus", parent_tool_use_id="t1", message_id="s1",
                         usage={"input_tokens": 10, "cache_creation_input_tokens": 5, "output_tokens": 3}),
        UserMessage(content=[ToolResultBlock(tool_use_id="w1", content="results")], parent_tool_use_id="t1"),
        AssistantMessage(content=[ToolUseBlock(id="w2", name="WebFetch", input={"url": "https://e.x"})],
                         model="opus", parent_tool_use_id="t1", message_id="s1",
                         usage={"input_tokens": 10, "cache_creation_input_tokens": 5, "output_tokens": 3}),
        UserMessage(content=[ToolResultBlock(tool_use_id="w2", content="403", is_error=True)],
                    parent_tool_use_id="t1"),
        # the Agent tool returns, carrying the subagent's exact last-turn usage
        UserMessage(content=[ToolResultBlock(tool_use_id="t1", content="X is 42")],
                    tool_use_result={"usage": {"input_tokens": 1, "cache_read_input_tokens": 20,
                                               "output_tokens": 60},
                                     "resolvedModel": "opus", "totalTokens": 81}),
        # root turn 2: final answer
        ev("message_start", message={"id": "r2", "model": "opus", "usage": {
            "input_tokens": 3, "cache_read_input_tokens": 200, "output_tokens": 1}}),
        AssistantMessage(content=[TextBlock(text="X is 42.")], model="opus", message_id="r2"),
        ev("message_delta", delta={"stop_reason": "end_turn"}, usage={"output_tokens": 30}),
        ev("message_stop"),
        ResultMessage(subtype="success", duration_ms=1000, duration_api_ms=900, is_error=False,
                      num_turns=2, session_id="sess-1", total_cost_usd=0.01, result="X is 42.",
                      model_usage={
                          "opus": {"inputTokens": 16, "cacheReadInputTokens": 320,
                                   "cacheCreationInputTokens": 55, "outputTokens": 155},
                          "haiku": {"inputTokens": 500, "outputTokens": 70},
                      }),
    ]


def run(record_io=False):
    spans = []

    def factory(**kw):
        span = FakeSpan(**kw)
        spans.append(span)
        return span

    root = FakeSpan("invoke_agent coordinator")
    tracer = AgentTracer(root, "coordinator", record_io=record_io, span_factory=factory)
    for msg in script():
        tracer.handle(msg)
    tracer.close()
    return root, spans, tracer


def names(span):
    return [c.name for c in span.children]


class TracerTest(unittest.TestCase):
    def test_total_input_includes_cache(self):
        self.assertEqual(total_input_tokens({"input_tokens": 2, "cache_read_input_tokens": 100,
                                             "cache_creation_input_tokens": 50}), 152)

    def test_span_tree_nests_the_handoff(self):
        root, _, _ = run()
        self.assertEqual(names(root), ["execute_tool Agent", "chat opus", "chat opus", "chat haiku"])
        agent_tool = root.children[0]
        self.assertEqual(names(agent_tool), ["invoke_agent research"])
        research = agent_tool.children[0]
        self.assertEqual(sorted(names(research)),
                         ["chat opus", "chat opus", "execute_tool WebFetch", "execute_tool WebSearch"])

    def test_root_turns_use_final_stream_usage(self):
        root, _, _ = run()
        first = [c for c in root.children if c.attrs.get("gen_ai.response.id") == "r1"][0]
        self.assertEqual(first.attrs["gen_ai.usage.input_tokens"], 152)
        self.assertEqual(first.attrs["gen_ai.usage.output_tokens"], 40)
        self.assertFalse(first.attrs["claude_agent.usage.output_estimated"])

    def test_subagent_turn_counted_once_and_gap_filled(self):
        root, _, _ = run()
        research = root.children[0].children[0]
        chats = [c for c in research.children if c.name.startswith("chat")]
        estimated = [c for c in chats if c.attrs["claude_agent.usage.output_estimated"]]
        self.assertEqual(len(estimated), 1, "split block messages must form one turn")
        self.assertEqual(estimated[0].attrs["gen_ai.usage.input_tokens"], 15)
        self.assertEqual(estimated[0].attrs["gen_ai.usage.output_tokens"], 25)  # 3 + gap of 22
        final = [c for c in chats if not c.attrs["claude_agent.usage.output_estimated"]][0]
        self.assertEqual(final.attrs["gen_ai.usage.input_tokens"], 21)
        self.assertEqual(final.attrs["gen_ai.usage.output_tokens"], 60)

    def test_totals_reconcile_with_sdk(self):
        _, _, tracer = run()
        for model, r in tracer.reconciliation.items():
            self.assertEqual((r["traced_in"], r["traced_out"]), (r["sdk_in"], r["sdk_out"]), model)

    def test_tool_helper_model_gets_a_span(self):
        root, _, _ = run()
        haiku = [c for c in root.children if c.name == "chat haiku"][0]
        self.assertEqual(haiku.attrs["gen_ai.usage.input_tokens"], 500)
        self.assertEqual(haiku.attrs["gen_ai.usage.output_tokens"], 70)

    def test_tool_error_and_everything_ended(self):
        _, spans, _ = run()
        fetch = [s for s in spans if s.name == "execute_tool WebFetch"][0]
        self.assertEqual(fetch.status, "error")
        self.assertTrue(all(s.ended for s in spans), [s.name for s in spans if not s.ended])

    def test_io_off_by_default_and_on_when_asked(self):
        _, spans, _ = run(record_io=False)
        self.assertFalse(any("gen_ai.tool.call.arguments" in s.attrs for s in spans))
        _, spans, _ = run(record_io=True)
        search = [s for s in spans if s.name == "execute_tool WebSearch"][0]
        self.assertIn("gen_ai.tool.call.arguments", search.attrs)

    def test_init_records_tool_and_connector_counts(self):
        root, _, _ = run()
        self.assertEqual(root.attrs["claude_agent.tools_loaded"], 2)
        self.assertEqual(root.attrs["claude_agent.mcp_servers_attached"], 0)


if __name__ == "__main__":
    unittest.main()
