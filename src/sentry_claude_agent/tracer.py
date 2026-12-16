"""Turn a Claude Agent SDK message stream into Sentry Agent Tracing spans.

Span tree for one run:

    invoke_agent <root>
      chat <model>                      one per API response
      execute_tool <tool>               tool call -> its result
      execute_tool Agent                a subagent handoff
        invoke_agent <subagent>
          chat <model>
          execute_tool <tool>
      chat <model> (tool helper)        model calls made inside tools (run totals)

Where usage comes from, because the SDK reports it differently per level:

- Root turns: final usage from stream events (message_start / message_delta).
- Subagent turns: the SDK sends no stream events for subagents, and each
  per-block AssistantMessage carries a start-of-reply usage snapshot. The last
  turn's exact usage comes from the Agent tool's result; earlier turns are held
  until the run ends and the missing output tokens (per-model totals minus what
  was traced) are spread across them. They carry
  ``claude_agent.usage.output_estimated = True``.
- Model calls made inside tools (e.g. the web tools' helper model) appear only
  in ``ResultMessage.model_usage``; they get one labeled span at the end.

Token semantics: Anthropic's ``input_tokens`` excludes cache reads and writes.
Sentry expects ``gen_ai.usage.input_tokens`` to be the total, with cache counts
as subsets, so the tracer adds them back. Passing Anthropic's number straight
through makes Sentry's cost math go wrong or negative.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from claude_agent_sdk import (
    AssistantMessage,
    ResultMessage,
    ServerToolResultBlock,
    ServerToolUseBlock,
    StreamEvent,
    SystemMessage,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)

log = logging.getLogger("sentry_claude_agent")

SUBAGENT_TOOLS = ("Agent", "Task")
PREFIX = "claude_agent"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def total_input_tokens(usage: dict) -> int:
    """Anthropic input + cache reads + cache writes: the total Sentry expects."""
    return (
        (usage.get("input_tokens") or 0)
        + (usage.get("cache_read_input_tokens") or 0)
        + (usage.get("cache_creation_input_tokens") or 0)
    )


def _messages(role: str, text: str) -> str:
    return json.dumps([{"role": role, "parts": [{"type": "text", "content": text}]}])


def _as_dict(obj: Any) -> dict:
    if isinstance(obj, dict):
        return obj
    return dict(vars(obj)) if obj is not None else {}


def _default_span_factory(**kwargs):
    import sentry_sdk

    return sentry_sdk.start_span(**kwargs)


@dataclass
class _Turn:
    id: Optional[str]
    model: str
    start: datetime
    usage: dict
    parts: list = field(default_factory=list)
    stop: Optional[str] = None
    estimated: bool = False
    streamed: bool = False
    end: Optional[datetime] = None


@dataclass
class _Agent:
    name: str
    span: Any
    turn: Optional[_Turn] = None
    turn_start: datetime = field(default_factory=_now)
    ended_at: Optional[datetime] = None


class AgentTracer:
    """Feed it every message from ``query()``; it builds the spans.

    Usually you don't use this directly: :func:`sentry_claude_agent.traced_query`
    wraps ``query()`` and drives it for you.

    Args:
        root_span: the open ``invoke_agent`` span for the run.
        root_name: the root agent's name.
        record_io: attach prompts, outputs and tool arguments/results. Sentry
            treats these as sensitive; leave it off unless you want them stored.
        max_attr_chars: truncate long text attributes to this many characters.
        add_tool_model_usage: add a span for model usage the trace could not
            attribute to an agent turn (model calls made inside tools).
        span_factory: how spans are started (tests pass a fake).
    """

    def __init__(
        self,
        root_span,
        root_name: str = "agent",
        *,
        record_io: bool = False,
        max_attr_chars: int = 5000,
        add_tool_model_usage: bool = True,
        span_factory: Callable[..., Any] = _default_span_factory,
    ):
        self.record_io = record_io
        self.max_chars = max_attr_chars
        self.add_tool_model_usage = add_tool_model_usage
        self._start_span = span_factory
        self.root = _Agent(root_name, root_span)
        self.agents: dict = {None: self.root}  # parent_tool_use_id -> _Agent
        self.tools: dict = {}                  # tool_use_id -> span
        self.traced: dict = {}                 # model -> {"in", "out"}
        self.pending: list = []                # (agent, turn) held until totals are known
        self.finished_subagents: list = []
        self.session_id: Optional[str] = None
        self.reconciliation: dict = {}         # model -> traced vs SDK totals, after the run

    # --- helpers ------------------------------------------------------------
    def _clip(self, value: Any) -> str:
        text = value if isinstance(value, str) else json.dumps(value, default=str)
        return (text or "")[: self.max_chars]

    def _count(self, t: _Turn) -> None:
        m = self.traced.setdefault(t.model, {"in": 0, "out": 0})
        m["in"] += total_input_tokens(t.usage)
        m["out"] += t.usage.get("output_tokens") or 0

    # --- spans ----------------------------------------------------------------
    def _close_turn(self, ag: _Agent) -> None:
        t = ag.turn
        if t is None:
            return
        if t.end is None:
            t.end = _now()
        self._count(t)
        if t.estimated:
            self.pending.append((ag, t))
        else:
            self._emit_chat(ag, t)
        ag.turn = None

    def _emit_chat(self, ag: _Agent, t: _Turn) -> None:
        u = t.usage
        attrs = {
            "sentry.op": "gen_ai.chat",
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": "anthropic",
            "gen_ai.agent.name": ag.name,
            "gen_ai.request.model": t.model,
            "gen_ai.response.model": t.model,
            "gen_ai.usage.input_tokens": total_input_tokens(u),
            "gen_ai.usage.cache_read.input_tokens": u.get("cache_read_input_tokens") or 0,
            "gen_ai.usage.cache_write.input_tokens": u.get("cache_creation_input_tokens") or 0,
            "gen_ai.usage.output_tokens": u.get("output_tokens") or 0,
            f"{PREFIX}.usage.output_estimated": t.estimated,
        }
        if t.id:
            attrs["gen_ai.response.id"] = t.id
        if t.stop:
            attrs["gen_ai.response.finish_reasons"] = json.dumps([t.stop])
        if self.session_id:
            attrs["gen_ai.conversation.id"] = self.session_id
        if self.record_io and t.parts:
            attrs["gen_ai.output.messages"] = self._clip([{"role": "assistant", "parts": t.parts}])
        span = self._start_span(name=f"chat {t.model}", parent_span=ag.span, active=False,
                                start_timestamp=t.start, attributes=attrs)
        span.end(t.end)

    def _open_tool(self, ag: _Agent, block, server: bool) -> None:
        attrs = {
            "sentry.op": "gen_ai.execute_tool",
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.agent.name": ag.name,
            "gen_ai.tool.name": block.name,
            f"{PREFIX}.tool.server_side": server,
        }
        if self.record_io:
            attrs["gen_ai.tool.call.arguments"] = self._clip(block.input)
        span = self._start_span(name=f"execute_tool {block.name}", parent_span=ag.span,
                                active=False, attributes=attrs)
        self.tools[block.id] = span
        if block.name in SUBAGENT_TOOLS:
            sub_name = (block.input or {}).get("subagent_type") or "subagent"
            sub_attrs = {
                "sentry.op": "gen_ai.invoke_agent",
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.agent.name": sub_name,
                f"{PREFIX}.parent_agent": ag.name,
            }
            if self.record_io:
                sub_attrs["gen_ai.input.messages"] = self._clip(
                    _messages("user", (block.input or {}).get("prompt", "")))
            sub_span = self._start_span(name=f"invoke_agent {sub_name}", parent_span=span,
                                        active=False, attributes=sub_attrs)
            self.agents[block.id] = _Agent(sub_name, sub_span)

    def _close_tool(self, tool_use_id: str, content, is_error: bool, result_meta: dict) -> None:
        sub = self.agents.pop(tool_use_id, None)
        if sub is not None:
            self._finish_subagent(sub, content, result_meta)
        span = self.tools.pop(tool_use_id, None)
        if span is None:
            return
        if self.record_io:
            span.set_attribute("gen_ai.tool.call.result", self._clip(content))
        if is_error:
            span.status = "error"
            span.set_attribute("error.type", "tool_error")
        span.end()

    def _finish_subagent(self, sub: _Agent, content, meta: dict) -> None:
        final_usage = dict(meta.get("usage") or {})
        model = meta.get("resolvedModel") or (sub.turn.model if sub.turn else None) or "unknown"
        if isinstance(content, str):
            text = content
        else:
            text = " ".join(c.get("text", "") for c in (content or []) if isinstance(c, dict))
        t = sub.turn
        if t is not None and t.stop != "tool_use" and not any(p["type"] == "tool_call" for p in t.parts):
            t.usage, t.estimated = final_usage, False  # the buffered turn is the final answer
        else:
            self._close_turn(sub)
            if final_usage:
                sub.turn = _Turn(id=None, model=model, start=sub.turn_start, usage=final_usage,
                                 parts=[{"type": "text", "content": text}], stop="end_turn")
        self._close_turn(sub)
        if self.record_io:
            sub.span.set_attribute("gen_ai.output.messages", self._clip(_messages("assistant", text)))
        for key in ("totalTokens", "totalDurationMs", "totalToolUseCount"):
            if isinstance(meta.get(key), (int, float)):
                sub.span.set_attribute(f"{PREFIX}.subagent.{key}", meta[key])
        sub.ended_at = _now()
        self.finished_subagents.append(sub)

    # --- message handling -------------------------------------------------------
    def handle(self, msg: Any) -> None:
        """Process one message yielded by ``query()``."""
        if isinstance(msg, StreamEvent):
            self._on_stream(msg)
        elif isinstance(msg, AssistantMessage):
            self._on_assistant(msg)
        elif isinstance(msg, UserMessage):
            self._on_user(msg)
        elif isinstance(msg, ResultMessage):
            self._on_result(msg)
        elif isinstance(msg, SystemMessage) and msg.subtype == "init":
            data = msg.data or {}
            self.root.span.set_attribute(f"{PREFIX}.tools_loaded", len(data.get("tools") or []))
            self.root.span.set_attribute(f"{PREFIX}.mcp_servers_attached", len(data.get("mcp_servers") or []))

    def _on_stream(self, msg: StreamEvent) -> None:
        ag = self.agents.get(msg.parent_tool_use_id)
        if ag is None:
            return
        ev = msg.event or {}
        kind = ev.get("type")
        if kind == "message_start":
            m = ev.get("message") or {}
            ag.turn = _Turn(id=m.get("id"), model=m.get("model", ""), start=ag.turn_start,
                            usage=dict(m.get("usage") or {}), streamed=True)
            self._set_session(msg.session_id)
        elif kind == "message_delta" and ag.turn is not None:
            ag.turn.usage.update({k: v for k, v in (ev.get("usage") or {}).items() if v is not None})
            ag.turn.stop = (ev.get("delta") or {}).get("stop_reason")
        elif kind == "message_stop" and ag.turn is not None:
            self._close_turn(ag)

    def _set_session(self, session_id: Optional[str]) -> None:
        if session_id and self.session_id is None:
            self.session_id = session_id
            try:
                import sentry_sdk.ai

                sentry_sdk.ai.set_conversation_id(session_id)
            except Exception:  # pragma: no cover - older SDKs
                pass

    def _on_assistant(self, msg: AssistantMessage) -> None:
        ag = self.agents.get(msg.parent_tool_use_id)
        if ag is None:
            return
        self._set_session(msg.session_id)
        t = ag.turn
        if t is None or not t.streamed:
            # No stream events at this level: one message per content block,
            # grouped by message id; usage is a start-of-reply snapshot.
            if t is not None and t.id != msg.message_id:
                self._close_turn(ag)
                t = None
            if t is None:
                ag.turn = t = _Turn(id=msg.message_id, model=msg.model, start=ag.turn_start,
                                    usage=dict(msg.usage or {}), stop=msg.stop_reason, estimated=True)
            t.end = _now()
        for block in msg.content:
            if isinstance(block, TextBlock):
                t.parts.append({"type": "text", "content": block.text})
            elif isinstance(block, (ToolUseBlock, ServerToolUseBlock)):
                t.parts.append({"type": "tool_call", "name": block.name, "arguments": block.input})
                if not t.streamed:
                    t.stop = "tool_use"
                self._open_tool(ag, block, server=isinstance(block, ServerToolUseBlock))
            elif isinstance(block, ServerToolResultBlock):
                content = block.content or {}
                self._close_tool(block.tool_use_id, content, "error" in str(content.get("type", "")), {})

    def _on_user(self, msg: UserMessage) -> None:
        if not isinstance(msg.content, list):
            return
        meta = msg.tool_use_result if isinstance(msg.tool_use_result, dict) else {}
        for block in msg.content:
            if isinstance(block, ToolResultBlock):
                self._close_tool(block.tool_use_id, block.content, bool(block.is_error), meta)
        ag = self.agents.get(msg.parent_tool_use_id)
        if ag is not None:
            # Parallel tool results arrive between block messages of one turn, so
            # the turn ends on a new message id, not here.
            ag.turn_start = _now()

    def _on_result(self, msg: ResultMessage) -> None:
        self._close_turn(self.root)
        model_usage = {k: _as_dict(v) for k, v in (msg.model_usage or {}).items()}
        self._flush_pending(model_usage)
        for model, mu in model_usage.items():
            sdk_in = (mu.get("inputTokens") or 0) + (mu.get("cacheReadInputTokens") or 0) \
                + (mu.get("cacheCreationInputTokens") or 0)
            sdk_out = mu.get("outputTokens") or 0
            seen = self.traced.get(model)
            if seen is None and self.add_tool_model_usage:
                t = _Turn(id=None, model=model, start=self.root.turn_start, end=_now(), usage={
                    "input_tokens": mu.get("inputTokens") or 0,
                    "cache_read_input_tokens": mu.get("cacheReadInputTokens") or 0,
                    "cache_creation_input_tokens": mu.get("cacheCreationInputTokens") or 0,
                    "output_tokens": sdk_out,
                }, parts=[{"type": "text", "content": "model calls made inside tools (run totals)"}])
                self._count(t)
                self._emit_chat(self.root, t)
                seen = self.traced[model]
            seen = seen or {"in": 0, "out": 0}
            self.reconciliation[model] = {"traced_in": seen["in"], "traced_out": seen["out"],
                                          "sdk_in": sdk_in, "sdk_out": sdk_out}
            if (seen["in"], seen["out"]) != (sdk_in, sdk_out):
                log.warning("traced %s tokens (%s in / %s out) differ from SDK totals (%s / %s)",
                            model, seen["in"], seen["out"], sdk_in, sdk_out)
        span = self.root.span
        span.set_attribute(f"{PREFIX}.num_turns", msg.num_turns)
        if msg.total_cost_usd is not None:
            span.set_attribute(f"{PREFIX}.total_cost_usd", msg.total_cost_usd)
        if self.record_io and msg.result:
            span.set_attribute("gen_ai.output.messages", self._clip(_messages("assistant", msg.result)))
        if msg.is_error:
            span.status = "error"

    def _flush_pending(self, model_usage: dict) -> None:
        for model in {t.model for _, t in self.pending}:
            held = [t for _, t in self.pending if t.model == model]
            gap = (model_usage.get(model, {}).get("outputTokens") or 0) - self.traced[model]["out"]
            if gap > 0:
                share, extra = divmod(gap, len(held))
                for i, t in enumerate(held):
                    t.usage["output_tokens"] = (t.usage.get("output_tokens") or 0) + share + (i < extra)
                self.traced[model]["out"] += gap
        for ag, t in self.pending:
            self._emit_chat(ag, t)
        self.pending.clear()
        for sub in self.finished_subagents:
            sub.span.end(sub.ended_at)
        self.finished_subagents.clear()

    def close(self) -> None:
        """End anything still open (call after the stream ends, even on error)."""
        for tool_id in list(self.tools):
            span = self.tools[tool_id]
            span.status = "error"
            span.set_attribute("error.type", "no_result")
            self._close_tool(tool_id, "no result", True, {})
        for key in [k for k in self.agents if k is not None]:
            sub = self.agents.pop(key)
            self._close_turn(sub)
            sub.span.end()
        self._close_turn(self.root)
        for ag, t in self.pending:
            self._emit_chat(ag, t)
        self.pending.clear()
        for sub in self.finished_subagents:
            sub.span.end(sub.ended_at)
        self.finished_subagents.clear()
