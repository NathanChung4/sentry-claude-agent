"""Sentry Agent Tracing for the Claude Agent SDK.

    from sentry_claude_agent import traced_query

    async for message in traced_query(prompt="...", options=options, agent_name="assistant"):
        ...  # the same messages query() yields

Call ``sentry_sdk.init(...)`` with tracing enabled first.
"""

from __future__ import annotations

import dataclasses
from typing import Any, AsyncIterator, Optional

from claude_agent_sdk import ClaudeAgentOptions, StreamEvent, query

from .tracer import PREFIX, AgentTracer, _messages, total_input_tokens

__all__ = ["traced_query", "AgentTracer", "total_input_tokens"]
__version__ = "0.1.0"


async def traced_query(
    *,
    prompt: Any,
    options: Optional[ClaudeAgentOptions] = None,
    agent_name: str = "agent",
    pipeline: Optional[str] = None,
    record_io: bool = False,
    attributes: Optional[dict] = None,
    **query_kwargs: Any,
) -> AsyncIterator[Any]:
    """Run ``claude_agent_sdk.query()`` inside an ``invoke_agent`` span.

    Yields exactly the messages ``query()`` would. Stream events are turned on
    internally (they carry each turn's final token usage); if you didn't ask for
    them in ``options``, they're consumed here and not yielded.

    Args:
        prompt: passed to ``query()``.
        options: passed to ``query()``.
        agent_name: name of the root agent span.
        pipeline: optional ``gen_ai.pipeline.name``.
        record_io: attach prompts, outputs and tool arguments/results to spans.
            Off by default: they can hold private data.
        attributes: extra attributes for the root span (e.g. a variant tag).
    """
    import sentry_sdk

    options = options or ClaudeAgentOptions()
    wants_stream = bool(getattr(options, "include_partial_messages", False))
    if not wants_stream:
        options = dataclasses.replace(options, include_partial_messages=True)

    root_attrs = {
        "sentry.op": "gen_ai.invoke_agent",
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.name": agent_name,
    }
    if pipeline:
        root_attrs["gen_ai.pipeline.name"] = pipeline
    if record_io:
        if isinstance(prompt, str):
            root_attrs["gen_ai.input.messages"] = _messages("user", prompt)
        if isinstance(options.system_prompt, str):
            root_attrs["gen_ai.system_instructions"] = options.system_prompt
    root_attrs.update(attributes or {})

    with sentry_sdk.start_span(name=f"invoke_agent {agent_name}", attributes=root_attrs) as root:
        tracer = AgentTracer(root, agent_name, record_io=record_io)
        try:
            async for msg in query(prompt=prompt, options=options, **query_kwargs):
                tracer.handle(msg)
                if isinstance(msg, StreamEvent) and not wants_stream:
                    continue
                yield msg
        except BaseException:
            root.status = "error"
            raise
        finally:
            tracer.close()
            for model, r in tracer.reconciliation.items():
                root.set_attribute(f"{PREFIX}.reconciled.{model}",
                                   r["traced_in"] == r["sdk_in"] and r["traced_out"] == r["sdk_out"])
