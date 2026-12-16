# sentry-claude-agent

[Sentry Agent Tracing](https://docs.sentry.io/product/insights/ai/agents/) for the [Claude Agent SDK](https://github.com/anthropics/claude-agent-sdk-python) (Python).

**Write-up:** [My web-only research agent had my email attached. Sentry traces caught it and cut costs 70%.](https://dev.to/nathan_chung_cb99c9e37cd0/my-web-only-research-agent-had-my-email-attached-sentry-traces-caught-it-and-cut-costs-70-4dol) What this tracer found in a real two-agent setup, with a 24-run before/after.

Sentry has integrations for the Anthropic client, OpenAI Agents, LangChain and others, but not for the Claude Agent SDK. This library is a drop-in replacement for `query()` that turns the SDK's message stream into Sentry's `gen_ai` spans, with subagent handoffs nested and token counts that match the SDK's own totals.

```
invoke_agent coordinator
├─ chat claude-opus-5-5                 one span per model call
├─ execute_tool Agent                   a subagent handoff
│  └─ invoke_agent research
│     ├─ chat claude-opus-5-5
│     ├─ execute_tool WebSearch
│     └─ execute_tool WebFetch
├─ chat claude-opus-5-5
└─ chat claude-haiku-5-5                model calls made inside tools
```

## Install

```bash
pip install sentry-claude-agent
```

## Use

```python
import sentry_sdk
from sentry_claude_agent import traced_query

sentry_sdk.init(dsn="...", traces_sample_rate=1.0)

async for message in traced_query(prompt="...", options=options, agent_name="assistant"):
    ...  # exactly the messages query() yields
```

Then open **Explore → Agents** in Sentry. A full coordinator → research example is in [`examples/handoff.py`](examples/handoff.py).

| Argument | Default | |
|---|---|---|
| `agent_name` | `"agent"` | Root `invoke_agent` span name |
| `pipeline` | none | `gen_ai.pipeline.name` |
| `record_io` | `False` | Attach prompts, outputs and tool arguments/results. Off by default because they can hold private data. |
| `attributes` | none | Extra root-span attributes, e.g. `{"app.variant": "lean"}` for before/after filters |

## Why the token numbers needed work

Passing the SDK's usage straight to Sentry gives wrong numbers in several ways. The library handles each one, and checks itself at the end of every run against the SDK's per-model totals, logging a warning if they differ:

| What the SDK does | What goes wrong | What the library does |
|---|---|---|
| Sends one `AssistantMessage` per content block, each with the same usage | Every model call counted 2× or more | Groups blocks by message id into one `chat` span |
| Puts a start-of-reply usage snapshot on those messages | Output tokens far too low (8 tokens on a 150-word reply) | Turns on stream events (consumed internally unless you asked for them) and uses `message_delta` |
| Sends no stream events for subagents | Subagent output undercounted | Takes the last turn from the Agent tool's result, then spreads the remaining gap over earlier turns, flagged `claude_agent.usage.output_estimated` |
| Leaves the subagent out of `ResultMessage.usage` | Run totals look far too small | Reconciles against `ResultMessage.model_usage` instead |
| Reports parallel tool results between blocks of one message | Turns split, input over-counted | Ends a subagent turn only on a new message id |
| Reports `input_tokens` without cache reads and writes | Sentry's cost math goes wrong or negative | Sends the total, with cache counts as subsets |
| Runs model calls inside tools (the web tools use a smaller model) | Invisible cost | Adds one labeled span from the per-model totals |

## A tip the traces surfaced: load only the tools you need

By default, an SDK session loads about 20 built-in tools, and can attach the account's connectors in the background, even with `setting_sources=[]`. Setting `tools=[...]` alone makes it worse: the on-demand tool loader goes away and every connector tool loads up front. Use both:

```python
ClaudeAgentOptions(tools=["Agent", "WebSearch", "WebFetch"], strict_mcp_config=True, ...)
```

In a 24-run before/after on a coordinator → research handoff, this cut the first call from about 13.7k to 4.6k input tokens and cost per run by 70%, with the same answer quality. The root span records `claude_agent.tools_loaded` and `claude_agent.mcp_servers_attached` so you can see it in your own traces.

## A second tip: the web tools' hidden model

Claude Code's `WebFetch` runs each whole page through a smaller helper model before the agent sees it, and `WebSearch` runs one per search. That spend shows up only in `ResultMessage.model_usage`, which is why this library adds a `chat <helper model>` span for it. After trimming tools, it was the largest token cost in our runs.

Same coordinator → research setup, 4 questions × 3 runs each:

| | WebFetch | WebFetch + "fetch at most 2 pages" | Own fetch tool (strip HTML, first 6,000 chars) |
|---|---|---|---|
| Helper-model tokens per run | 36,302 | 29,703 | 8,231 |
| Time per run | 23.9 s | 21.3 s | 17.6 s |
| Cost per run (API-rate estimate) | $0.073 | $0.064 | $0.085 |
| Answers correct and cited | 12/12 | 12/12 | 12/12 |

Fewer tokens isn't automatically cheaper: an own fetch tool moves page reading onto the main model, which costs more per token. A fetch budget in the subagent's prompt was the cheapest fix; the own tool was the fastest. Per-model spans are what make that trade-off visible.

## Span attributes

Standard `gen_ai.*` attributes per Sentry's [manual instrumentation spec](https://docs.sentry.io/platforms/python/agent-tracing/manual-instrumentation/), plus:

| Attribute | On | Meaning |
|---|---|---|
| `claude_agent.usage.output_estimated` | `chat` | Output tokens were filled in from run totals |
| `claude_agent.tool.server_side` | `execute_tool` | Server-side tool (runs inside the API) |
| `claude_agent.parent_agent` | subagent `invoke_agent` | Who handed off |
| `claude_agent.subagent.totalTokens` / `totalDurationMs` / `totalToolUseCount` | subagent `invoke_agent` | From the Agent tool's result |
| `claude_agent.tools_loaded`, `claude_agent.mcp_servers_attached` | root | From the session's init message |
| `claude_agent.reconciled.<model>` | root | Traced tokens matched the SDK's totals |

## Requirements and limits

- `sentry-sdk` 3.x (span streaming) and `claude-agent-sdk` 0.2+.
- Subagents run in the background (`run_in_background`) finish after the root turn ends and aren't nested correctly yet.
- Model calls inside tools are attributed per run, not per tool call, because the SDK only reports them in run totals.

## Tests

```bash
python -m unittest discover tests
```

The tests replay a scripted handoff offline (no network, no Sentry account) and check the span tree, the usage fixes and the reconciliation.

## License

MIT
