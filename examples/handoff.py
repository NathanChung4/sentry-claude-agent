"""A coordinator agent hands a web question to a research subagent, traced in Sentry.

    export SENTRY_DSN=...
    python examples/handoff.py "Which year was the Python language first released?"
"""

import os
import sys

import anyio
import sentry_sdk
from claude_agent_sdk import AgentDefinition, ClaudeAgentOptions, ResultMessage

from sentry_claude_agent import traced_query

WEB = ["WebSearch", "WebFetch"]

options = ClaudeAgentOptions(
    system_prompt=(
        "You are a coordinator. For questions that need the web, hand them to the "
        "research agent with a self-contained brief and wait for it (never run it in "
        "the background). Then answer briefly, citing its sources."
    ),
    # Load only the tools this run needs. Without `tools`, the session loads ~20
    # built-in tools; with `tools` but without strict_mcp_config, every connector
    # tool from the user's account loads up front. Use both.
    tools=["Agent", *WEB],
    strict_mcp_config=True,
    allowed_tools=["Agent", *WEB],
    setting_sources=[],
    agents={
        "research": AgentDefinition(
            description="Finds and reads sources on the web.",
            prompt="Research the brief using the web. Cite each source with its URL.",
            tools=WEB,
        )
    },
)


async def main(question: str) -> None:
    async for msg in traced_query(prompt=question, options=options, agent_name="coordinator",
                                  pipeline="example", record_io=True):
        if isinstance(msg, ResultMessage):
            print(msg.result)


if __name__ == "__main__":
    sentry_sdk.init(dsn=os.environ["SENTRY_DSN"], traces_sample_rate=1.0)
    anyio.run(main, " ".join(sys.argv[1:]) or "Which year was Python first released?")
    sentry_sdk.flush()
