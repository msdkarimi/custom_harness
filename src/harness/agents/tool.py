from collections.abc import Sequence
from typing import Final

from pydantic import Field

from harness.agents.definition import Agent
from harness.agents.runner import AgentRunner
from harness.core import (
    HarnessModel,
    ToolCallContext,
    ToolResult,
    ToolSpec,
    define_tool,
)

AGENT_TOOL: Final = "run_agent"

_DESCRIPTION: Final = """Give one task to another agent and wait for its answer.
The agent works in its own conversation. You get only its final answer, so the files it reads do not fill yours.
- Use it for work with many steps whose details you do not need, for example a long search. Do a single search yourself.
- The agent sees nothing of this conversation. Put everything it needs into `task`: the goal, what you already know, \
exact names and paths, and what the answer must contain.
- Several independent tasks: call this tool once for each, all in the same step. They run at the same time.
- Use the answer. Do not repeat the agent's work; check only what looks wrong or is marked as uncertain.

<available_agents>
{listing}
</available_agents>"""


class AgentArgs(HarnessModel):
    agent: str = Field(min_length=1, description="The agent's name, exactly as listed in <available_agents>")
    task: str = Field(min_length=1, description="The complete task, with everything the agent needs to know")


def agent_tool(agents: Sequence[Agent], runner: AgentRunner, *, max_answer_chars: int) -> ToolSpec:
    """The list is fixed when the tool is built, so the tool description stays the same all session which makes it cacheable."""
    if not agents:
        raise ValueError("agent_tool needs at least one agent; leave the tool out instead")
    by_name = {agent.name: agent for agent in agents}

    async def handler(args: AgentArgs, ctx: ToolCallContext) -> ToolResult:
        agent = by_name.get(args.agent)
        if agent is None:
            return ToolResult(content=f"Unknown agent {args.agent!r}. Available: {', '.join(by_name)}", is_error=True)
        return await runner.run(agent, args.task, parent_id=ctx.session_id)

    return define_tool(
        name=AGENT_TOOL,
        description=_DESCRIPTION.format(listing="\n".join(f"- {a.name}: {a.description}" for a in agents)),
        args=AgentArgs,
        handler=handler,
        read_only=True,  # it changes nothing itself: every tool of the agent passes the same permission gate
        concurrency_safe=True,  # the runner lets agents that can change something run one at a time
        max_output_chars=max_answer_chars,
    )
