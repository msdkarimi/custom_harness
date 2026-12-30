import logging
from collections.abc import Sequence
from pathlib import Path

from pydantic import Field, ValidationError

from harness.core import HarnessError, HarnessModel, ReasoningEffort, ToolSpec
from harness.skills import SkillFormatError, split_frontmatter

logger = logging.getLogger(__name__)


class AgentFileError(HarnessError):
    """An agent that cannot be used. It is logged, and the agent is skipped."""


class Agent(HarnessModel):
    name: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$", max_length=64)
    description: str = Field(min_length=1, max_length=1024)  # how the main agent decides when to use it
    instructions: str = Field(min_length=1)  # the text below the settings
    tools: tuple[str, ...] | None = Field(default=None, min_length=1)  # None: every tool that only reads
    model: str | None = None  # None means the main agent's model. Another one must be in the model list
    reasoning_effort: ReasoningEffort | None = None  # None: the main agent's
    max_steps: int | None = Field(default=None, ge=1)  # model calls per task; None means the setting


def discover_agents(folders: Sequence[Path], *, max_chars: int) -> list[Agent]:
    found: dict[str, Agent] = {}
    for folder in folders:
        for file in sorted(folder.glob("*.md")):
            try:
                agent = load_agent(file, max_chars=max_chars)
            except AgentFileError as exc:
                logger.warning("skipped agent %s: %s", file, exc)
                continue
            found.setdefault(agent.name, agent)
    return sorted(found.values(), key=lambda a: a.name)


def load_agent(file: Path, *, max_chars: int) -> Agent:
    try:
        text = file.read_text(encoding="utf-8").removeprefix("\ufeff") # remove BOM
        if len(text) > max_chars:
            raise AgentFileError(f"has {len(text)} characters; the limit is {max_chars}")
        meta, body = split_frontmatter(text)
        agent = Agent.model_validate({**meta, "instructions": body})
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        raise AgentFileError(problems) from None
    except (OSError, UnicodeDecodeError, SkillFormatError) as exc:
        raise AgentFileError(str(exc)) from exc
    if agent.name != file.stem:
        raise AgentFileError(f"name {agent.name!r} differs from its file name {file.name!r}")
    return agent


def pick_tools(agent: Agent, tools: Sequence[ToolSpec]) -> tuple[ToolSpec, ...]:
    """The tools of ``agent``. ``tools`` are those an agent may have at all."""
    if agent.tools is None:
        return tuple(tool for tool in tools if tool.read_only)
    unknown = set(agent.tools) - {tool.name for tool in tools}
    if unknown:
        raise AgentFileError(f"these tools do not exist or are not for agents: {', '.join(sorted(unknown))}")
    return tuple(tool for tool in tools if tool.name in agent.tools)
