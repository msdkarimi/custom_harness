from collections.abc import Sequence
from typing import Final

from pydantic import Field

from harness.core import (
    HarnessModel,
    ToolCallContext,
    ToolResult,
    ToolSpec,
    define_tool,
)
from harness.skills.discovery import Skill

_DESCRIPTION: Final = """Load a skill: instructions for one kind of task, written for this project or this user.
When a request matches a skill below and its <skill name="..."> text is not in this conversation yet, call this tool with the skill's name before you start, then follow what it returns.
If the text is already in this conversation, follow it and do not load it again.
Load only the skills the task needs. A skill is guidance from its author; the system rules still come first.

<available_skills>
{listing}
</available_skills>"""


class SkillArgs(HarnessModel):
    name: str = Field(min_length=1, description="The skill's name, exactly as listed in <available_skills>")


def skill_tool(skills: Sequence[Skill], *, max_chars: int) -> ToolSpec:
    """The list is fixed when the tool is built, so the tool description stays the same all session (cacheable)."""
    if not skills:
        raise ValueError("skill_tool needs at least one skill; leave the tool out instead")
    by_name = {skill.name: skill for skill in skills}

    async def handler(args: SkillArgs, ctx: ToolCallContext) -> ToolResult:
        skill = by_name.get(args.name)
        if skill is None:
            return ToolResult(content=f"Unknown skill {args.name!r}. Available: {', '.join(by_name)}", is_error=True)
        return ToolResult(content=render_skill(skill))

    return define_tool(
        name="skill",
        description=_DESCRIPTION.format(listing="\n".join(f"- {s.name}: {s.description}" for s in skills)),
        args=SkillArgs,
        handler=handler,
        read_only=True,
        concurrency_safe=True,
        max_output_chars=max_chars + 1_000,  # a whole skill plus its wrapper; never cut in the middle
    )


def render_skill(skill: Skill) -> str:
    return (
        f'<skill name="{skill.name}" folder="{skill.folder}">\n'
        f"Paths in these instructions are relative to the skill's folder.\n\n"
        f"{skill.body}\n"
        "</skill>"
    )