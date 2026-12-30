import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final, Literal

import yaml

from harness.core import HarnessModel

logger = logging.getLogger(__name__)

SKILL_FILE: Final = "SKILL.md"

# Format rules of the Agent Skills spec (agentskills.io), the same in every harness: not tunable.
_NAME: Final = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
_MAX_NAME_CHARS: Final = 64
_MAX_DESCRIPTION_CHARS: Final = 1024
# "---", the YAML, "---" at the very start of the file. The body is everything after it.
_FRONTMATTER: Final = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)

type SkillSource = Literal["project", "user"]


class SkillFormatError(Exception):
    """A SKILL.md that cannot be used. Discovery logs it and skips the skill."""


class SkillRoot(HarnessModel):
    """A folder that holds one folder per skill, e.g. ~/harness/skills/."""

    path: Path
    source: SkillSource


class Skill(HarnessModel):
    name: str
    description: str
    folder: Path  # the skill's own folder; files the skill mentions are relative to it
    body: str  # the instructions, without the frontmatter
    source: SkillSource


def discover_skills(roots: Sequence[SkillRoot], *, max_chars: int) -> list[Skill]:
    """Every valid skill under ``roots``, sorted by name. Roots come in priority order: on a shared name the first wins."""
    found: dict[str, Skill] = {}
    for root in roots:
        if not root.path.is_dir():
            continue
        for folder in sorted(p for p in root.path.iterdir() if p.is_dir()):
            file = folder / SKILL_FILE
            if not file.is_file():
                continue
            try:
                skill = load_skill(file, source=root.source, max_chars=max_chars)
            except SkillFormatError as exc:
                logger.warning("skipped skill %s: %s", file, exc)
                continue
            if skill.name in found:
                logger.info("skill %r in %s is hidden by the one in %s", skill.name, folder, found[skill.name].folder)
                continue
            found[skill.name] = skill
    return sorted(found.values(), key=lambda s: s.name)


def load_skill(file: Path, *, source: SkillSource, max_chars: int) -> Skill:
    """Read and check one SKILL.md. Raises SkillFormatError with a reason a human can act on."""
    try:
        if file.stat().st_size > max_chars * 4:  # UTF-8 is at most 4 bytes a character: too big without reading it
            raise SkillFormatError(f"larger than the limit of {max_chars} characters")
        text = file.read_text(encoding="utf-8", errors="replace").removeprefix("\ufeff") # handling Byte Order Mark(BOM)
    except OSError as exc:
        raise SkillFormatError(f"cannot be read: {exc}") from exc

    meta, body = split_frontmatter(text)
    name = _check_name(meta.get("name"), folder=file.parent)
    description = _check_description(meta.get("description"))
    if not body:
        raise SkillFormatError("has no instructions after the frontmatter")
    if len(body) > max_chars:
        raise SkillFormatError(f"has {len(body)} characters; the limit is {max_chars}")
    return Skill(name=name, description=description, folder=file.parent, body=body, source=source)


def split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    match = _FRONTMATTER.match(text)
    if match is None:
        raise SkillFormatError("does not start with a '---' frontmatter block")
    try:
        meta = yaml.safe_load(match.group(1))  # safe_load: plain data only, never Python objects
    except yaml.YAMLError as exc:
        raise SkillFormatError(f"has invalid YAML frontmatter: {exc}") from exc
    if not isinstance(meta, dict):
        raise SkillFormatError("frontmatter must be key: value pairs")
    return meta, text[match.end():].strip()


def _check_name(name: object, *, folder: Path) -> str:
    if not isinstance(name, str) or not _NAME.match(name) or len(name) > _MAX_NAME_CHARS:
        raise SkillFormatError(
            f"name must be lowercase letters, digits and single hyphens, at most {_MAX_NAME_CHARS} characters; "
            f"got {name!r}"
        )
    if name != folder.name:
        raise SkillFormatError(f"name {name!r} differs from its folder name {folder.name!r}")
    return name


def _check_description(description: object) -> str:
    if not isinstance(description, str) or not description.strip():
        raise SkillFormatError("needs a description: it is how the model decides when to use the skill")
    text = " ".join(description.split())  # one line in the tool description
    if len(text) > _MAX_DESCRIPTION_CHARS:
        raise SkillFormatError(f"description is longer than {_MAX_DESCRIPTION_CHARS} characters")
    return text