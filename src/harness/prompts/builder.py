import logging
from collections.abc import Sequence
from datetime import date
from importlib.resources import files
from pathlib import Path

from harness.core import HarnessModel

logger = logging.getLogger(__name__)

_CUT_NOTE = "\n[... cut: the project instructions are longer than the limit ...]"


class ProjectFile(HarnessModel):
    """e.g: AGENTS.md, to be passed to model."""

    path: str  # relative to the outermost folder searched, e.g. "AGENTS.md" or "backend/AGENTS.md"
    text: str


def load_base_prompt(file_name:str) -> str:
    """The fixed part of the system prompt. It ships inside the package, next to this file."""
    return files("harness.prompts").joinpath(file_name).read_text(encoding="utf-8").strip()


def find_git_root(start: Path) -> Path | None:
    """The nearest folder at or above ``start`` that holds .git, or None."""
    return next((folder for folder in (start, *start.parents) if (folder / ".git").exists()), None)


def find_project_files(workspace: Path, *, names: Sequence[str], max_chars: int) -> list[ProjectFile]:
    """Load into system prompt instruction files"""

    top = find_git_root(workspace) or workspace
    folders = [workspace, *workspace.parents]
    folders = folders[: folders.index(top) + 1]  # closest first, up to and including the git root

    found: list[ProjectFile] = []
    budget = max_chars
    for folder in folders:
        for name in names:
            if budget <= 0:
                break
            path = folder / name
            if not path.is_file():
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace").strip()
            except OSError as exc:
                logger.warning("could not read %s: %s", path, exc)
                continue
            if not text:
                continue
            if len(text) > budget:
                text = text[:budget] + _CUT_NOTE
            budget -= len(text)
            found.append(ProjectFile(path=path.relative_to(top).as_posix(), text=text))
    found.reverse()  # outermost first
    return found


def render_system_prompt(base: str, *, workspace: Path, today: date, project_files: Sequence[ProjectFile]) -> str:
    """The fixed rules come first and never change, so the provider can cache them across sessions."""
    # git_root = find_git_root(workspace)
    environment = "\n".join([
        f"Workspace: {workspace}",
        # f"Git repository: {git_root if git_root else 'no'}",
        # f"Operating system: {platform.system()} {platform.release()}",
        f"Today's date: {today.isoformat()}",
    ])
    parts = [base, f"<environment>\n{environment}\n</environment>"]
    if project_files:
        body = "\n\n".join(f'<file path="{f.path}">\n{f.text}\n</file>' for f in project_files)
        parts.append(
            "<project_instructions>\n"
            "These come from instruction files in the project. When two files disagree, the later one wins.\n\n"
            f"{body}\n"
            "</project_instructions>"
        )
    return "\n\n".join(parts)