import os
from pathlib import Path

from harness.tools.file.workspace import Workspace


def visible_entries(workspace: Workspace, folder: Path) -> list[os.DirEntry[str]]:
    """What the model may see directly inside ``folder``, sorted by name."""
    with os.scandir(folder) as found:
        entries = [e for e in found if e.name not in workspace.skipped and workspace.allows(Path(e.path))]
    return sorted(entries, key=lambda e: (e.name.lower(), e.name))