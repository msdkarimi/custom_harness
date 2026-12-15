import asyncio
import hashlib
from pathlib import Path

from pydantic import ValidationError

from harness.core import AllowRule, HarnessError, HarnessModel, RuleStore
from harness.sessions.files import replace_file


class PermissionFileError(HarnessError):
    """The saved rules cannot be read. Nothing is allowed on a guess."""


class _RulesFile(HarnessModel):
    workspace: str  # for the human who opens the file
    allow: tuple[AllowRule, ...] = ()


class JsonRuleStore:
    """One JSON file per workspace, in the user's own folder.

    Never inside the workspace: a cloned repository could then ship a file that allows its own commands.
    """

    def __init__(self, root: Path, *, workspace: Path) -> None:
        self._workspace = str(workspace)
        digest = hashlib.sha256(self._workspace.encode("utf-8", "surrogateescape")).hexdigest()[:16]
        self._path = root / f"{workspace.name or 'root'}-{digest}.json"

    @property
    def path(self) -> Path:
        return self._path

    async def load(self) -> tuple[AllowRule, ...]:
        return await asyncio.to_thread(self._read)

    async def add(self, rule: AllowRule) -> None:
        await asyncio.to_thread(self._add, rule)

    def _read(self) -> tuple[AllowRule, ...]:
        try:
            return _RulesFile.model_validate_json(self._path.read_bytes()).allow
        except FileNotFoundError:
            return ()
        except (OSError, ValidationError) as exc:
            raise PermissionFileError(f"cannot read the saved permissions in {self._path}; fix or delete it") from exc

    def _add(self, rule: AllowRule) -> None:
        rules = self._read()  # read again: another session may have added a rule
        if rule in rules:
            return
        data = _RulesFile(workspace=self._workspace, allow=(*rules, rule))
        replace_file(self._path, data.model_dump_json(indent=2).encode("utf-8"))


_check: RuleStore = JsonRuleStore(Path("."), workspace=Path("."))