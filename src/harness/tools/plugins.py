import importlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from pydantic import JsonValue

from harness.core import HarnessError, ToolSpec
from harness.tools.file.versions import FileVersions
from harness.tools.file.workspace import Workspace


@dataclass(frozen=True)
class PluginContext:
    """What a plugin gets to build its tools with. Plugins never read settings themselves."""

    workspace: Workspace
    versions: FileVersions  # shared with read_file and edit_file
    options: Mapping[str, JsonValue] = field(default_factory=dict)  # from HARNESS_PLUGIN_OPTIONS


type BuildTools = Callable[[PluginContext], Sequence[ToolSpec]]


def load_plugin_tools(names: Sequence[str], context: PluginContext) -> list[ToolSpec]:
    """Import each module and call its ``build_tools(context)``."""
    tools: list[ToolSpec] = []
    for name in names:
        build = _build_function(name)
        tools.extend(build(context))
    return tools


def _build_function(name: str) -> BuildTools:
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name is not None and (name == exc.name or name.startswith(exc.name + ".")):
            raise HarnessError(f"plugin {name!r} not found: remove it from HARNESS_PLUGINS on this computer") from exc
        raise  # the plugin exists, but something it imports is missing: show the real error
    build = getattr(module, "build_tools", None)
    if not callable(build):
        raise HarnessError(f"plugin {name!r} has no function build_tools(context)")
    return build  # type: ignore[no-any-return]