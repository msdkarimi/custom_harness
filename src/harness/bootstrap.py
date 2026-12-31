import logging
import sys
from collections.abc import Sequence
from datetime import date
from functools import partial

from langfuse import Langfuse, is_langfuse_span

from harness.agents import (
    Agent,
    AgentFileError,
    AgentRunner,
    OnAgentEvent,
    agent_tool,
    discover_agents,
    pick_tools,
)
from harness.context import (
    AgeProjector,
    AgePruner,
    ChainProjector,
    CompactionLimits,
    HysteresisPruner,
    ImageProjector,
    ServerToolUseClearing,
    SummaryCompactor,
    ToolUseClearProjector,
)
from harness.core import (
    Approver,
    Asker,
    Compactor,
    ConversationStore,
    Engine,
    EventLog,
    EventSink,
    HarnessError,
    HistoryPruner,
    ModelProvider,
    NoProjection,
    NoPruner,
    PruningPolicy,
    RequestProjector,
    SessionLimit,
    SessionMetaStore,
    ToolSpec,
    ToolUseClearing,
)
from harness.engines import EchoEngine, LoopEngine
from harness.models import ModelCatalog, load_catalog
from harness.prompts import find_project_files, load_base_prompt, render_system_prompt
from harness.providers import (
    IdleTimeoutProvider,
    OpenAIChatProvider,
    OpenAIResponsesProvider,
    RetryingProvider,
    RetryPolicy,
)
from harness.runtime import (
    PermissionGate,
    Prices,
    Session,
    guard_tools,
    standard_limits,
)
from harness.sessions import (
    FileImageStore,
    JsonlConversationStore,
    JsonlEventLog,
    JsonRuleStore,
    JsonSessionMetaStore,
    NullEventSink,
)
from harness.settings import Settings
from harness.skills import Skill, SkillRoot, discover_skills, skill_tool
from harness.telemetry import LangfuseSink
from harness.tools import (
    ASK_USER_TOOL,
    TODO_TOOL,
    AskUserLimits,
    EditFileLimits,
    FileVersions,
    GrepLimits,
    ImageLimits,
    PluginContext,
    ReadFileLimits,
    TodoLimits,
    Workspace,
    WriteFileLimits,
    ask_user_tool,
    edit_file_tool,
    find_ripgrep,
    grep_tool,
    list_dir_tool,
    load_plugin_tools,
    read_file_tool,
    todo_tool,
    view_image_tool,
    write_file_tool,
)

logger = logging.getLogger(__name__)

# An agent cannot talk to the user, and its plan would replace the main agent's on the screen.
# run_agent is not in build_tools, so an agent can never start another one.
_NOT_FOR_AGENTS = (ASK_USER_TOOL, TODO_TOOL)

def configure_logger(level:str)->None:
    """Third-party loggers at WARNING; harness loggers at `level`; everything to stderr."""

    logging.basicConfig(
        stream=sys.stderr,
        level=logging.WARNING,
        format="%(asctime)s %(levelname)-8s %(name)s %(message)s",
    )
    logging.getLogger("harness").setLevel(level)

def _age_policy(s: Settings) -> PruningPolicy:
    return PruningPolicy(
        context_window_tokens=s.prune_ctx_win_tokens,
        trigger_ratio=s.prune_trigger_ratio,
        chars_per_token=s.chars_per_token,
        keep_last_turns=s.prune_keep_last_turns,
        hard_clear_after_turns=s.prune_hard_clear_after_turns,
        soft_trim_threshold=s.prune_soft_trim_threshold,
        soft_trim_head=s.prune_soft_trim_head,
        soft_trim_tail=s.prune_soft_trim_tail,
    )


def _clearing(s: Settings) -> ToolUseClearing:
    return ToolUseClearing(
        trigger_type=s.clear_trigger_type,
        trigger_value=s.clear_trigger_value,
        keep_tool_uses=s.clear_keep_tool_uses,
        clear_at_least_tokens=s.clear_at_least_tokens,
        exclude_tools=s.clear_exclude_tools,
        clear_tool_inputs=s.clear_tool_inputs,
    )

def build_sink(s: Settings) -> EventSink:
    if not s.langfuse_enabled:
        return NullEventSink()
    if s.langfuse_public_key is None or s.langfuse_secret_key is None:
        raise HarnessError("HARNESS_LANGFUSE_PUBLIC_KEY and HARNESS_LANGFUSE_SECRET_KEY are required")
    client = Langfuse(
        public_key=s.langfuse_public_key,
        secret_key=s.langfuse_secret_key.get_secret_value(),
        base_url=s.langfuse_base_url,
        environment=s.langfuse_environment,
        should_export_span=is_langfuse_span,  # only our spans, nothing from other libraries
    )
    return LangfuseSink(client, capture_content=s.langfuse_capture_content)

def build_context_reduction(s: Settings) -> tuple[RequestProjector, HistoryPruner]:
    if s.provider == "anthropic":
        if s.prune_retainer != "none" or s.prune_projector in ("age", "tool_uses"):
            raise HarnessError(
                "anthropic: client-side pruning edits history and breaks thinking signatures; "
                "use prune_projector='server_tool_uses' and prune_retainer='none'"
            )
    elif s.prune_projector == "server_tool_uses":
        raise HarnessError(f"server-side tool-use clearing is not supported by provider {s.provider!r}")

    match s.prune_projector:
        case "none":
            projector: RequestProjector = NoProjection()
        case "age":
            projector = AgeProjector(_age_policy(s))
        case "tool_uses":
            projector = ToolUseClearProjector(_clearing(s), chars_per_token=s.chars_per_token)
        case "server_tool_uses":
            projector = ServerToolUseClearing(_clearing(s))

    match s.prune_retainer:
        case "none":
            pruner: HistoryPruner = NoPruner()
        case "age":
            pruner = AgePruner(_age_policy(s))
        case "hysteresis":
            pruner = HysteresisPruner(
                window_tokens=s.prune_ctx_win_tokens,
                high=s.hysteresis_high, low=s.hysteresis_low,
                keep_last_turns=s.prune_keep_last_turns, chars_per_token=s.chars_per_token,
            )

    if (isinstance(projector, AgeProjector) and isinstance(pruner, HysteresisPruner)
            and projector.trigger_tokens <= pruner.high_tokens):
        raise HarnessError("the age projector's trigger must be above the hysteresis high mark, or they fight")

    if s.image_input:  # after the check above, which must see the projector itself
        if s.image_keep_in_context >= s.image_max_in_context:
            raise HarnessError("HARNESS_IMAGE_KEEP_IN_CONTEXT must be below HARNESS_IMAGE_MAX_IN_CONTEXT")
        projector = ChainProjector(
            ImageProjector(most=s.image_max_in_context, keep=s.image_keep_in_context),
            projector,)

    return projector, pruner

def build_engine(settings:Settings, projector: RequestProjector|None=None)->Engine:
    match settings.engine:
        case "echo":
            return EchoEngine(
                delay=settings.echo_eng_delay,
                chunk_size=settings.echo_eng_chunk_size,
            )

        case "loop":
            if not settings.model:
                raise HarnessError("HARNESS_MODEL is required for engine 'loop'")
            provider = build_provider(settings)
            return LoopEngine(
                provider,
                model=settings.model,
                projector=projector,
                chars_per_token=settings.chars_per_token,
                max_tokens=settings.max_tokens,
                compactor=build_compactor(settings, provider),
            )

        case "langgraph":
            raise HarnessError(f"engine {settings.engine!r} is not implemented yet")
        case _:
            raise HarnessError(f"engine {settings.engine!r} is not implemented")

def build_compactor(s: Settings, provider: ModelProvider) -> Compactor | None:
    """The summary uses the same provider and model as the turn, so the provider's cache covers most of it."""
    if not s.compaction_enabled:
        return None
    limits = CompactionLimits(
        window_tokens=s.prune_ctx_win_tokens,
        trigger_ratio=s.compaction_trigger_ratio,
        keep_tokens=s.compaction_keep_tokens,
        max_tokens=s.compaction_max_tokens,
        min_summary_chars=s.compaction_min_summary_chars,
        max_attempts=s.compaction_max_attempts,
        chars_per_token=s.chars_per_token,
    )
    return SummaryCompactor(provider, limits, prompt=load_base_prompt(s.compaction_prompt_file))

def build_provider(s:Settings)->ModelProvider:

    if s.provider == "anthropic":
        raise HarnessError("the anthropic adapter is not implemented yet")
    if s.provider == "openai" and s.api_key is None:
        raise HarnessError("HARNESS_API_KEY is required for provider 'openai'")
    if s.provider != "openai" and s.base_url is None:
        raise HarnessError(f"HARNESS_BASE_URL is required for provider {s.provider!r}")

    api_key = s.api_key.get_secret_value() if s.api_key else "not-needed"
    adapter: ModelProvider
    match s.openai_api:
        case "responses":
            adapter = OpenAIResponsesProvider(
                api_key=api_key,
                base_url=s.base_url,
                reasoning_effort=s.openai_reasoning_effort,
                send_cache_key=s.openai_send_cache_key,
                timeout=s.request_timeout_secs,
                images=FileImageStore(s.sessions_dir) if s.image_input else None,
                image_detail = s.image_detail,
            )
        case "chat":
            adapter = OpenAIChatProvider(
                api_key=api_key,
                base_url=s.base_url,
                include_usage=s.openai_include_usage,
                max_tokens_param=s.openai_max_tokens_param,
                send_cache_key=s.openai_send_cache_key,
                timeout=s.request_timeout_secs,
                reasoning_effort=s.openai_reasoning_effort,
            )
    policy = RetryPolicy(
        max_attempts=s.retry_max_attempts, base_delay=s.retry_base_delay, max_delay=s.retry_max_delay,
    )
    return RetryingProvider(IdleTimeoutProvider(adapter, idle_seconds=s.idle_secs), policy)

def build_tools(s: Settings, asker: Asker | None = None) -> tuple[ToolSpec, ...]:
    workspace = Workspace(s.workspace_dir, blocked=s.blocked_files, skipped=s.skipped_names)
    limits = ReadFileLimits(
        max_lines=s.read_file_max_lines,
        max_line_chars=s.read_file_max_line_chars,
        max_chars=s.read_file_max_chars,
    )
    edit_limits = EditFileLimits(
        max_bytes=s.edit_file_max_bytes,
        diff_context_lines=s.edit_file_diff_context_lines,
        max_edits=s.edit_file_max_edits,
    )

    write_limits = WriteFileLimits(
        max_bytes=s.write_file_max_bytes,
        diff_context_lines=s.write_file_diff_context_lines,
    )

    versions = FileVersions()  # shared: edit_file refuses a file that changed since read_file saw it

    tools = [
        list_dir_tool(workspace, max_entries=s.list_dir_max_entries),
        read_file_tool(workspace, versions, limits),
        edit_file_tool(workspace, versions, edit_limits),
        write_file_tool(workspace, versions, write_limits),
    ]

    if s.image_input and s.openai_api == "responses":  # the chat API cannot return a picture from a tool
        image_limits = ImageLimits(
            max_file_bytes = s.image_max_file_bytes,
            max_file_pixels = s.image_max_file_pixels,
            max_side = s.image_max_side,
            max_patches = s.image_max_patches,
            patch_size = s.image_patch_size,
            tokens_per_patch = s.image_tokens_per_patch,
            max_bytes = s.image_max_bytes,
        )
        tools.append(view_image_tool(workspace, FileImageStore(s.sessions_dir), image_limits))

    if s.todo_enabled:
        tools.append(todo_tool(TodoLimits(max_items=s.todo_max_items, max_item_chars=s.todo_max_item_chars)))
    if s.ask_user_enabled and asker is not None:  # no asker: nobody can answer, e.g. a script
        ask_limits = AskUserLimits(
            max_questions=s.ask_user_max_questions,
            max_options=s.ask_user_max_options,
            timeout_secs=s.ask_user_timeout_secs,
        )
        tools.append(ask_user_tool(asker, ask_limits))


    tools += load_plugin_tools(s.plugins, PluginContext(workspace, versions, s.plugin_options))

    rg = find_ripgrep(
        s.grep_command,
        vendor_dir=s.vendor_dir,
        auto_install=s.grep_auto_install,
        timeout_secs=s.grep_install_timeout_secs,
    )
    if rg is None:
        logger.warning("grep is off: ripgrep (%s) was not found. See the README to install it.", s.grep_command)
    else:
        grep_limits = GrepLimits(
            max_matches=s.grep_max_matches,
            max_line_chars=s.grep_max_line_chars,
            max_file_bytes=s.grep_max_file_bytes,
            max_output_chars=s.tool_max_output_chars,
            timeout_secs=s.grep_timeout_secs,
        )
        tools.append(grep_tool(workspace, grep_limits, command=rg))

    skills = build_skills(s)
    if skills:
        tools.append(skill_tool(skills, max_chars=s.skill_max_chars))

    return tuple(tools)

def build_skills(s: Settings) -> list[Skill]:
    """Found once per session: skills added later appear in the next session."""
    if not s.skills_enabled:
        return []
    workspace = s.workspace_dir.expanduser().resolve()
    roots = [  # priority order: the project's skill wins over the user's on a shared name
        SkillRoot(path=workspace / s.project_skills_dir, source="project"),
        SkillRoot(path=s.user_skills_dir.expanduser(), source="user"),
    ]
    skills = discover_skills(roots, max_chars=s.skill_max_chars)
    logger.info("skills: %s", ", ".join(skill.name for skill in skills) or "none")
    return skills


def build_system_prompt(s: Settings, agent: Agent | None = None) -> str:
    """Built once per session. A resumed session keeps the prompt it started with."""
    base = load_base_prompt(s.base_system_prompt_file)
    if agent is not None:
        base = f'{load_base_prompt(s.agent_prompt_file)}\n\n<agent name="{agent.name}">\n{agent.instructions}\n</agent>'
    workspace = s.workspace_dir.expanduser().resolve()
    project_files = find_project_files(
        workspace,
        names=s.project_instruction_files,
        max_chars=s.project_instructions_max_chars,
    )
    return render_system_prompt(
        base,
        workspace=workspace,
        today=date.today(),
        project_files=project_files,
    )

def build_gate(s: Settings, approver: Approver) -> PermissionGate:
    """One per session. Its agents share it: the same mode, the same rules, one question at a time."""
    workspace = s.workspace_dir.expanduser().resolve()
    store = JsonRuleStore(s.permissions_dir.expanduser(), workspace=workspace)
    return PermissionGate(s.permission_mode, approver=approver, store=store)

def guarded(s: Settings, tools: Sequence[ToolSpec], gate: PermissionGate, *, agent: str | None = None) -> tuple[ToolSpec, ...]:
    """The only tools a session gets: each one passes the permission gate before it runs."""
    marked = [
        tool.model_copy(update={"needs_approval": True}) if tool.name in s.always_ask_tools else tool
        for tool in tools
    ]
    return guard_tools(marked, gate, agent=agent)

def check_always_ask(s: Settings, tools: Sequence[ToolSpec]) -> None:
    unknown = set(s.always_ask_tools) - {tool.name for tool in tools}
    if unknown:
        raise HarnessError(f"HARNESS_ALWAYS_ASK_TOOLS names unknown tools: {', '.join(sorted(unknown))}")

def build_prices(s: Settings) -> Prices | None:
    if s.price_input_per_mtok is None and s.price_output_per_mtok is None:
        return None
    if s.price_input_per_mtok is None or s.price_output_per_mtok is None:
        raise HarnessError("set both HARNESS_PRICE_INPUT_PER_MTOK and HARNESS_PRICE_OUTPUT_PER_MTOK, or neither")
    return Prices(input=s.price_input_per_mtok, output=s.price_output_per_mtok, cache_read=s.price_cache_read_per_mtok)


def build_limits(s: Settings) -> list[SessionLimit]:
    if s.limit_max_cost_usd is not None and build_prices(s) is None:
        raise HarnessError("HARNESS_LIMIT_MAX_COST_USD needs HARNESS_PRICE_INPUT_PER_MTOK and HARNESS_PRICE_OUTPUT_PER_MTOK")
    return standard_limits(
        turns=s.limit_max_turns,
        tool_calls=s.limit_max_tool_calls,
        tokens=s.limit_max_tokens,
        cost_usd=s.limit_max_cost_usd,
        minutes=s.limit_max_minutes,
        warn_ratio=s.limit_warn_ratio,
    )

def with_model_info(s: Settings, catalog: ModelCatalog) -> Settings:
    """Fill in what the model list knows. A value set in the settings or in .env always wins."""
    info = catalog.get(s.model) if s.model else None
    if info is None:
        if s.model and s.engine == "loop":
            logger.warning("model %r is not in %s; the window, output and prices come from the settings",
                           s.model, catalog.source)
        return s
    update: dict[str, object] = {"max_tokens": min(s.max_tokens, info.max_output_tokens)}
    if "prune_ctx_win_tokens" not in s.model_fields_set:
        update["prune_ctx_win_tokens"] = info.context_window
    if "image_input" not in s.model_fields_set:
        update["image_input"] = info.supports_images

    prices_set = {"price_input_per_mtok", "price_output_per_mtok"} & s.model_fields_set
    if info.price_input is not None and not prices_set:
        update |= {
            "price_input_per_mtok": info.price_input,
            "price_output_per_mtok": info.price_output,
            "price_cache_read_per_mtok": info.price_cache_read,
        }
    logger.info("model %s: window %s tokens, output %s tokens", s.model,
                update.get("prune_ctx_win_tokens", s.prune_ctx_win_tokens), update["max_tokens"])
    return s.model_copy(update=update)

def tools_for_agent(s: Settings, agent: Agent) -> tuple[ToolSpec, ...]:
    """New for every task: an agent must have read a file itself before it can edit it."""
    # The main session has already tried to install ripgrep.
    tools = build_tools(s.model_copy(update={"grep_auto_install": False}))
    return pick_tools(agent, [tool for tool in tools if tool.name not in _NOT_FOR_AGENTS])

def settings_for_agent(s: Settings, agent: Agent, catalog: ModelCatalog) -> Settings:
    """The main agent's settings, with the agent's own model. Its window and prices come from the model list."""
    # An agent has one turn per task, or two: the turn limit is for the user's prompts.
    update: dict[str, object] = {"limit_max_turns": None}
    if agent.reasoning_effort is not None:
        # TODO later i have to remember to add anthropic's as well.
        update["openai_reasoning_effort"] = agent.reasoning_effort
    if agent.model is not None and agent.model != s.model:
        info = catalog.get(agent.model)
        if info is None:
            raise AgentFileError(f"model {agent.model!r} is not in {catalog.source}")
        # The main agent's summary size may not fit a smaller model.
        room = info.context_window - int(info.context_window * s.compaction_trigger_ratio)
        update |= {
            "model": agent.model,
            "max_tokens": min(s.max_tokens, info.max_output_tokens),
            "prune_ctx_win_tokens": info.context_window,
            "compaction_max_tokens": min(s.compaction_max_tokens, info.max_output_tokens, room),
            "price_input_per_mtok": info.price_input,
            "price_output_per_mtok": info.price_output,
            "price_cache_read_per_mtok": info.price_cache_read,
            "image_input": info.supports_images,
        }
    return s.model_copy(update=update)

def build_agent_tool(
    s: Settings,
    catalog: ModelCatalog,
    *,
    user_id: str,
    gate: PermissionGate,
    store: ConversationStore,
    event_log: EventLog,
    meta_store: SessionMetaStore,
    sink: EventSink,
    on_event: OnAgentEvent | None = None,
) -> ToolSpec | None:
    """The tool that runs agents, or None when there are none."""
    if not s.agents_enabled:
        return None
    workspace = s.workspace_dir.expanduser().resolve()
    folders = [workspace / s.project_agents_dir, s.user_agents_dir.expanduser()]

    agents: list[Agent] = [] # list of all agents
    writers: set[str] = set() # set of tools that writes
    settings: dict[str, Settings] = {}  # by agent: its model decides which tools it can use

    sessions: dict[str, partial[Session]] = {}  # by agent: everything that is the same for each of its tasks
    for agent in discover_agents(folders, max_chars=s.agent_max_chars):
        try:  # what is wrong with an agent shows up here, at the start, and not in the middle of a task
            own = settings_for_agent(s, agent, catalog)
            settings[agent.name] = own
            projector, pruner = build_context_reduction(own)
            sessions[agent.name] = partial(
                Session,
                user_id=user_id,
                engine=build_engine(own, projector),
                store=store,
                sink=sink,
                max_input_chars=own.max_input_chars,
                pruner=pruner,
                event_log=event_log,
                meta_store=meta_store,
                chars_per_token=own.chars_per_token,
                system_prompt=build_system_prompt(own, agent),
                limits=build_limits(own),
                prices=build_prices(own),
            )
            if any(not tool.read_only for tool in tools_for_agent(own, agent)):
                writers.add(agent.name)
        except HarnessError as exc:
            logger.warning("skipped agent %r: %s", agent.name, exc)
            continue
        agents.append(agent)
    logger.info("agents: %s", ", ".join(agent.name for agent in agents) or "none")
    if not agents:
        return None

    def make_session(agent: Agent, session_id: str, max_steps: int) -> Session:
        tools = guarded(s, tools_for_agent(settings[agent.name], agent), gate, agent=agent.name)
        return sessions[agent.name](session_id, tools=tools, max_steps=max_steps)

    runner = AgentRunner(
        make_session, max_steps=s.agent_max_steps, max_parallel=s.agents_max_parallel, writers=writers, on_event=on_event,
    )
    return agent_tool(agents, runner, max_answer_chars=s.agent_max_answer_chars)

def build_session(session_id: str,
                  settings: Settings,
                  *, user_id: str,
                  approver: Approver,
                  asker: Asker | None = None,
                  on_agent_event: OnAgentEvent | None = None,) -> Session:

    catalog = load_catalog(settings.models_file)
    settings = with_model_info(settings, catalog)

    store = JsonlConversationStore(
        settings.sessions_dir,
        durable=settings.store_durable,
        max_bytes=settings.store_max_bytes,
        max_items=settings.store_max_items,
    )


    event_log = JsonlEventLog(settings.sessions_dir, durable=settings.store_durable)

    projector, pruner = build_context_reduction(settings)

    meta_store = JsonSessionMetaStore(settings.sessions_dir)

    sink = build_sink(settings)
    # sink = FanOutSink(telemetry_a, telemetry_b) # one needed!

    # gating tools for permissions
    gate = build_gate(settings, approver)
    tools = list(build_tools(settings, asker))
    run_agent = build_agent_tool(
        settings, catalog, user_id=user_id, gate=gate, store=store, event_log=event_log, meta_store=meta_store,
        sink=sink, on_event=on_agent_event,)

    if run_agent is not None:
        tools.append(run_agent)
    check_always_ask(settings, tools)


    return Session(
        session_id,
        user_id=user_id,
        engine=build_engine(settings, projector),
        store=store,
        sink=sink,
        max_steps=settings.max_steps,
        max_input_chars=settings.max_input_chars,
        pruner=pruner,
        event_log=event_log,
        meta_store=meta_store,
        tools=guarded(settings, tools, gate),
        chars_per_token=settings.chars_per_token,
        system_prompt=build_system_prompt(settings),
        limits=build_limits(settings),
        prices=build_prices(settings),
    )