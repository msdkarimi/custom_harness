import logging
import sys
from datetime import date

from langfuse import Langfuse, is_langfuse_span

from harness.context import (
    AgeProjector,
    AgePruner,
    CompactionLimits,
    HysteresisPruner,
    ServerToolUseClearing,
    SummaryCompactor,
    ToolUseClearProjector,
)
from harness.core import (
    Approver,
    Asker,
    Compactor,
    Engine,
    EventSink,
    HarnessError,
    HistoryPruner,
    ModelProvider,
    NoProjection,
    NoPruner,
    PruningPolicy,
    RequestProjector,
    SessionLimit,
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
    AskUserLimits,
    EditFileLimits,
    FileVersions,
    GrepLimits,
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
    write_file_tool,
)

logger = logging.getLogger(__name__)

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

def build_system_prompt(s: Settings) -> str:
    """Built once per session. A resumed session keeps the prompt it started with."""
    workspace = s.workspace_dir.expanduser().resolve()
    project_files = find_project_files(
        workspace,
        names=s.project_instruction_files,
        max_chars=s.project_instructions_max_chars,
    )
    return render_system_prompt(
        load_base_prompt(s.base_system_prompt_file),
        workspace=workspace,
        today=date.today(),
        project_files=project_files,
    )

def build_guarded_tools(s: Settings, approver: Approver, asker: Asker | None = None) -> tuple[ToolSpec, ...]:
    """The only tools a session gets: each one passes the permission gate before it runs."""
    tools = build_tools(s, asker)
    unknown = set(s.always_ask_tools) - {tool.name for tool in tools}
    if unknown:
        raise HarnessError(f"HARNESS_ALWAYS_ASK_TOOLS names unknown tools: {', '.join(sorted(unknown))}")
    tools = tuple(
        tool.model_copy(update={"needs_approval": True}) if tool.name in s.always_ask_tools else tool
        for tool in tools
    )
    workspace = s.workspace_dir.expanduser().resolve()
    store = JsonRuleStore(s.permissions_dir.expanduser(), workspace=workspace)
    return guard_tools(tools, PermissionGate(s.permission_mode, approver=approver, store=store))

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

def build_session(session_id: str,
                  settings: Settings,
                  *, user_id: str,
                  approver: Approver,
                  asker: Asker | None = None) -> Session:

    settings = with_model_info(settings, load_catalog(settings.models_file))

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
        tools=build_guarded_tools(settings, approver=approver, asker=asker),
        chars_per_token=settings.chars_per_token,
        system_prompt=build_system_prompt(settings),
        limits=build_limits(settings),
        prices=build_prices(settings),
    )