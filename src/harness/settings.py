from pathlib import Path
from typing import Literal

from pydantic import Field, JsonValue, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from harness.core import PermissionMode, ReasoningEffort


class Settings(BaseSettings):
    """All configuration the harness reads from the environment. Read once, in bootstrap."""

    model_config = SettingsConfigDict(
        env_prefix="HARNESS_",      # HARNESS_ENGINE, HARNESS_API_KEY, ...
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",             # other variables in .env are not our concern
    )

    engine: Literal["fake", "loop", "langgraph", "echo"] = "loop"
    model: str | None = None
    # Context window, output limit and prices per model. A value you set here or in .env wins over the list.
    models_file: Path = Path.home() / "harness" / "models.toml"

    api_key: SecretStr | None = None

    user_id: str = Field(default="local", pattern=r"^[A-Za-z0-9_-]{1,200}$")

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


    #--- echo engine ---
    echo_eng_delay: float = 0.05
    echo_eng_chunk_size: int = Field(default=2, ge=1)
    #--- loop engine ---
    max_tokens:int = Field(default=16_000, ge=1)

    #--- session ---
    max_steps: int = Field(default=500, ge=1)
    max_input_chars: int | None = Field(default=100_000, ge=1)

    #--- session limits: None means no limit; each warns once at limit_warn_ratio, then stops the session ---
    limit_max_turns: int | None = Field(default=None, ge=1)
    limit_max_tool_calls: int | None = Field(default=None, ge=1)
    limit_max_tokens: int | None = Field(default=None, ge=1)  # input + output of all model calls, summaries included
    limit_max_cost_usd: float | None = Field(default=None, gt=0)  # needs price_input_per_mtok and price_output_per_mtok
    limit_max_minutes: float | None = Field(default=None, gt=0)  # since the session's first turn
    limit_warn_ratio: float = Field(default=0.8, gt=0, lt=1)

    #--- prices in USD per million tokens, for the session's cost ---
    price_input_per_mtok: float | None = Field(default=None, ge=0)
    price_output_per_mtok: float | None = Field(default=None, ge=0)
    price_cache_read_per_mtok: float | None = Field(default=None, ge=0)  # None: the same as input

    #--- store ---
    sessions_dir: Path = Path.home() / "harness" / "sessions"
    store_durable: bool = False
    store_max_bytes:int = Field(default=128 * 1024 * 1024, ge=1)
    store_max_items: int | None = None

    #--- prun policy ---
    prune_ctx_win_tokens:int = Field(default=200_000, ge=1)
    prune_trigger_ratio: float  = Field(default=0.5, gt=0, le=1)
    prune_keep_last_turns: int = Field(default=3, ge=0)
    prune_hard_clear_after_turns: int = Field(default=10, ge=1)
    prune_soft_trim_threshold: int = Field(default=4_000, ge=1)
    prune_soft_trim_head: int = Field(default=1_500, ge=0)
    prune_soft_trim_tail: int = Field(default=1_500, ge=0)

    # --- context reduction ---
    prune_projector: Literal["none", "age", "tool_uses", "server_tool_uses"] = "none"
    prune_retainer: Literal["none", "age", "hysteresis"] = "none"
    chars_per_token: int = Field(default=4, ge=1)

    # tool-use clearing (client-side "tool_uses" or Anthropic "server_tool_uses")
    clear_trigger_type: Literal["input_tokens", "tool_uses"] = "input_tokens"
    clear_trigger_value: int = Field(default=100_000, ge=1)
    clear_keep_tool_uses: int = Field(default=3, ge=0)
    clear_at_least_tokens: int | None = Field(default=None, ge=1)
    #It's the list of tool names whose results are never cleared, by any of the clearing strategies.
    # Use it for tools whose output stays relevant for the whole session, e.g. a to do / plan tool or a project-memory tool
    clear_exclude_tools: tuple[str, ...] = ()
    clear_tool_inputs: bool = False

    # hysteresis
    hysteresis_high: float = Field(default=0.5, gt=0, le=1)
    hysteresis_low: float = Field(default=0.3, gt=0, lt=1)


    #--- llm provider ---
    provider: Literal["openai", "anthropic", "custom", "qwen", "llama"] = "openai"
    base_url: str | None = None
    request_timeout_secs: float = Field(default=600.0, gt=0)
    idle_secs: float = Field(default=160.0, gt=0)  # replaces the current line
    retry_max_attempts: int = Field(default=4, ge=1)
    retry_base_delay: float = Field(default=1.0, gt=0)
    retry_max_delay: float = Field(default=30.0, gt=0)

    #--- for openai ---
    openai_include_usage: bool = True
    openai_max_tokens_param: Literal["max_completion_tokens", "max_tokens"] = "max_completion_tokens"
    openai_send_cache_key: bool = True
    openai_api: Literal["chat", "responses"] = "chat"  # "responses": reasoning + tools; "chat": local servers
    openai_reasoning_effort: ReasoningEffort | None = None

    # --- monitoring ---
    langfuse_enabled: bool = False
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_base_url: str = "https://cloud.langfuse.com"
    langfuse_environment: str = "development"
    langfuse_capture_content: bool = False  # True sends prompts, answers and tool results to Langfuse

    # --- for workspace ---
    # workspace_dir: Path = Path()  # the folder you start the harness in
    # workspace_dir: Path = Path("~/revit-agent")  # the folder you start the harness in
    workspace_dir: Path = Path("~/revit-agent-test")  # the folder you start the harness in
    blocked_files: tuple[str, ...] = ()
    skipped_names: tuple[str, ...] = (
        ".git", ".idea", ".venv", "venv", "node_modules", "__pycache__", ".DS_Store",
        ".mypy_cache", ".pytest_cache", ".ruff_cache", ".import_linter_cache",
    )

    # --- approvals ---
    permission_mode: PermissionMode = PermissionMode.DEFAULT  # read_only, default or accept_edits
    always_ask_tools: tuple[str, ...] = ()  # tools that ask even if they only read, e.g. ["read_file"]
    permissions_dir: Path = Path.home() / "harness" / "permissions"  # "always allow" answers, one file per workspace
    approval_max_chars: int = Field(default=4_000, ge=200)  # of a call's arguments shown in the question

    # --- tools ---
    tool_max_output_chars: int = Field(default=40_000, ge=1)  # about 10k tokens

    # --- write_file ---
    write_file_max_bytes: int = Field(default=1_000_000, ge=1)  # of the new content and of a file it replaces
    write_file_diff_context_lines: int = Field(default=3, ge=0)  # unchanged lines around each change, in the question

    # --- edit_file ---
    edit_file_max_bytes: int = Field(default=1_000_000, ge=1)  # a larger file is refused
    edit_file_diff_context_lines: int = Field(default=3, ge=0)  # unchanged lines around the change, in the question
    edit_file_max_edits: int = Field(default=20, ge=1)  # changes in one call; all are made, or none

    # --- read_file ---
    read_file_max_lines: int = Field(default=1_000, ge=1)
    read_file_max_line_chars: int = Field(default=2_000, ge=1)
    read_file_max_chars: int = Field(default=80_000, ge=1)  # about 20k tokens

  # --- pictures: view_image and what the model sees ---
    image_input: bool = False  # the model can see pictures; if not set, the model list decides (supports_images)
    image_max_file_bytes: int = Field(default=100_000_000, ge=1)  # of the file in the workspace
    image_max_file_pixels: int = Field(default=200_000_000, ge=1)  # a scanned A0 sheet at 300 dpi has 139 million
    image_max_side: int = Field(default=2_048, ge=64)  # pixels of the picture the model gets
    image_max_patches: int = Field(default=2_500, ge=1)  # what detail "high" allows; about 3k tokens
    image_patch_size: int = Field(default=32, ge=1)
    image_tokens_per_patch: float = Field(default=1.2, gt=0)  # only for our estimate of the context size
    image_max_bytes: int = Field(default=1_500_000, ge=10_000)  # of the picture the model gets
    image_detail: Literal["auto", "low", "high", "original"] = "high"
    image_max_in_context: int = Field(default=100, ge=2)  # with more, the oldest are replaced by a note ...
    image_keep_in_context: int = Field(default=50, ge=1)  # ... until about this many are left

    # --- list_dir ---
    list_dir_max_entries: int = Field(default=300, ge=1)


    # --- grep (ripgrep) ---
    grep_command: str = "rg"  # a name on PATH, or a full path to rg / rg.exe
    grep_max_matches: int = Field(default=200, ge=1)
    grep_max_line_chars: int = Field(default=500, ge=1)
    grep_max_file_bytes: int = Field(default=5_000_000, ge=1)
    grep_timeout_secs: float = Field(default=60.0, gt=0)
    grep_auto_install: bool = True  # download the official release once if rg is missing
    grep_install_timeout_secs: float = Field(default=30.0, gt=0)
    vendor_dir: Path = Path.home() / "harness" / "vendor" # in case of downloading the official release

    # --- todo_write ---
    todo_enabled: bool = True
    todo_max_items: int = Field(default=20, ge=1)
    todo_max_item_chars: int = Field(default=200, ge=1)

    # --- ask_user ---
    ask_user_enabled: bool = True  # only where a person can answer, e.g. the terminal chat
    ask_user_max_questions: int = Field(default=4, ge=1)  # per call
    ask_user_max_options: int = Field(default=6, ge=2)  # per question
    ask_user_timeout_secs: float | None = Field(default=1_800, gt=0)  # then the agent goes on; None: wait forever

    # --- plugins ---
    # Modules that add tools, e.g. a private folder that git ignores. Set them in .env, never as a default here,
    # so a copy of the project without those files still starts.
    plugins: tuple[str, ...] = ()  # e.g. ["harness.tools.my_private"]
    plugin_options: dict[str, JsonValue] = {}  # handed to every plugin, which checks what it needs

    # --- compaction: summarize the older messages when the context is nearly full ---
    compaction_enabled: bool = True
    compaction_trigger_ratio: float = Field(default=0.25, gt=0, lt=1)  # of prune_ctx_win_tokens, the model's window
    compaction_keep_tokens: int = Field(default=20_000, ge=0)  # the newest messages stay word for word
    compaction_max_tokens: int = Field(default=16_000, ge=1)  # for the summary, including the model's reasoning
    compaction_min_summary_chars: int = Field(default=200, ge=1)  # a shorter summary counts as a failure
    compaction_max_attempts: int = Field(default=3, ge=1)  # when even the summary request is too long
    compaction_prompt_file: str = "compaction.md"


    # --- system prompt ---
    base_system_prompt_file: str = "base_system.md"
    project_instruction_files: tuple[str, ...] = ("AGENTS.md",)  # read from the git(if any) root down to the workspace
    project_instructions_max_chars: int = Field(default=20_000, ge=1)  # all files together; about 5k tokens



    # --- skills ---
    skills_enabled: bool = True
    project_skills_dir: Path = Path(".harness") / "skills"  # relative to the workspace; wins over the user's
    user_skills_dir: Path = Path.home() / "harness" / "skills"
    skill_max_chars: int = Field(default=30_000, ge=1)  # one SKILL.md; a larger skill is skipped with a warning

    # --- agents: files that describe helpers the main agent can give a task to ---
    agents_enabled: bool = True
    project_agents_dir: Path = Path(".harness") / "agents"  # relative to the workspace; wins over the user's
    user_agents_dir: Path = Path.home() / "harness" / "agents"
    agent_prompt_file: str = "agent.md"  # the rules every agent gets, in harness/prompts
    agent_max_chars: int = Field(default=20_000, ge=1)  # one agent file; a larger one is skipped with a warning
    agent_max_steps: int = Field(default=40, ge=1)  # model calls per task; an agent file can set its own
    agent_max_answer_chars: int = Field(default=20_000, ge=1)  # of the answer the main agent gets
    agents_max_parallel: int = Field(default=4, ge=1)  # agents at work at the same time