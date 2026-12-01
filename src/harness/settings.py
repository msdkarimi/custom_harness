from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration the harness reads from the environment. Read once, in bootstrap."""

    model_config = SettingsConfigDict(
        env_prefix="HARNESS_",      # HARNESS_ENGINE, HARNESS_API_KEY, ...
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",             # other variables in .env are not our concern
    )

    engine: Literal["fake", "loop", "langgraph", "echo"] = "echo"
    model: str | None = None
    api_key: SecretStr | None = None




    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


    #--- echo engine ---
    echo_eng_delay: float = 0.05
    echo_eng_chunk_size: int = Field(default=2, ge=1)
    #--- loop engine ---
    max_tokens:int = Field(default=4096, ge=1)

    #--- session ---
    max_steps: int = Field(default=50, ge=1)
    max_input_chars: int | None = Field(default=100_000, ge=1)


    #--- store ---
    sessions_dir: Path = Path.home() / "harness" / "sessions"
    store_durable: bool = False
    store_max_bytes:int = Field(default=128 * 1024 * 1024, ge=1)
    store_max_items: int | None = None

    #--- prun policy ---
    prune_enabled: bool = False
    prune_ctx_win_tokens:int = Field(default=200_000, ge=1)
    prune_trigger_ratio: float  = Field(default=0.5, gt=0, le=1)
    prune_chars_per_token: int  = Field(default=4, ge=1)
    prune_keep_last_turns: int = Field(default=3, ge=0)
    prune_hard_clear_after_turns: int = Field(default=10, ge=1)
    prune_soft_trim_threshold: int = Field(default=4_000, ge=1)
    prune_soft_trim_head: int = Field(default=1_500, ge=0)
    prune_soft_trim_tail: int = Field(default=1_500, ge=0)




