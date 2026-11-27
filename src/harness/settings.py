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

    #--- session ---
    max_steps: int = Field(default=50, ge=1)
    max_input_chars: int | None = Field(default=100_000, ge=1)


    #--- store ---
    sessions_dir: Path = Path.home() / "harness" / "sessions"
    store_durable: bool = False
    store_max_bytes:int = Field(default=128 * 1024 * 1024, ge=1)
    store_max_items: int | None = None


