
from pydantic import BaseModel, ConfigDict


class HarnessModel(BaseModel):
    """Base class for harness models."""

    # avoid misspell for properties via extra and frozen for immutability
    model_config = ConfigDict(frozen=True, extra="forbid")
