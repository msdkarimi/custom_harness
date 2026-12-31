import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Self

from pydantic import Field, ValidationError, model_validator

from harness.core import HarnessError, HarnessModel


class ModelInfo(HarnessModel):

    context_window: int = Field(ge=1)  # tokens the model can see at once, prompt and output together
    max_output_tokens: int = Field(ge=1)  # the most it can write in one answer, reasoning included
    price_input: float | None = Field(default=None, ge=0)  # USD per million tokens
    price_output: float | None = Field(default=None, ge=0)
    price_cache_read: float | None = Field(default=None, ge=0)  # None: the same as price_input
    supports_images: bool = False  # the model can see pictures

    @model_validator(mode="after")
    def _both_prices_or_none(self) -> Self:
        if (self.price_input is None) != (self.price_output is None):
            raise ValueError("set both price_input and price_output, or neither")
        return self


class ModelCatalog:

    def __init__(self, models: Mapping[str, ModelInfo], *, source: str = "") -> None:
        self._models = dict(models)
        self.source = source

    def get(self, name: str) -> ModelInfo | None:
        return self._models.get(name)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._models))


def load_catalog(path: Path) -> ModelCatalog:
    """The models in ``path``. A missing file is an empty list: the settings alone are used then."""
    path = path.expanduser()
    if not path.is_file():
        return ModelCatalog({}, source=str(path))
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise HarnessError(f"{path}: cannot read the model list: {exc}") from exc

    table = data.get("models", {})
    if not isinstance(table, dict):
        raise HarnessError(f"{path}: [models] must be a table of models")
    models: dict[str, ModelInfo] = {}
    for name, entry in table.items():
        try:
            models[name] = ModelInfo.model_validate(entry)
        except ValidationError as exc:
            problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'entry'}: {e['msg']}" for e in exc.errors())
            raise HarnessError(f"{path}: model {name!r}: {problems}") from None
    return ModelCatalog(models, source=str(path))