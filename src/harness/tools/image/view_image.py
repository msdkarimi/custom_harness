import asyncio
from typing import Final

from pydantic import Field, field_validator

from harness.core import (
    HarnessModel,
    ImagePart,
    ImageStore,
    ToolCallContext,
    ToolResult,
    ToolSpec,
    define_tool,
)
from harness.tools.file.workspace import Workspace, WorkspaceError
from harness.tools.image.render import (
    WHOLE,
    Area,
    ImageLimits,
    Picture,
    render,
    token_estimate,
)

_DESCRIPTION: Final = """Look at a picture or at one page of a PDF from the workspace (PDF, PNG, JPEG, WEBP, GIF, TIFF, BMP).
Look at the whole page first. Small text and thin lines are often not readable then: call the tool again with `area` \
to see one part larger."""

_SMALLEST_AREA: Final = 0.01  # of the page, in each direction


class ViewImageArgs(HarnessModel):
    path: str = Field(min_length=1, description="File path, relative to the workspace root")
    page: int = Field(default=1, ge=1, description="Page of a PDF or of a TIFF scan; the first page is 1")
    area: list[float] | None = Field(
        default=None,
        min_length=4,
        max_length=4,
        description="Part of the page to see larger: [left, top, right, bottom], each from 0 to 1, measured from the "
        "top left corner of the whole page. [0.5, 0, 1, 0.5] is the top right quarter. Omit for the whole page",
    )

    @field_validator("area")
    @classmethod
    def _inside_the_page(cls, area: list[float] | None) -> list[float] | None:
        if area is None:
            return None
        left, top, right, bottom = area
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError("needs 0 <= left < right <= 1 and 0 <= top < bottom <= 1")
        if right - left < _SMALLEST_AREA or bottom - top < _SMALLEST_AREA:
            raise ValueError(f"is too small: at least {_SMALLEST_AREA} wide and high")
        return area


def view_image_tool(workspace: Workspace, store: ImageStore, limits: ImageLimits) -> ToolSpec:

    async def handler(args: ViewImageArgs, ctx: ToolCallContext) -> ToolResult:
        path = workspace.resolve(args.path)
        if not path.is_file():
            raise WorkspaceError(f"file not found: {args.path!r}")
        area = _area(args)
        picture = await asyncio.to_thread(render, path, page=args.page, area=area, limits=limits)
        part = ImagePart(
            file=await store.save(ctx.session_id, picture.data, picture.media_type),
            media_type=picture.media_type,
            width=picture.width,
            height=picture.height,
            tokens=token_estimate(picture.width, picture.height, limits),
        )
        return ToolResult(content=_caption(workspace.display(path), args.page, area, picture), images=(part,))

    return define_tool(
        name="view_image",
        description=_DESCRIPTION,
        args=ViewImageArgs,
        handler=handler,
        read_only=True,
        concurrency_safe=True,
        subject=lambda args: args.path,
    )


def _area(args: ViewImageArgs) -> Area:
    if args.area is None:
        return WHOLE
    left, top, right, bottom = args.area
    return left, top, right, bottom


def _caption(name: str, page: int, area: Area, picture: Picture) -> str:
    """It stays in the history when the picture itself is gone, so it says what the picture showed."""
    shown = "the whole page" if area == WHOLE else f"area [{', '.join(f'{v:g}' for v in area)}]"
    detail = (
        "A smaller area shows more detail."
        if picture.sharper
        else "This is the full resolution: a smaller area does not show more detail."
    )
    return f"{name}, page {page} of {picture.pages}, {shown}: {picture.width} x {picture.height} pixels. {detail}"
