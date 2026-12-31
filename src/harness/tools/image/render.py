import io
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pypdfium2 as pdfium  # type: ignore[import-untyped]
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import Field

from harness.core import HarnessError, HarnessModel, ImageType

Image.MAX_IMAGE_PIXELS = None  # Pillow's own limit is below a scanned A0 sheet; _open_picture checks ours

_FORMATS: Final = ("PNG", "JPEG", "WEBP", "GIF", "TIFF", "BMP")
_JPEG_QUALITIES: Final = (88, 75, 60, 45)
_PDF_LOCK: Final = threading.Lock()  # PDFium may only be used by one thread at a time

type Area = tuple[float, float, float, float]  # left, top, right, bottom, each from 0 to 1
WHOLE: Final[Area] = (0.0, 0.0, 1.0, 1.0)


class ImageError(HarnessError):
    """The picture cannot be shown. The message is written for the model."""


class ImageLimits(HarnessModel):
    max_file_bytes: int = Field(ge=1)  # of the file in the workspace
    max_file_pixels: int = Field(ge=1)  # a larger picture is refused before it fills the memory
    max_side: int = Field(ge=64)  # pixels of the picture the model gets
    max_patches: int = Field(ge=1)  # the model sees squares of patch_size pixels, and pays for each one
    patch_size: int = Field(ge=1)
    tokens_per_patch: float = Field(gt=0)
    max_bytes: int = Field(ge=10_000)  # of the picture the model gets


@dataclass(frozen=True)
class Picture:
    data: bytes
    media_type: ImageType
    width: int
    height: int
    pages: int
    sharper: bool  # a smaller area would show more detail


def render(path: Path, *, page: int, area: Area, limits: ImageLimits) -> Picture:
    """Blocks: call it in a thread."""
    size = path.stat().st_size
    if size > limits.max_file_bytes:
        raise ImageError(f"the file is too large: {size} bytes, the limit is {limits.max_file_bytes}")
    with path.open("rb") as file:
        is_pdf = b"%PDF-" in file.read(1024)
    if is_pdf:
        with _PDF_LOCK:
            image, pages = _draw_pdf(path, page, area, limits)
        sharper = True  # its lines and letters are drawn again for every area; a scan inside it has a limit
    else:
        image, pages, sharper = _open_picture(path, page, area, limits)
    data, media_type = _encode(image, limits.max_bytes)
    return Picture(data, media_type, image.width, image.height, pages, sharper)


def token_estimate(width: int, height: int, limits: ImageLimits) -> int:
    return math.ceil(_patches(width, height, limits.patch_size) * limits.tokens_per_patch)


def _patches(width: int, height: int, size: int) -> int:
    return math.ceil(width / size) * math.ceil(height / size)


def _scale(width: float, height: float, limits: ImageLimits) -> float:
    """The largest scale at which the picture still fits both limits."""
    scale = min(
        limits.max_side / max(width, height),
        math.sqrt(limits.max_patches * limits.patch_size**2 / (width * height)),
    )
    # A square that is only partly covered counts as a whole one, so the first guess can be a little too large.
    while _patches(*_pixels(width, height, scale), limits.patch_size) > limits.max_patches:
        scale *= 0.995
    return scale


def _pixels(width: float, height: float, scale: float) -> tuple[int, int]:
    return max(1, round(width * scale)), max(1, round(height * scale))


def _check_page(page: int, pages: int) -> None:
    if page > pages:
        raise ImageError(f"there is no page {page}: the file has {pages} page{'s' if pages != 1 else ''}")


def _draw_pdf(path: Path, number: int, area: Area, limits: ImageLimits) -> tuple[Image.Image, int]:
    try:
        document = pdfium.PdfDocument(path)
    except pdfium.PdfiumError as exc:
        raise ImageError(f"cannot open the PDF (damaged, or it needs a password): {exc}") from exc
    try:
        pages = len(document)
        _check_page(number, pages)
        page = document[number - 1]
        width, height = page.get_size()
        left, top, right, bottom = area
        scale = _scale(width * (right - left), height * (bottom - top), limits)
        # What to cut off at each side, in the page's own units: left, bottom, right, top.
        crop = (width * left, height * (1 - bottom), width * (1 - right), height * top)
        # PDFium rounds up: a pixel too many could cost one more row of patches.
        bitmap = page.render(scale=scale * 0.999, crop=crop)
        return bitmap.to_pil().convert("RGB"), pages  # convert copies, so the picture outlives the document
    except pdfium.PdfiumError as exc:
        raise ImageError(f"cannot draw page {number}: {exc}") from exc
    finally:
        document.close()


def _open_picture(path: Path, number: int, area: Area, limits: ImageLimits) -> tuple[Image.Image, int, bool]:
    try:
        with Image.open(path, formats=_FORMATS) as source:
            pages = getattr(source, "n_frames", 1)  # a scan is often one TIFF with many pages
            _check_page(number, pages)
            source.seek(number - 1)
            if source.width * source.height > limits.max_file_pixels:
                raise ImageError(
                    f"the picture is too large: {source.width} x {source.height} pixels, "
                    f"the limit is {limits.max_file_pixels} pixels in total"
                )
            image = _on_white(ImageOps.exif_transpose(source))  # a phone photo can be stored on its side
    except UnidentifiedImageError as exc:
        raise ImageError(f"not a picture or PDF this tool can open. It opens PDF, {', '.join(_FORMATS)}") from exc
    except (OSError, SyntaxError, ValueError) as exc:  # what Pillow raises for a damaged file
        raise ImageError(f"cannot read the picture: {exc}") from exc

    left, top, right, bottom = area
    if area != WHOLE:
        image = image.crop((
            math.floor(image.width * left), math.floor(image.height * top),
            math.ceil(image.width * right), math.ceil(image.height * bottom),
        ))
    scale = min(1.0, _scale(image.width, image.height, limits))  # never larger: that adds cost, not detail
    if scale < 1:
        image = image.resize(_pixels(image.width, image.height, scale), Image.Resampling.LANCZOS)
    return image, pages, scale < 1


def _on_white(image: Image.Image) -> Image.Image:
    """Black lines on a transparent background would otherwise become black on black."""
    if not image.has_transparency_data:
        return image.convert("RGB")
    layer = image.convert("RGBA")
    white = Image.new("RGB", layer.size, "white")
    white.paste(layer, mask=layer.getchannel("A"))
    return white


def _encode(image: Image.Image, max_bytes: int) -> tuple[bytes, ImageType]:
    """PNG keeps thin lines and letters clean. A photo is too large as PNG and becomes a JPEG."""
    buffer = io.BytesIO()
    image.save(buffer, "PNG", optimize=True)
    if buffer.tell() <= max_bytes:
        return buffer.getvalue(), "image/png"
    for quality in _JPEG_QUALITIES:
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=quality)
        if buffer.tell() <= max_bytes:
            return buffer.getvalue(), "image/jpeg"
    raise ImageError(f"the picture does not fit in {max_bytes} bytes: ask for a smaller area")
