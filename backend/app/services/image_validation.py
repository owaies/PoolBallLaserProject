from __future__ import annotations

from io import BytesIO
from typing import Protocol

from PIL import Image


class UploadTooLargeError(ValueError):
    """Raised when an uploaded file exceeds its byte limit."""


class ImageTooLargeError(ValueError):
    """Raised when decoded image dimensions exceed the configured pixel budget."""


class InvalidImageError(ValueError):
    """Raised when uploaded bytes cannot be verified as a supported image."""


class ReadableUpload(Protocol):
    async def read(self, size: int = -1) -> bytes: ...


async def read_limited_upload(upload: ReadableUpload, max_bytes: int) -> bytes:
    """Read at most max_bytes plus one byte to detect oversized uploads."""
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")

    content = await upload.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise UploadTooLargeError("Uploaded file exceeds the configured byte limit.")
    return content


def inspect_image_bytes(content: bytes, max_pixels: int) -> tuple[int, int]:
    """Verify image structure and dimensions before handing bytes to OpenCV/YOLO."""
    if isinstance(max_pixels, bool) or not isinstance(max_pixels, int) or max_pixels <= 0:
        raise ValueError("max_pixels must be a positive integer")
    if not isinstance(content, (bytes, bytearray)) or not content:
        raise InvalidImageError("Uploaded file is empty or is not a valid image.")

    try:
        with Image.open(BytesIO(content)) as image:
            width, height = image.size
            if width <= 0 or height <= 0:
                raise InvalidImageError("Image dimensions must be positive.")
            if width * height > max_pixels:
                raise ImageTooLargeError("Image dimensions exceed the configured pixel limit.")
            image.verify()
            return width, height
    except (ImageTooLargeError, InvalidImageError):
        raise
    except Exception as error:
        raise InvalidImageError("Uploaded file is not a valid supported image.") from error
