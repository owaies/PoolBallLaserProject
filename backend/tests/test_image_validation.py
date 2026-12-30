import asyncio
from io import BytesIO

import pytest
from PIL import Image

from backend.app.services.image_validation import (
    ImageTooLargeError,
    InvalidImageError,
    UploadTooLargeError,
    inspect_image_bytes,
    read_limited_upload,
)


def make_png(size: tuple[int, int]) -> bytes:
    image = Image.new("RGB", size, color="white")
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def test_accepts_image_at_exact_pixel_limit():
    content = make_png((2, 2))

    assert inspect_image_bytes(content, max_pixels=4) == (2, 2)


def test_rejects_image_above_pixel_limit():
    content = make_png((3, 2))

    with pytest.raises(ImageTooLargeError):
        inspect_image_bytes(content, max_pixels=5)


def test_rejects_invalid_image_bytes():
    with pytest.raises(InvalidImageError):
        inspect_image_bytes(b"not an image", max_pixels=100)


def test_rejects_empty_image_bytes():
    with pytest.raises(InvalidImageError):
        inspect_image_bytes(b"", max_pixels=100)


def test_rejects_non_positive_pixel_limit():
    with pytest.raises(ValueError, match="max_pixels"):
        inspect_image_bytes(make_png((1, 1)), max_pixels=0)


@pytest.mark.parametrize("limit", [True, False, 1.5, "4", None])
def test_rejects_non_integer_pixel_limit(limit):
    with pytest.raises(ValueError, match="max_pixels must be a positive integer"):
        inspect_image_bytes(make_png((1, 1)), max_pixels=limit)


class FakeUpload:
    def __init__(self, content: bytes):
        self.content = content
        self.requested_size = None
        self.read_called = False

    async def read(self, size: int = -1) -> bytes:
        self.read_called = True
        self.requested_size = size
        return self.content[:size]


def test_reads_upload_at_byte_limit_with_one_byte_probe():
    upload = FakeUpload(b"1234")

    assert asyncio.run(read_limited_upload(upload, max_bytes=4)) == b"1234"
    assert upload.requested_size == 5


def test_rejects_upload_above_byte_limit_without_reading_entire_file():
    upload = FakeUpload(b"123456789")

    with pytest.raises(UploadTooLargeError):
        asyncio.run(read_limited_upload(upload, max_bytes=4))

    assert upload.requested_size == 5


@pytest.mark.parametrize("limit", [True, False, 1.5, "4", None])
def test_rejects_non_integer_upload_byte_limit_before_reading(limit):
    upload = FakeUpload(b"1234")

    with pytest.raises(ValueError, match="max_bytes must be a positive integer"):
        asyncio.run(read_limited_upload(upload, max_bytes=limit))

    assert not upload.read_called
