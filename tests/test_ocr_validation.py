import io

import pytest
from PIL import Image

from cyberguard.ocr import OCREngine, OCRError


def _img(fmt: str) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (10, 10), "white").save(buf, fmt)
    return buf.getvalue()


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
def test_valid_formats_accepted(fmt):
    assert OCREngine.load_image(_img(fmt)).shape == (10, 10, 3)


def test_non_image_rejected():
    with pytest.raises(OCRError):
        OCREngine.load_image(b"MZ\x90\x00 definitely an exe, not an image")


def test_disallowed_format_rejected():
    with pytest.raises(OCRError):
        OCREngine.load_image(_img("GIF"))
