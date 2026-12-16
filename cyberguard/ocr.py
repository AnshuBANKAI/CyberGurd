"""Screenshot -> text. Image is processed fully in memory (no temp files)."""
from __future__ import annotations

import io
import logging

import numpy as np
from PIL import Image, UnidentifiedImageError

log = logging.getLogger(__name__)
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}
MAX_PIXELS = 25_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS     # guards against decompression bombs


class OCRError(ValueError):
    pass


class OCREngine:
    def __init__(self) -> None:
        import easyocr  # lazy: heavy import
        self._reader = easyocr.Reader(["en"], gpu=False, verbose=False)

    @staticmethod
    def load_image(data: bytes) -> np.ndarray:
        try:
            with Image.open(io.BytesIO(data)) as img:
                if img.format not in ALLOWED_FORMATS:
                    raise OCRError(f"Unsupported image format: {img.format}")
                img.load()
                rgb = img.convert("RGB")
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            raise OCRError("File is not a valid image") from exc
        return np.asarray(rgb)

    def extract_text(self, data: bytes) -> str:
        arr = self.load_image(data)
        lines = self._reader.readtext(arr, detail=0, paragraph=True)
        return " ".join(lines).strip()
