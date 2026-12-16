"""Central configuration, overridable through environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Config:
    artifacts_dir: Path = field(default_factory=lambda: Path(os.getenv("ARTIFACTS_DIR", ROOT / "artifacts")))
    # Optional extra models (toxic-bert, sentiment, emotion). Heavy: needs torch + downloads.
    enable_aux_models: bool = field(default_factory=lambda: _bool("ENABLE_AUX_MODELS", False))
    # If toxic-bert is very sure, flag even when the main classifier is below threshold.
    aux_override_threshold: float = field(default_factory=lambda: float(os.getenv("AUX_OVERRIDE_THRESHOLD", 0.90)))
    enable_ocr: bool = field(default_factory=lambda: _bool("ENABLE_OCR", True))
    translation_backend: str = field(default_factory=lambda: os.getenv("TRANSLATION_BACKEND", "none"))  # none|deep_translator
    max_text_chars: int = field(default_factory=lambda: int(os.getenv("MAX_TEXT_CHARS", 5000)))
    max_upload_mb: int = field(default_factory=lambda: int(os.getenv("MAX_UPLOAD_MB", 5)))
    rate_limit: str = field(default_factory=lambda: os.getenv("RATE_LIMIT", "60 per minute"))
    rate_limit_enabled: bool = field(default_factory=lambda: _bool("RATE_LIMIT_ENABLED", True))
    explain_max_words: int = 40
    debug: bool = field(default_factory=lambda: _bool("FLASK_DEBUG", False))
