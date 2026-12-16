"""Language detection + optional translation. Failures are REPORTED, never silent."""
from __future__ import annotations

import logging
from dataclasses import dataclass

log = logging.getLogger(__name__)

try:
    from langdetect import DetectorFactory, detect_langs
    DetectorFactory.seed = 0          # deterministic results
except ImportError:  # pragma: no cover
    detect_langs = None

LANG_NAMES = {"en": "English", "hi": "Hindi", "es": "Spanish", "fr": "French", "de": "German",
              "pt": "Portuguese", "ar": "Arabic", "bn": "Bengali", "ur": "Urdu", "ru": "Russian",
              "id": "Indonesian", "tr": "Turkish", "it": "Italian", "ja": "Japanese", "ko": "Korean"}


@dataclass
class LanguageResult:
    text: str                 # text handed to the model (translated if possible)
    code: str
    name: str
    translated: bool
    warning: str | None = None

    def to_dict(self) -> dict:
        return {"code": self.code, "name": self.name, "translated": self.translated,
                "warning": self.warning}


def detect_language(text: str) -> tuple[str, float]:
    if detect_langs is None or len(text.strip()) < 3:
        return "en", 0.0
    try:
        best = detect_langs(text)[0]
        return best.lang.split("-")[0], float(best.prob)
    except Exception:  # noqa: BLE001 - langdetect raises on emoji-only / numeric input
        return "en", 0.0


def prepare_text(text: str, backend: str = "none") -> LanguageResult:
    code, prob = detect_language(text)
    name = LANG_NAMES.get(code, code)
    if code == "en" or prob < 0.80:
        return LanguageResult(text, "en" if code == "en" else code, name, False)

    if backend == "deep_translator":
        try:
            from deep_translator import GoogleTranslator
            out = GoogleTranslator(source=code, target="en").translate(text)
            return LanguageResult(out, code, name, True,
                                  "Text was machine-translated to English before analysis; "
                                  "nuance may be lost.")
        except Exception as exc:  # noqa: BLE001
            log.warning("translation failed: %s", exc)
            return LanguageResult(text, code, name, False,
                                  "Translation failed; analysing original text. "
                                  "Results are unreliable for non-English input.")
    return LanguageResult(text, code, name, False,
                          f"Detected {name}. The model is trained on English; "
                          "results may be unreliable.")
