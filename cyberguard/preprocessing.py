"""Text normalisation shared by training AND serving (prevents train/serve skew)."""
from __future__ import annotations

import html
import re

try:
    import emoji as _emoji
except ImportError:  # pragma: no cover - emoji is optional at train time
    _emoji = None

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
RT_RE = re.compile(r"^\s*rt\b[:\s]*", re.IGNORECASE)
HASHTAG_RE = re.compile(r"#(\w+)")
REPEAT_RE = re.compile(r"(.)\1{3,}")          # "sooooo" -> "soo"
WS_RE = re.compile(r"\s+")

# Only expand slang that does not change the *toxicity* of the message.
# (The original project expanded "wtf" -> profanity, which inflated scores.)
ABBREVIATIONS = {
    "smh": "shaking my head",
    "idk": "i do not know",
    "imo": "in my opinion",
    "tbh": "to be honest",
    "u": "you",
    "ur": "your",
    "r": "are",
}


def normalize_text(text: str) -> str:
    """Normalise a raw social-media post for model input."""
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = RT_RE.sub("", text)
    text = URL_RE.sub(" <url> ", text)
    text = MENTION_RE.sub(" <user> ", text)
    text = HASHTAG_RE.sub(r"\1", text)
    if _emoji is not None:
        text = _emoji.demojize(text, delimiters=(" ", " ")).replace("_", " ")
    text = REPEAT_RE.sub(r"\1\1", text)
    words = [ABBREVIATIONS.get(w.lower(), w) for w in text.split()]
    return WS_RE.sub(" ", " ".join(words)).strip().lower()
