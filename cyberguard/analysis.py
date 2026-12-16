"""Orchestrates language handling, the trained classifier, optional signals and explanation."""
from __future__ import annotations

import logging
import time

import numpy as np

from .config import Config
from .language import prepare_text

log = logging.getLogger(__name__)
NEG = "not_cyberbullying"

CATEGORY_TEXT = {
    "religion": "religion-based abuse", "age": "age-based bullying",
    "gender": "gender-based harassment", "ethnicity": "ethnicity/race-based abuse",
    "other_cyberbullying": "general bullying or harassment",
}
GRADES = {"very_low": "✅ Very Low", "low": "🟢 Low", "moderate": "🟡 Moderate",
          "high": "🟠 High", "very_high": "🔴 Very High"}


def risk_level(score: float, threshold: float) -> str:
    """Bands are anchored to the model's tuned decision threshold."""
    if score < threshold * 0.5:
        return "very_low"
    if score < threshold:
        return "low"
    high = threshold + (1 - threshold) * 0.5
    if score < high:
        return "moderate"
    return "very_high" if score >= 0.9 else "high"


class Analyzer:
    def __init__(self, classifier, config: Config, aux=None):
        self.clf, self.cfg, self.aux = classifier, config, aux
        self.classes = list(classifier.classes)
        self.neg_idx = self.classes.index(NEG)

    # -- explanation ---------------------------------------------------------------
    def _bully_score(self, proba: np.ndarray) -> np.ndarray:
        return 1.0 - proba[:, self.neg_idx]

    def explain(self, text: str, base_score: float, top_k: int = 5) -> list[dict]:
        """Model-agnostic leave-one-word-out occlusion: how much does the bullying
        score drop when a word is removed? Works for the baseline AND transformers."""
        words = text.split()
        if len(words) < 2 or len(words) > self.cfg.explain_max_words:
            return []
        variants = [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
        drops = base_score - self._bully_score(self.clf.predict_proba(variants))
        order = np.argsort(-drops)[:top_k]
        return [{"word": words[i].strip(".,!?\"'"), "impact": round(float(drops[i]), 4)}
                for i in order if drops[i] > 0.02]

    # -- main ----------------------------------------------------------------------
    def analyze(self, text: str, explain: bool = True) -> dict:
        t0 = time.perf_counter()
        text = text.strip()
        if not text:
            raise ValueError("Text is empty")
        if len(text) > self.cfg.max_text_chars:
            raise ValueError(f"Text exceeds {self.cfg.max_text_chars} characters")

        lang = prepare_text(text, self.cfg.translation_backend)
        proba = self.clf.predict_proba([lang.text])[0]
        score = float(1.0 - proba[self.neg_idx])
        class_probs = {c: round(float(p), 4) for c, p in zip(self.classes, proba, strict=True)}

        signals = self.aux.analyze(lang.text) if self.aux else None
        override = bool(signals and signals["toxicity_max"] >= self.cfg.aux_override_threshold)
        thr = self.clf.threshold
        is_bullying = score >= thr or override
        final_score = max(score, signals["toxicity_max"]) if override else score

        bully_classes = sorted(((c, p) for c, p in class_probs.items() if c != NEG),
                               key=lambda kv: -kv[1])
        category = bully_classes[0][0] if is_bullying else None
        labels = [[c, p] for c, p in bully_classes if p >= 0.25] if is_bullying else []
        level = risk_level(final_score, thr)
        highlights = self.explain(lang.text, score) if (explain and is_bullying) else []

        result = {
            "text": text,
            "language": lang.to_dict(),
            "is_bullying": is_bullying,
            "verdict": "⚠️ Cyberbullying Detected" if is_bullying else "✅ Clean Content",
            "score": round(final_score, 4),
            "threshold": round(thr, 3),
            "risk_level": level,
            "confidence_grade": GRADES[level],
            "category": category,
            "class_probabilities": class_probs,
            "bullying_labels": labels,
            "highlights": highlights,
            "summary": self._summary(is_bullying, category, level, highlights, override, lang),
            "model": {"name": self.clf.name, "version": self.clf.version},
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
        if signals:
            result["signals"] = signals
            result["sentiment"] = signals["sentiment"]
            result["toxicity_override"] = override
        return result

    @staticmethod
    def _summary(is_bullying, category, level, highlights, override, lang) -> str:
        if not is_bullying:
            base = "No cyberbullying patterns detected in the text."
        else:
            base = (f"Likely {CATEGORY_TEXT.get(category, 'bullying')} "
                    f"({level.replace('_', ' ')} risk).")
            if highlights:
                base += " Most influential terms: " + ", ".join(h["word"] for h in highlights[:3]) + "."
            if override:
                base += " Flagged by the toxicity safety-net model."
        if lang.warning:
            base += " Note: " + lang.warning
        return base
