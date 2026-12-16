"""Optional auxiliary signals (toxicity / sentiment / emotion).

Disabled by default (ENABLE_AUX_MODELS=0). When enabled they ADD context and a
high-confidence safety net; they no longer drive the verdict through
hand-tuned weights as in v1. Fixes vs v1:
  * sentiment labels LABEL_0/1/2 are mapped properly (v1 never matched them),
  * emotion uses top_k=None so ALL emotion scores are returned,
  * nothing is silently multiplied by arbitrary constants.
"""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)

SENTIMENT_MAP = {"LABEL_0": "negative", "LABEL_1": "neutral", "LABEL_2": "positive",
                 "negative": "negative", "neutral": "neutral", "positive": "positive"}


class AuxSignals:
    def __init__(self) -> None:
        from transformers import pipeline  # lazy / optional
        self._tox = pipeline("text-classification", model="unitary/toxic-bert", top_k=None)
        self._sent = pipeline("text-classification",
                              model="cardiffnlp/twitter-roberta-base-sentiment", top_k=None)
        self._emo = pipeline("text-classification",
                             model="bhadresh-savani/distilbert-base-uncased-emotion", top_k=None)

    def analyze(self, text: str) -> dict:
        tox = {r["label"].lower(): round(float(r["score"]), 4) for r in self._tox(text[:512])[0]}
        sent = {SENTIMENT_MAP.get(r["label"], r["label"]): round(float(r["score"]), 4)
                for r in self._sent(text[:512])[0]}
        emo = {r["label"].lower(): round(float(r["score"]), 4) for r in self._emo(text[:512])[0]}
        return {
            "toxicity": tox,
            "sentiment": {**sent, "label": max(sent, key=sent.get)},
            "emotion": emo,
            "toxicity_max": max(tox.values()) if tox else 0.0,
        }
