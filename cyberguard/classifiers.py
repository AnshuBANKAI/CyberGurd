"""Trained classifiers. Both expose  predict_proba(list[str]) -> (n, n_classes)."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import hstack

from .preprocessing import normalize_text

log = logging.getLogger(__name__)


class BaselineClassifier:
    """TF-IDF + Logistic Regression (CPU only, ~ms latency)."""

    def __init__(self, path: Path):
        b = joblib.load(path)
        self.word, self.char, self.clf = b["word"], b["char"], b["clf"]
        self.classes: list[str] = list(b["classes"])
        self.threshold: float = float(b["threshold"])
        self.version: str = b.get("version", "tfidf_logreg")
        self.name = "TF-IDF + Logistic Regression"

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        clean = [normalize_text(t) for t in texts]
        X = hstack([self.word.transform(clean), self.char.transform(clean)]).tocsr()
        return self.clf.predict_proba(X)


class TransformerClassifier:
    """Fine-tuned HF sequence classifier produced by training/train_transformer.py."""

    def __init__(self, directory: Path):
        import torch  # imported lazily: torch is optional at serve time
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        meta = json.loads((directory / "meta.json").read_text())
        self.classes: list[str] = meta["classes"]
        self.threshold: float = float(meta["threshold"])
        self.version: str = meta.get("version", "transformer")
        self.name = f"Fine-tuned {meta.get('base_model', 'transformer')}"
        self._max_len = int(meta.get("max_len", 128))
        self._torch = torch
        self._tok = AutoTokenizer.from_pretrained(directory)
        self._model = AutoModelForSequenceClassification.from_pretrained(directory).eval()

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        clean = [normalize_text(t) for t in texts]
        out = []
        with self._torch.no_grad():
            for i in range(0, len(clean), 32):
                enc = self._tok(clean[i:i + 32], truncation=True, max_length=self._max_len,
                                padding=True, return_tensors="pt")
                out.append(self._torch.softmax(self._model(**enc).logits, dim=-1).numpy())
        return np.vstack(out)


def load_classifier(artifacts: Path):
    """Prefer the fine-tuned transformer; fall back to the baseline."""
    tdir = artifacts / "transformer"
    if (tdir / "meta.json").exists():
        try:
            clf = TransformerClassifier(tdir)
            log.info("Loaded transformer classifier (%s)", clf.version)
            return clf
        except Exception as exc:  # noqa: BLE001
            log.warning("Transformer unavailable (%s) - falling back to baseline", exc)
    base = artifacts / "baseline.joblib"
    if not base.exists():
        raise FileNotFoundError(
            f"No trained model in {artifacts}. Run: python training/prepare_data.py && "
            "python training/train_baseline.py")
    clf = BaselineClassifier(base)
    log.info("Loaded baseline classifier (%s)", clf.version)
    return clf
