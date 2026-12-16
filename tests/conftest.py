import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cyberguard.analysis import Analyzer  # noqa: E402
from cyberguard.config import Config  # noqa: E402
from cyberguard.web import create_app  # noqa: E402


class FakeClassifier:
    """Deterministic stand-in so tests never need trained artifacts or downloads."""
    classes = ["age", "ethnicity", "gender", "not_cyberbullying", "other_cyberbullying", "religion"]
    threshold = 0.5
    name, version = "fake", "fake-v0"
    BAD = {"idiot", "loser", "stupid", "ugly"}

    def predict_proba(self, texts):
        rows = []
        for t in texts:
            hits = len(self.BAD & set(t.lower().replace(",", " ").split()))
            p_bad = min(0.95, 0.1 + 0.4 * hits)
            row = np.full(6, p_bad / 5)
            row[3] = 1 - p_bad
            row[4] += 0.0
            rows.append(row / row.sum())
        return np.array(rows)


class FakeOCR:
    def extract_text(self, data):
        return "you are an ugly stupid loser"


@pytest.fixture()
def cfg():
    return Config(rate_limit_enabled=False, max_text_chars=200, max_upload_mb=1)


@pytest.fixture()
def analyzer(cfg):
    return Analyzer(FakeClassifier(), cfg)


@pytest.fixture()
def client(cfg, analyzer):
    return create_app(cfg, analyzer=analyzer, ocr_engine=FakeOCR()).test_client()
