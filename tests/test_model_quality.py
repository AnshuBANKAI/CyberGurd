"""Quality gate on the REAL trained model. Skipped when no artifacts are present;
CI trains the baseline first, so a regression in data/model code fails the build."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts" / "baseline.joblib"
pytestmark = pytest.mark.skipif(not ART.exists(), reason="train the baseline first")

sys.path.insert(0, str(ROOT / "training"))
from challenge_set import ABUSIVE, BENIGN  # noqa: E402

from cyberguard.classifiers import BaselineClassifier  # noqa: E402


@pytest.fixture(scope="module")
def clf():
    return BaselineClassifier(ART)


def _score(clf, texts):
    return 1 - clf.predict_proba(texts)[:, clf.classes.index("not_cyberbullying")]


def test_false_positive_rate_on_everyday_text(clf):
    fpr = (_score(clf, BENIGN) >= clf.threshold).mean()
    assert fpr <= 0.15, f"false-positive rate regressed to {fpr:.0%}"


def test_recall_on_abusive_text(clf):
    recall = (_score(clf, ABUSIVE) >= clf.threshold).mean()
    assert recall >= 0.55, f"recall regressed to {recall:.0%}"


def test_in_distribution_macro_f1():
    import json
    m = json.loads((ROOT / "artifacts" / "metrics_tfidf_logreg.json").read_text())
    assert m["multiclass"]["macro_f1"] >= 0.82
