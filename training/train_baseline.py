"""Fast, CPU-only baseline: word+char TF-IDF -> calibrated-ish Logistic Regression.

Doubles as (a) the benchmark a transformer must beat and (b) the production
fallback model, so the app works with no GPU and no model downloads.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
from challenge_set import ABUSIVE, BENIGN  # noqa: E402
from evaluation import bullying_probability, challenge_metrics, evaluate, tune_threshold  # noqa: E402

from cyberguard.preprocessing import normalize_text  # noqa: E402

DATA, ART = ROOT / "data" / "processed", ROOT / "artifacts"


def main() -> None:
    tr, va, te = (pd.read_csv(DATA / f"{s}.csv") for s in ("train", "val", "test"))
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200_000)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True,
                           max_features=300_000)
    Xtr = hstack([word.fit_transform(tr.clean), char.fit_transform(tr.clean)]).tocsr()
    feat = lambda s: hstack([word.transform(s), char.transform(s)]).tocsr()  # noqa: E731

    t0 = time.time()
    clf = LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced")
    clf.fit(Xtr, tr.label)
    print(f"trained in {time.time() - t0:.1f}s")
    classes = list(clf.classes_)

    thr = tune_threshold((va.label != "not_cyberbullying").astype(int).values,
                         bullying_probability(clf.predict_proba(feat(va.clean)), classes))
    tw = te[te.source == "tweet"]          # headline negatives only help the threshold/FP rate
    m = evaluate(tw.label, clf.predict_proba(feat(tw.clean)), classes, thr, ART, "tfidf_logreg")
    m["challenge_set"] = challenge_metrics(
        lambda t: clf.predict_proba(feat([normalize_text(x) for x in t])), classes, thr,
        BENIGN, ABUSIVE)
    (ART / "metrics_tfidf_logreg.json").write_text(json.dumps(m, indent=2))

    joblib.dump({"word": word, "char": char, "clf": clf, "classes": classes,
                 "threshold": thr, "version": "tfidf_logreg-v1"}, ART / "baseline.joblib",
                compress=3)
    print(f"test macro-F1={m['multiclass']['macro_f1']}  acc={m['multiclass']['accuracy']}  "
          f"binary F1={m['binary_bullying_vs_not']['f1']}  AUC={m['binary_bullying_vs_not']['roc_auc']}")
    print("challenge set:", m["challenge_set"])


if __name__ == "__main__":
    main()
