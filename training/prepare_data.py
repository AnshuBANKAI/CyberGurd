"""Split the mixed Final.csv into a clean, leakage-free cyberbullying dataset.

Problems found in the original data (see README "Data audit"):
  * The file mixes TWO unrelated datasets: cyberbullying tweets (6 classes)
    and news-headline sarcasm (2 classes). Headlines are NOT cyberbullying.
  * 162 exact duplicates (+ many near-duplicates after normalisation) which
    leak between train and test if you split naively.
  * 4 null texts.
Output: stratified train/val/test CSVs in data/processed/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cyberguard.preprocessing import normalize_text  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "Final.csv"
OUT = ROOT / "data" / "processed"
SARCASM_LABELS = {"sarcastic", "not sarcastic"}
SEED = 42
# Benign-domain negatives: headlines are, by definition, not cyberbullying. They teach
# the model that ordinary formal/neutral language is NOT bullying (see README).
HEADLINES_TRAIN, HEADLINES_VAL, HEADLINES_TEST = 8000, 1500, 1500


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW, encoding="ISO-8859-1")
    audit = {"raw_rows": int(len(df))}

    sarcasm = df[df.label.isin(SARCASM_LABELS)]
    head = sarcasm.dropna(subset=["text"]).copy()
    df = df[~df.label.isin(SARCASM_LABELS)].copy()
    audit["sarcasm_headline_rows_removed"] = int(len(sarcasm))

    before = len(df)
    df = df.dropna(subset=["text"])
    audit["null_text_removed"] = int(before - len(df))

    df["clean"] = df["text"].map(normalize_text)
    df = df[df["clean"].str.len() > 0]
    before = len(df)
    # Dedupe on the NORMALISED text so near-duplicates can't leak across splits.
    df = df.drop_duplicates(subset=["clean"]).reset_index(drop=True)
    audit["duplicates_removed"] = int(before - len(df))
    audit["final_rows"] = int(len(df))
    audit["class_counts"] = df.label.value_counts().to_dict()

    df["source"] = "tweet"
    train_val, test = train_test_split(df, test_size=0.15, stratify=df.label, random_state=SEED)
    train, val = train_test_split(train_val, test_size=0.1765, stratify=train_val.label, random_state=SEED)
    head["clean"] = head["text"].map(normalize_text)
    head = head[head.clean.str.len() > 0].drop_duplicates(subset=["clean"])
    head = head.assign(label="not_cyberbullying", source="headline").sample(frac=1, random_state=SEED)
    n1, n2 = HEADLINES_TRAIN, HEADLINES_TRAIN + HEADLINES_VAL
    train = pd.concat([train, head.iloc[:n1]])
    val = pd.concat([val, head.iloc[n1:n2]])
    test = pd.concat([test, head.iloc[n2:n2 + HEADLINES_TEST]])
    audit["headline_negatives_added"] = {"train": n1, "val": HEADLINES_VAL, "test": HEADLINES_TEST}

    for name, part in (("train", train), ("val", val), ("test", test)):
        part[["text", "clean", "label", "source"]].to_csv(OUT / f"{name}.csv", index=False)
        audit[f"{name}_rows"] = int(len(part))

    (OUT / "data_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
