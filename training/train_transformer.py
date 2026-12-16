"""Fine-tune a transformer on the cleaned cyberbullying split.

    python training/train_transformer.py --model distilroberta-base --epochs 3
    python training/train_transformer.py --model cardiffnlp/twitter-roberta-base --epochs 3 --batch-size 32

Needs: pip install -r requirements-train.txt   (GPU strongly recommended; free
Colab/Kaggle T4 trains distilroberta in ~10 min). Saves model + tokenizer +
`meta.json` (labels, tuned threshold) to artifacts/transformer/, which the web
app auto-detects and prefers over the TF-IDF baseline.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from evaluation import bullying_probability, evaluate, tune_threshold  # noqa: E402

DATA, ART = ROOT / "data" / "processed", ROOT / "artifacts"


class TextDataset(Dataset):
    def __init__(self, texts, labels, tok, max_len):
        self.enc = tok(list(texts), truncation=True, max_length=max_len)
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.labels[i]
        return item


class WeightedTrainer(Trainer):
    """Cross-entropy with class weights (the 'other_cyberbullying' class is smaller)."""
    def __init__(self, *a, class_weights=None, **kw):
        super().__init__(*a, **kw)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kw):
        labels = inputs.pop("labels")
        out = model(**inputs)
        w = self.class_weights.to(out.logits.device)
        loss = torch.nn.functional.cross_entropy(out.logits, labels, weight=w)
        return (loss, out) if return_outputs else loss


def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilroberta-base")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    set_seed(a.seed)

    tr, va, te = (pd.read_csv(DATA / f"{s}.csv") for s in ("train", "val", "test"))
    classes = sorted(tr.label.unique())
    l2i = {c: i for i, c in enumerate(classes)}
    tok = AutoTokenizer.from_pretrained(a.model)
    # Transformers do their own subword handling: feed lightly-cleaned text, keep case.
    mk = lambda d: TextDataset(d.clean, d.label.map(l2i), tok, a.max_len)  # noqa: E731
    dtr, dva, dte = mk(tr), mk(va), mk(te)

    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=len(classes), id2label=dict(enumerate(classes)), label2id=l2i)
    cw = torch.tensor(compute_class_weight("balanced", classes=np.arange(len(classes)),
                                           y=tr.label.map(l2i)), dtype=torch.float)

    args = TrainingArguments(
        output_dir=str(ART / "_runs"), num_train_epochs=a.epochs, learning_rate=a.lr,
        per_device_train_batch_size=a.batch_size, per_device_eval_batch_size=a.batch_size * 2,
        eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
        metric_for_best_model="macro_f1", greater_is_better=True, weight_decay=0.01,
        warmup_ratio=0.06, fp16=torch.cuda.is_available(), save_total_limit=1,
        report_to="none", seed=a.seed)

    trainer = WeightedTrainer(
        model=model, args=args, train_dataset=dtr, eval_dataset=dva, tokenizer=tok,
        class_weights=cw, callbacks=[EarlyStoppingCallback(early_stopping_patience=1)],
        compute_metrics=lambda p: {"macro_f1": f1_score(p.label_ids, p.predictions.argmax(1),
                                                         average="macro")})
    trainer.train()

    pv = softmax(trainer.predict(dva).predictions)
    thr = tune_threshold((va.label != "not_cyberbullying").astype(int).values,
                         bullying_probability(pv, classes))
    pt = softmax(trainer.predict(dte).predictions)
    tag = "transformer_" + a.model.split("/")[-1]
    mask = (te.source == "tweet").values
    m = evaluate(te.label[mask], pt[mask], classes, thr, ART, tag)

    out = ART / "transformer"
    trainer.save_model(str(out))
    tok.save_pretrained(str(out))
    (out / "meta.json").write_text(json.dumps(
        {"classes": classes, "threshold": thr, "base_model": a.model, "max_len": a.max_len,
         "version": tag}, indent=2))
    print(f"TEST macro-F1={m['multiclass']['macro_f1']} acc={m['multiclass']['accuracy']} "
          f"binary F1={m['binary_bullying_vs_not']['f1']}")


if __name__ == "__main__":
    main()
