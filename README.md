# 🛡️ CyberGuard — Cyberbullying Detection on Social Media

CyberGuard is a Flask web application that detects cyberbullying in **text** and in **screenshots**, explains _which words_ triggered the verdict, and generates a **PDF incident report** that can be used when filing a complaint.

Unlike a simple wrapper around pretrained models, this project **trains and evaluates its own classifier**, audits its dataset, and measures how well it generalises to everyday language, including the cases where it fails.

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Flask](https://img.shields.io/badge/flask-3.x-lightgrey)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange)
![Tests](https://img.shields.io/badge/tests-30%20passing-brightgreen)

> 📸 **Add screenshots here** (a flagged message, a clean message, the PDF report):
> `![Demo](docs/demo.png)`

---

## Table of contents

1. [Features](#features)
2. [Tech stack](#tech-stack)
3. [How it works](#how-it-works)
4. [Project structure](#project-structure)
5. [Installation](#installation)
6. [Usage](#usage)
7. [API reference](#api-reference)
8. [Model and results](#model-and-results)
9. [Limitations](#limitations)
10. [Configuration](#configuration)
11. [Testing](#testing)
12. [Deployment](#deployment)
13. [Troubleshooting](#troubleshooting)
14. [Roadmap](#roadmap)
15. [License and author](#license-and-author)

---

## Features

- **Text analysis**: classifies a message as cyberbullying or not, with a risk level and a category (religion, age, gender, ethnicity, other).
- **Screenshot analysis**: extracts text from an uploaded image with OCR (EasyOCR) and analyses it.
- **Explainability**: highlights the words that pushed the score up, using leave-one-word-out occlusion.
- **PDF incident report**: date, platform, description, reported content, automated assessment and an optional attached screenshot. The verdict is recomputed on the server, so it cannot be forged by the client.
- **Language awareness**: detects non-English input and warns the user instead of failing silently.
- **Safe by design**: input validation, upload size limits, image verification, rate limiting, escaped output, and security headers.
- **Optional extra signals**: toxicity, sentiment and emotion models (toxic-bert, RoBERTa, DistilBERT) as context and a high-confidence safety net.
- **Reproducible**: data audit, fixed random seeds, pinned dependencies, automated tests, Docker and CI.

## Tech stack

| Layer              | Technology                                                                                |
| ------------------ | ----------------------------------------------------------------------------------------- |
| Backend            | Python, Flask, Gunicorn, Flask-Limiter                                                    |
| Machine learning   | scikit-learn (TF-IDF + Logistic Regression), optional PyTorch + Hugging Face Transformers |
| OCR                | EasyOCR, Pillow                                                                           |
| Language detection | langdetect (optional translation via deep-translator)                                     |
| Reports            | ReportLab                                                                                 |
| Frontend           | HTML, Tailwind CSS, Chart.js, vanilla JavaScript                                          |
| Quality            | pytest, Ruff, GitHub Actions, Docker                                                      |

## How it works

```
text ───────► language detection ─► normalisation ─► trained 6-class classifier ─► P(bullying) = 1 − P(not_cyberbullying)
screenshot ─► image validation ─► OCR ──────────────────────┘                              │
                                                                       decision threshold tuned on validation data
                          optional toxicity / sentiment / emotion models ─► context + safety-net override
                                                                                           ▼
                                  verdict · risk level · category · class probabilities · highlighted words

complaint form ─► server re-runs the analysis ─► escaped PDF report
```

**Classes:** `age`, `ethnicity`, `gender`, `religion`, `other_cyberbullying`, `not_cyberbullying`.

The app loads the fine-tuned transformer from `artifacts/transformer/` if it exists, and otherwise falls back to the TF-IDF baseline, so it always runs on a plain CPU.

## Project structure

```
cyberguard/
├── app.py                      # entry point
├── cyberguard/
│   ├── config.py               # environment-based configuration
│   ├── preprocessing.py        # text normalisation (shared by training and serving)
│   ├── classifiers.py          # baseline and transformer classifiers
│   ├── analysis.py             # scoring, risk levels, explanations
│   ├── signals.py              # optional toxicity / sentiment / emotion models
│   ├── language.py             # language detection and optional translation
│   ├── ocr.py                  # screenshot validation and text extraction
│   ├── report.py               # PDF generation
│   └── web.py                  # Flask app factory and routes
├── training/
│   ├── prepare_data.py         # audit, clean, deduplicate, split
│   ├── train_baseline.py       # TF-IDF + Logistic Regression
│   ├── train_transformer.py    # fine-tune DistilRoBERTa (GPU recommended)
│   ├── evaluation.py           # metrics and confusion matrix
│   └── challenge_set.py        # out-of-distribution robustness probe
├── tests/                      # 30 automated tests
├── templates/index.html        # web interface
├── data/raw/Final.csv          # original dataset
├── artifacts/                  # trained models, metrics, plots
├── Dockerfile
├── requirements*.txt
└── .github/workflows/ci.yml
```

## Installation

**Requirements:** Python 3.11 or newer and pip. The basic setup needs about 500 MB of disk space.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements-dev.txt

# 3. Prepare the data and train the baseline model (about 1 minute, CPU only)
python training/prepare_data.py
python training/train_baseline.py
```

### Optional extras

| Feature                                        | Install                                                                                  |
| ---------------------------------------------- | ---------------------------------------------------------------------------------------- |
| Screenshot analysis (OCR)                      | `pip install -r requirements-ocr.txt` (large download; the first run fetches OCR models) |
| Transformer training and extra toxicity models | `pip install -r requirements-train.txt`                                                  |
| Translation of non-English text                | `pip install deep-translator` and set `TRANSLATION_BACKEND=deep_translator`              |

## Usage

```bash
python app.py
```

Open **http://127.0.0.1:5000** and either paste text, upload a screenshot, or fill in the complaint form to download a PDF report.

### Train a stronger model (recommended)

On a machine with a GPU (a free Google Colab or Kaggle T4 works):

```bash
pip install -r requirements-train.txt
python training/train_transformer.py --model distilroberta-base --epochs 3
```

This saves the model to `artifacts/transformer/`. The app detects it automatically on the next start.

## API reference

| Method | Endpoint                | Body                   | Description                                             |
| ------ | ----------------------- | ---------------------- | ------------------------------------------------------- |
| `POST` | `/api/v1/analyze`       | JSON `{"text": "..."}` | Analyse text (up to 5000 characters)                    |
| `POST` | `/api/v1/analyze-image` | multipart field `file` | Analyse a screenshot (up to 5 MB; JPEG, PNG, WEBP, BMP) |
| `POST` | `/api/v1/report`        | multipart form         | Returns a PDF incident report                           |
| `GET`  | `/health`               | none                   | Liveness check and model status                         |

**Example**

```bash
curl -X POST http://127.0.0.1:5000/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "you are an ugly stupid loser"}'
```

**Response (abridged)**

```json
{
  "verdict": "⚠️ Cyberbullying Detected",
  "is_bullying": true,
  "score": 0.82,
  "threshold": 0.52,
  "risk_level": "high",
  "category": "other_cyberbullying",
  "class_probabilities": {
    "not_cyberbullying": 0.18,
    "other_cyberbullying": 0.61,
    "...": 0.0
  },
  "highlights": [
    { "word": "ugly", "impact": 0.21 },
    { "word": "stupid", "impact": 0.16 }
  ],
  "language": {
    "code": "en",
    "name": "English",
    "translated": false,
    "warning": null
  },
  "model": {
    "name": "TF-IDF + Logistic Regression",
    "version": "tfidf_logreg-v1"
  }
}
```

The legacy routes `/analyze`, `/upload` and `/submit-complaint` still work as aliases.

## Model and results

**Data.** The original `Final.csv` (76,311 rows) combined two unrelated datasets. The preparation script:

- separates cyberbullying tweets from news-headline sarcasm data (28,619 rows removed from the classifier's classes),
- drops 4 empty texts and **2,282 duplicates** found after normalisation, which would otherwise leak between train and test,
- creates stratified train, validation and test splits (seed 42),
- reuses held-out headlines as extra _benign_ examples so the model sees everyday language.

**Held-out test set (6,811 tweets):**

| Model                        | Accuracy                         | Macro-F1 | Binary F1 (bullying vs not) | ROC-AUC |
| ---------------------------- | -------------------------------- | -------- | --------------------------- | ------- |
| TF-IDF + Logistic Regression | 0.856                            | 0.847    | 0.928                       | 0.924   |
| Fine-tuned transformer       | _add your result after training_ |          |                             |         |

Per-class F1: age 0.977, ethnicity 0.983, religion 0.956, gender 0.893, other_cyberbullying 0.640, not_cyberbullying 0.630. The confusion matrix is saved in `artifacts/confusion_matrix_tfidf_logreg.png`.

**Out-of-distribution challenge set** (60 hand-written messages in `training/challenge_set.py`). The tweet test set shares its collection process with the training data, so it cannot reveal how the model handles ordinary language:

|                                      | Tweets only | With benign headline negatives (shipped) |
| ------------------------------------ | ----------- | ---------------------------------------- |
| False-positive rate on everyday text | 57%         | **6.7%**                                 |
| Recall on abusive messages           | 80%         | 63%                                      |

## Limitations

Please read these before relying on the output.

1. **The baseline misses many generic insults** (63% recall on the challenge set). A bag-of-words model trained on a few thousand tweets cannot learn abuse in general. Use the fine-tuned transformer and/or `ENABLE_AUX_MODELS=1` for better coverage.
2. **Dataset artefacts.** Age, ethnicity and religion reach about 0.98 F1 partly because those tweets were collected with topical keywords. The realistic task is separating `other_cyberbullying` from `not_cyberbullying` (about 0.63 F1).
3. **The challenge set is small** and written by the author. It is a smoke test for generalisation, not a benchmark.
4. **Toxicity is not the same as bullying.** Bullying involves targeting, repetition and a power imbalance. The model sees one message at a time.
5. **English only.** Other languages are detected and flagged with a warning. Code-mixed text such as Hinglish is not supported yet.
6. Models like this can over-flag dialects and identity terms. **Never use the output as the sole basis for punishing someone**; keep a human in the loop.

## Configuration

Set these environment variables before starting the app (all optional):

| Variable                 | Default         | Purpose                                       |
| ------------------------ | --------------- | --------------------------------------------- |
| `ENABLE_OCR`             | `1`             | Enable screenshot analysis                    |
| `ENABLE_AUX_MODELS`      | `0`             | Load toxic-bert, sentiment and emotion models |
| `AUX_OVERRIDE_THRESHOLD` | `0.90`          | Toxicity score that forces a flag             |
| `TRANSLATION_BACKEND`    | `none`          | `none` or `deep_translator`                   |
| `MAX_TEXT_CHARS`         | `5000`          | Maximum text length                           |
| `MAX_UPLOAD_MB`          | `5`             | Maximum upload size                           |
| `RATE_LIMIT`             | `60 per minute` | Per-client request limit                      |
| `FLASK_DEBUG`            | `0`             | Debug mode (never enable in production)       |

Examples: Windows PowerShell `$env:ENABLE_AUX_MODELS="1"; python app.py` · Mac/Linux `ENABLE_AUX_MODELS=1 python app.py`

## Testing

```bash
python -m pytest -q      # 30 tests
ruff check .             # lint
```

The suite covers preprocessing, scoring, every API route, upload validation, PDF generation (including malformed input), rate limiting, and a **model-quality gate** that fails if the false-positive rate or recall regresses.

## Deployment

**Gunicorn (Linux/macOS/WSL):**

```bash
gunicorn -w 2 --threads 4 -b 0.0.0.0:8000 --timeout 120 app:app
```

**Docker:**

```bash
docker build -t cyberguard .                       # add --build-arg WITH_OCR=1 for screenshots
docker run -p 8000:8000 cyberguard
```

The image trains the baseline during the build, runs as a non-root user, and includes a health check. It can be deployed to Hugging Face Spaces (Docker), Render, Railway or any container host.

## Troubleshooting

| Problem                                                   | Fix                                                                            |
| --------------------------------------------------------- | ------------------------------------------------------------------------------ |
| `No trained model in artifacts/`                          | Run `python training/prepare_data.py` then `python training/train_baseline.py` |
| scikit-learn version or pickle warning                    | Retrain with `python training/train_baseline.py`                               |
| `pip` cannot find a pinned version                        | Loosen the pin in `requirements.txt` (for example `Flask>=3.0`) and retrain    |
| `Image analysis is disabled` or `No module named easyocr` | Install OCR support: `pip install -r requirements-ocr.txt`                     |
| EasyOCR fails with scikit-image errors                    | `pip install "scikit-image<0.27"`                                              |
| First image upload is very slow                           | EasyOCR downloads its models on first use                                      |
| `Address already in use`                                  | Change the port in `app.py` or stop the other process                          |
| HTTP 429 responses                                        | Raise `RATE_LIMIT` or wait a minute                                            |

## Roadmap

- Multilingual and code-mixed (Hinglish) support with XLM-RoBERTa
- Conversation-level context to detect repeated targeting
- Calibrated probabilities and a bias audit across dialects
- SHAP-based explanations for the transformer
- Human review queue for flagged content
- Model card

## License and author

Released under the **MIT License** (add a `LICENSE` file before publishing).

**Author:** _Your Name_ · [GitHub](https://github.com/your-username) · [LinkedIn](https://linkedin.com/in/your-profile)

> This tool provides automated, probabilistic assessments that can be wrong. It is intended to support human review, not replace it.
