FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# Set WITH_OCR=1 to include EasyOCR (adds PyTorch; large image)
ARG WITH_OCR=0
COPY requirements.txt requirements-ocr.txt requirements-dev.txt ./
RUN pip install -r requirements.txt && \
    if [ "$WITH_OCR" = "1" ]; then pip install -r requirements-ocr.txt; fi && \
    pip install pandas matplotlib seaborn   # needed once, to train the baseline below

COPY . .
# Reproducible build: train the baseline inside the image (~1 min, CPU)
RUN python training/prepare_data.py >/dev/null && python training/train_baseline.py

RUN useradd -m app && chown -R app /app
USER app
ENV ENABLE_OCR=${WITH_OCR}
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
CMD ["gunicorn", "-w", "2", "--threads", "4", "-b", "0.0.0.0:8000", "--timeout", "120", "app:app"]
