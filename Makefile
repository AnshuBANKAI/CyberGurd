.PHONY: setup data train test run lint docker
setup:  ; pip install -r requirements-dev.txt
data:   ; python training/prepare_data.py
train:  data ; python training/train_baseline.py
test:   ; python -m pytest -q
lint:   ; ruff check .
run:    ; python app.py
docker: ; docker build -t cyberguard . && docker run -p 8000:8000 cyberguard
