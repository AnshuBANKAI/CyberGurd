"""Flask application factory."""
from __future__ import annotations

import logging
import threading

from flask import Flask, jsonify, render_template, request, send_file
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge
from werkzeug.middleware.proxy_fix import ProxyFix

from . import __version__
from .analysis import Analyzer
from .classifiers import load_classifier
from .config import ROOT, Config
from .ocr import OCREngine, OCRError
from .report import build_pdf

log = logging.getLogger(__name__)


def create_app(config: Config | None = None, analyzer: Analyzer | None = None,
               ocr_engine=None) -> Flask:
    """`analyzer` / `ocr_engine` can be injected (used by the test-suite)."""
    cfg = config or Config()
    app = Flask(__name__, template_folder=str(ROOT / "templates"))
    app.config["MAX_CONTENT_LENGTH"] = cfg.max_upload_mb * 1024 * 1024
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    limiter = Limiter(get_remote_address, app=app, default_limits=[cfg.rate_limit],
                      storage_uri="memory://", enabled=cfg.rate_limit_enabled)

    state: dict = {"analyzer": analyzer, "ocr": ocr_engine}
    lock = threading.Lock()

    def get_analyzer() -> Analyzer:
        with lock:                              # lazy, thread-safe model loading
            if state["analyzer"] is None:
                aux = None
                if cfg.enable_aux_models:
                    from .signals import AuxSignals
                    aux = AuxSignals()
                state["analyzer"] = Analyzer(load_classifier(cfg.artifacts_dir), cfg, aux)
            return state["analyzer"]

    def get_ocr():
        with lock:
            if state["ocr"] is None:
                if not cfg.enable_ocr:
                    raise OCRError("Image analysis is disabled on this server")
                state["ocr"] = OCREngine()
            return state["ocr"]

    # ---- pages / ops --------------------------------------------------------------
    @app.get("/")
    def home():
        return render_template("index.html")

    @app.get("/health")
    @limiter.exempt
    def health():
        return jsonify(status="ok", version=__version__, model_loaded=state["analyzer"] is not None)

    # ---- API ----------------------------------------------------------------------
    @app.post("/api/v1/analyze")
    @app.post("/analyze")                       # legacy alias used by the original UI
    def analyze():
        data = request.get_json(silent=True) or {}
        text = data.get("text", "")
        if not isinstance(text, str):
            return jsonify(error="'text' must be a string"), 400
        try:
            return jsonify(get_analyzer().analyze(text))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400

    @app.post("/api/v1/analyze-image")
    @app.post("/upload")                        # legacy alias
    def analyze_image():
        file = request.files.get("file")
        if file is None or not file.filename:
            return jsonify(error="No file uploaded"), 400
        try:
            ocr = get_ocr()
            extracted = ocr.extract_text(file.read())
            if not extracted:
                return jsonify(error="No readable text found in the image"), 422
            result = get_analyzer().analyze(extracted[:cfg.max_text_chars])
        except OCRError as exc:
            return jsonify(error=str(exc)), 400
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        result["extracted_text"] = extracted
        return jsonify(result)

    @app.post("/api/v1/report")
    @app.post("/submit-complaint")              # legacy alias
    def report():
        form = request.form
        offensive = (form.get("offensiveText") or "").strip()
        analysis = None
        if offensive:     # re-analysed SERVER-side so a client can't forge the verdict
            try:
                analysis = get_analyzer().analyze(offensive, explain=False)
            except ValueError as exc:
                return jsonify(error=str(exc)), 400
        image_bytes = None
        img = request.files.get("image")
        if img and img.filename:
            image_bytes = img.read()
            try:
                OCREngine.load_image(image_bytes)         # validates it really is an image
            except OCRError as exc:
                return jsonify(error=str(exc)), 400
        pdf = build_pdf({"date": form.get("date"), "platform": form.get("platform"),
                         "description": form.get("description"), "offensive_text": offensive},
                        analysis, image_bytes)
        return send_file(pdf, as_attachment=True, download_name="cyberbullying_report.pdf",
                         mimetype="application/pdf")

    # ---- hardening ------------------------------------------------------------------
    @app.after_request
    def security_headers(resp):
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "no-referrer"
        return resp

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_):
        return jsonify(error=f"File too large (max {cfg.max_upload_mb} MB)"), 413

    @app.errorhandler(Exception)
    def unhandled(exc):
        if isinstance(exc, HTTPException):
            return jsonify(error=exc.description), exc.code
        log.exception("Unhandled error")
        return jsonify(error="Internal server error"), 500

    return app
##Anshu Sharma