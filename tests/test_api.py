import io

from PIL import Image


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (20, 20), "white").save(buf, "PNG")
    return buf.getvalue()


def test_health(client):
    assert client.get("/health").json["status"] == "ok"


def test_analyze_ok(client):
    r = client.post("/api/v1/analyze", json={"text": "you ugly stupid loser"})
    assert r.status_code == 200 and r.json["is_bullying"] is True


def test_legacy_alias_still_works(client):
    assert client.post("/analyze", json={"text": "hello friend"}).status_code == 200


def test_analyze_validation(client):
    assert client.post("/api/v1/analyze", json={"text": ""}).status_code == 400
    assert client.post("/api/v1/analyze", json={"text": 123}).status_code == 400
    assert client.post("/api/v1/analyze", data="not json").status_code == 400
    assert client.post("/api/v1/analyze", json={"text": "x" * 500}).status_code == 400


def test_image_ok(client):
    r = client.post("/api/v1/analyze-image", data={"file": (io.BytesIO(_png()), "a.png")},
                    content_type="multipart/form-data")
    assert r.status_code == 200 and r.json["extracted_text"] and r.json["is_bullying"]


def test_oversize_upload_rejected(client):
    big = io.BytesIO(b"0" * (2 * 1024 * 1024))
    r = client.post("/api/v1/analyze-image", data={"file": (big, "big.png")},
                    content_type="multipart/form-data")
    assert r.status_code == 413 and "too large" in r.json["error"].lower()


def test_report_pdf_and_markup_injection_safe(client):
    r = client.post("/api/v1/report", data={
        "date": "2026-01-01", "platform": "twitter",
        "description": "<b>unclosed <font>tag & stuff",
        "offensiveText": "you ugly stupid loser <script>alert(1)</script>"})
    assert r.status_code == 200 and r.data[:4] == b"%PDF"


def test_report_rejects_fake_image(client):
    r = client.post("/api/v1/report", data={"offensiveText": "hi", "image": (io.BytesIO(b"junk"), "x.png")},
                    content_type="multipart/form-data")
    assert r.status_code == 400


def test_security_headers_and_json_404(client):
    r = client.get("/nope")
    assert r.status_code == 404 and r.is_json
    assert r.headers["X-Content-Type-Options"] == "nosniff"


def test_rate_limit_enforced(cfg, analyzer):
    from cyberguard.config import Config
    from cyberguard.web import create_app
    c = create_app(Config(rate_limit="3 per minute", rate_limit_enabled=True), analyzer=analyzer).test_client()
    codes = [c.post("/api/v1/analyze", json={"text": "hi"}).status_code for _ in range(5)]
    assert codes[:3] == [200] * 3 and 429 in codes
