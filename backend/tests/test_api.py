import base64

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _post(content, content_type="image/png", filename="road.png"):
    return client.post(
        "/api/segment", files={"file": (filename, content, content_type)}
    )


# ---------- Health ----------
def test_health_endpoint_returns_ok():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


# ---------- Positive scenarios ----------
class TestSegmentSuccess:
    def test_valid_png_returns_result(self, road_with_pothole, to_png_bytes):
        response = _post(to_png_bytes(road_with_pothole))
        assert response.status_code == 200
        body = response.json()
        assert set(body) == {"crack_percent", "pothole_percent", "overlay_png_base64"}
        assert body["pothole_percent"] > 5

    def test_valid_jpeg_is_accepted(self, clean_road):
        _, buffer = cv2.imencode(".jpg", clean_road)
        response = _post(buffer.tobytes(), "image/jpeg", "road.jpg")
        assert response.status_code == 200

    def test_overlay_is_a_decodable_png(self, road_with_crack, to_png_bytes):
        body = _post(to_png_bytes(road_with_crack)).json()
        raw = base64.b64decode(body["overlay_png_base64"])
        decoded = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None
        assert decoded.shape == road_with_crack.shape

    def test_clean_road_reports_zero_damage(self, clean_road, to_png_bytes):
        body = _post(to_png_bytes(clean_road)).json()
        assert body["crack_percent"] == 0
        assert body["pothole_percent"] == 0


# ---------- Negative scenarios and input validation ----------
class TestSegmentRejections:
    @pytest.mark.parametrize(
        ("content_type", "filename"),
        [
            ("text/plain", "notes.txt"),
            ("application/pdf", "doc.pdf"),
            ("image/gif", "anim.gif"),
            ("application/octet-stream", "road.png"),
        ],
    )
    def test_unsupported_content_type_returns_415(self, content_type, filename):
        response = _post(b"anything", content_type, filename)
        assert response.status_code == 415

    def test_empty_file_returns_400(self):
        assert _post(b"").status_code == 400

    def test_corrupt_image_returns_400(self):
        response = _post(b"this is not image data")
        assert response.status_code == 400
        assert "valid image" in response.json()["detail"]

    def test_truncated_png_returns_400(self, clean_road, to_png_bytes):
        data = to_png_bytes(clean_road)
        assert _post(data[: len(data) // 4]).status_code == 400

    def test_file_over_10mb_returns_413(self):
        assert _post(b"\x00" * (10 * 1024 * 1024 + 2)).status_code == 413

    def test_missing_file_field_returns_422(self):
        assert client.post("/api/segment").status_code == 422

    def test_get_method_is_not_allowed(self):
        assert client.get("/api/segment").status_code == 405


# ---------- Security ----------
class TestSecurity:
    def test_malicious_filename_is_ignored(self, clean_road, to_png_bytes):
        response = _post(to_png_bytes(clean_road), filename="../../etc/passwd.png")
        assert response.status_code == 200

    def test_content_type_lie_is_caught_by_decoding(self):
        # claims to be a PNG but contains a script
        response = _post(b"<script>alert(1)</script>", "image/png", "evil.png")
        assert response.status_code == 400

    def test_error_responses_do_not_leak_internals(self):
        detail = _post(b"garbage").json()["detail"]
        assert "Traceback" not in detail
        assert "C:\\" not in detail

    def test_cors_allows_only_the_frontend_origin(self):
        allowed = client.options(
            "/api/segment",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
            },
        )
        blocked = client.options(
            "/api/segment",
            headers={
                "Origin": "http://evil.example",
                "Access-Control-Request-Method": "POST",
            },
        )
        origin = allowed.headers.get("access-control-allow-origin")
        assert origin == "http://localhost:5173"
        assert "access-control-allow-origin" not in blocked.headers
