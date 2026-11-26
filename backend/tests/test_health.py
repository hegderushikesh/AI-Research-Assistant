"""Tests for health-check endpoints and CORS configuration."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_root_health_check():
    """GET /health should return ok status and SQLite connectivity."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["database"] == "connected"
    assert data["llm"]["provider"] == "ollama"
    assert "model" in data["llm"]


def test_api_v1_health_check():
    """GET /api/v1/health should mirror the health payload."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["database"] == "connected"


def test_cors_allows_configured_frontend_origin():
    """CORS headers should allow requests from the Vite dev server origin."""
    response = client.options(
        "/api/v1/health",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"
