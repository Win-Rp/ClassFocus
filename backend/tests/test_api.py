from fastapi.testclient import TestClient

from app.database import init_db
from app.main import app


init_db()
client = TestClient(app)


def test_health_check():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_people_list():
    response = client.get("/api/people")
    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_camera_list():
    response = client.get("/api/cameras")
    assert response.status_code == 200
    assert "items" in response.json()
