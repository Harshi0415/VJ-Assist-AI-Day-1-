
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_active_model_endpoint():
    response = client.get("/models/active")

    assert response.status_code == 200
    assert "active_version" in response.json()


def test_model_versions_endpoint():
    response = client.get("/models/versions")

    assert response.status_code == 200
    assert "versions" in response.json()


def test_batch_prediction():
    response = client.post(
        "/predict/batch",
        json={
            "texts": [
                "Unable to login to my account",
                "Payment failed during checkout"
            ]
        }
    )

    assert response.status_code == 200
    assert response.json()["total_tickets"] == 2
    assert response.json()["successful_predictions"] == 2


def test_empty_batch():
    response = client.post(
        "/predict/batch",
        json={"texts": []}
    )

    assert response.status_code == 400
