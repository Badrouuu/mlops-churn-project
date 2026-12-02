from fastapi.testclient import TestClient
from src.app import app


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["model_loaded"] is True


def test_predict_high_risk():
    with TestClient(app) as client:
        payload = {
            "anciennete_mois": 2,
            "facture_mensuelle": 95.5,
            "appels_sav": 4,
            "type_contrat": "Mensuel",
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["churn_prediction"] == 1
        assert data["risque"] == "Eleve"


def test_predict_validation_error():
    with TestClient(app) as client:
        invalid_payload = {
            "anciennete_mois": 2,
            "facture_mensuelle": -50.0,
            "appels_sav": 4,
            "type_contrat": "Mensuel",
        }
        response = client.post("/predict", json=invalid_payload)
        assert response.status_code == 422