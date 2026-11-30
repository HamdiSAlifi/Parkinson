from fastapi.testclient import TestClient

from src.api.main import app
from src.data_prep import feature_names, load_data

client = TestClient(app)


def test_health_and_version():
    assert client.get("/health").json() == {"status": "ok"}
    assert "version" in client.get("/version").json()


def test_predict():
    df = load_data()
    payload = df[feature_names(df)].iloc[0].to_dict()
    payload["sex"] = int(payload["sex"])
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    motor = response.json()["motor_UPDRS"]
    assert motor["lower"] <= motor["value"] <= motor["upper"]


def test_predict_rejects_missing_fields():
    assert client.post("/predict", json={"age": 60}).status_code == 422
