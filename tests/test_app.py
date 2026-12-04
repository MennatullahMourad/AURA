import importlib

import pytest


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("AURA_DB_PATH", str(tmp_path / "app.db"))
    monkeypatch.setenv("AURA_SECRET_KEY", "test")
    import database
    importlib.reload(database)
    import app as app_module
    app_module = importlib.reload(app_module)
    from aura_core import inference
    monkeypatch.setattr(inference, "predict_questionnaire",
                        lambda *a, **k: {"final_prob": 80.0, "risk_level": "Very High", "q_score": 8})
    app_module.app.config["TESTING"] = True
    c = app_module.app.test_client()
    c.post("/register", data={"fname": "A", "lname": "B", "email": "p@x.com",
                              "password": "password1", "child_name": "Kid",
                              "dob": "2020-05-05", "gender": "male"})
    return c


def test_pages_render(client):
    for page in ["/dashboard", "/questionnaire", "/eye-tracking", "/results", "/chatbot"]:
        assert client.get(page).status_code == 200, page


def test_questionnaire_then_fusion(client):
    client.get("/questionnaire")
    r = client.post("/api/predict/questionnaire", json={f"A{i}": 1 for i in range(1, 11)})
    assert r.get_json()["result"]["final_prob"] == 80.0
    # forged client-side scores are ignored
    f = client.post("/api/predict/fusion", json={"model1_prob": 1, "model3_prob": 1}).get_json()
    assert f["success"] and f["result"]["final_prob"] == 80.0
    assert client.get("/api/session-info").get_json()["all_results"][0]["final_prob"] == 80.0


def test_missing_model_returns_503(client, monkeypatch):
    from aura_core import inference

    def missing(*a, **k):
        raise inference.ModelNotAvailable("missing")
    monkeypatch.setattr(inference, "predict_questionnaire", missing)
    client.get("/questionnaire")
    assert client.post("/api/predict/questionnaire", json={}).status_code == 503


def test_api_requires_login(tmp_path, monkeypatch, client):
    client.get("/logout")
    assert client.post("/api/predict/fusion").status_code == 401
    assert client.get("/dashboard").status_code == 302


def test_bad_registration_rejected(client):
    client.get("/logout")
    r = client.post("/register", data={"fname": "A", "lname": "B", "email": "q@x.com",
                                       "password": "short", "child_name": "K",
                                       "dob": "2020-01-01", "gender": "male"})
    assert b"at least 8" in r.data
