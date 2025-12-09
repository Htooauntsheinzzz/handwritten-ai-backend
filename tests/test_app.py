import importlib
import sys
import types

import numpy as np
import pytest


@pytest.fixture
def app_module(monkeypatch):
    """
    Import the Flask app with heavy dependencies mocked so tests stay fast
    and do not require a real TensorFlow model.
    """
    import os

    real_exists = os.path.exists
    real_getmtime = os.path.getmtime

    def fake_exists(path):
        if "digit_model.h5" in str(path):
            return True
        return real_exists(path)

    def fake_getmtime(path):
        if "digit_model.h5" in str(path):
            return 0
        return real_getmtime(path)

    monkeypatch.setattr(os.path, "exists", fake_exists)
    monkeypatch.setattr(os.path, "getmtime", fake_getmtime)

    class DummyModel:
        def predict(self, array, verbose=0):
            return np.array(
                [[0.05, 0.05, 0.05, 0.6, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]],
                dtype=float,
            )

    dummy_keras = types.SimpleNamespace(
        models=types.SimpleNamespace(load_model=lambda path: DummyModel())
    )

    monkeypatch.setitem(sys.modules, "keras", dummy_keras)
    monkeypatch.setitem(sys.modules, "cv2", types.SimpleNamespace())

    pil_module = types.ModuleType("PIL")
    pil_module.Image = object
    monkeypatch.setitem(sys.modules, "PIL", pil_module)

    importlib.invalidate_caches()
    app_mod = importlib.import_module("app")
    app_mod.current_model = DummyModel()
    app_mod.model_modified = 0

    yield app_mod

    if "app" in sys.modules:
        del sys.modules["app"]


@pytest.fixture
def client(app_module):
    return app_module.app.test_client()


def test_home_route(client):
    resp = client.get("/")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["message"] == "Handwritten Digit Recognition API"
    assert "endpoints" in data


def test_health_check_reports_model_loaded(client):
    resp = client.get("/health")
    data = resp.get_json()
    assert resp.status_code == 200
    assert data["model_loaded"] is True
    assert data["status"] == "healthy"


def test_model_info_returns_metadata(client):
    resp = client.get("/model-info")
    data = resp.get_json()
    assert resp.status_code == 200
    assert data["success"] is True
    assert data["input_shape"] == [28, 28, 1]
    assert data["output_classes"] == 10


def test_predict_requires_image_payload(client):
    resp = client.post("/predict", json={})
    data = resp.get_json()
    assert resp.status_code == 400
    assert data["success"] is False
    assert "No image data provided" in data["error"]


def test_predict_uses_model_and_preprocess(monkeypatch, app_module, client):
    monkeypatch.setattr(
        app_module,
        "preprocess_image",
        lambda img: np.zeros((1, 28, 28, 1), dtype=np.float32),
    )

    resp = client.post("/predict", json={"image": "dummy"})
    data = resp.get_json()

    assert resp.status_code == 200
    assert data["success"] is True
    assert data["digit"] == 3
    assert data["confidence"] == pytest.approx(60.0)
    assert set(data["all_probabilities"].keys()) == {str(i) for i in range(10)}
