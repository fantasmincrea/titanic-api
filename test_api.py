"""ROL: QA/Tester — pruebas y validaciones de integración. Ejecutar con:  pytest -v"""
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

OK = {"Pclass": 3, "Sex": "female", "Age": 22, "SibSp": 0, "Parch": 0, "Fare": 8, "Embarked": "S"}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_formulario_se_sirve():
    r = client.get("/")
    assert r.status_code == 200 and "Titanic" in r.text


def test_prediccion_valida():
    r = client.post("/predict", json=OK)
    d = r.json()
    assert r.status_code == 200
    assert d["survived"] in (0, 1) and 0 <= d["probability"] <= 1


def test_mujer_1ra_clase_mas_probable_que_hombre_3ra():
    a = client.post("/predict", json={**OK, "Pclass": 1, "Sex": "female", "Fare": 80}).json()
    b = client.post("/predict", json={**OK, "Pclass": 3, "Sex": "male"}).json()
    assert a["probability"] > b["probability"]


def test_falta_una_variable():
    bad = {k: v for k, v in OK.items() if k != "Fare"}
    assert client.post("/predict", json=bad).status_code == 422


def test_edad_fuera_de_rango():
    assert client.post("/predict", json={**OK, "Age": 250}).status_code == 422


def test_categoria_invalida():
    assert client.post("/predict", json={**OK, "Embarked": "X"}).status_code == 422
    assert client.post("/predict", json={**OK, "Sex": "otro"}).status_code == 422
