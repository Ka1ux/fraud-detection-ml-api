"""Testes da API com o TestClient do FastAPI."""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from api import app

client = TestClient(app)

MODELO = Path(__file__).resolve().parent.parent / "modelo" / "modelo_fraude.joblib"
precisa_modelo = pytest.mark.skipif(
    not MODELO.exists(), reason="Modelo ausente — rode 'python src/train.py'."
)

TX_SUSPEITA = {"valor": 900, "hora": 3, "num_tentativas": 5,
               "distancia_km": 300, "idade_conta_dias": 5}
TX_NORMAL = {"valor": 40, "hora": 14, "num_tentativas": 1,
             "distancia_km": 3, "idade_conta_dias": 800}

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

def test_valida_entrada_invalida():

    ruim = dict(TX_NORMAL, hora=99)
    assert client.post("/predict", json=ruim).status_code == 422

@precisa_modelo
def test_predict_formato():
    r = client.post("/predict", json=TX_NORMAL)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["probabilidade_fraude"] <= 1.0
    assert isinstance(body["fraude"], bool)

@precisa_modelo
def test_suspeita_tem_prob_maior_que_normal():
    p_susp = client.post("/predict", json=TX_SUSPEITA).json()["probabilidade_fraude"]
    p_norm = client.post("/predict", json=TX_NORMAL).json()["probabilidade_fraude"]
    assert p_susp > p_norm
