"""
API de scoring de fraude (FastAPI).

Carrega o modelo treinado e expõe:
  GET  /health   -> status
  POST /predict  -> recebe uma transação, devolve probabilidade + decisão

Rode:  uvicorn src.api:app --reload
Docs:  http://localhost:8000/docs
"""
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODELO = Path(__file__).resolve().parent.parent / "modelo" / "modelo_fraude.joblib"

app = FastAPI(title="Detector de Fraude", version="1.0.0")
_bundle = None

def carregar_modelo():
    """Carrega o modelo sob demanda (lazy) para os testes conseguirem mockar."""
    global _bundle
    if _bundle is None:
        if not MODELO.exists():
            raise RuntimeError("Modelo não encontrado. Rode 'python src/train.py' antes.")
        _bundle = joblib.load(MODELO)
    return _bundle

class Transacao(BaseModel):
    valor: float = Field(..., ge=0, examples=[350.0])
    hora: int = Field(..., ge=0, le=23, examples=[3])
    num_tentativas: int = Field(..., ge=0, examples=[4])
    distancia_km: float = Field(..., ge=0, examples=[120.0])
    idade_conta_dias: int = Field(..., ge=0, examples=[15])

class Predicao(BaseModel):
    probabilidade_fraude: float
    fraude: bool
    threshold: float

@app.get("/health")
def health():
    return {"status": "ok", "modelo_carregado": MODELO.exists()}

@app.post("/predict", response_model=Predicao)
def predict(t: Transacao):
    bundle = carregar_modelo()
    X = pd.DataFrame([t.model_dump()])[bundle["features"]]
    prob = float(bundle["pipeline"].predict_proba(X)[0, 1])
    thr = bundle["threshold"]
    return Predicao(probabilidade_fraude=round(prob, 4),
                    fraude=prob >= thr, threshold=round(thr, 4))
