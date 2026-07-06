# 🔐 Detecção de Fraude — Projeto ML Ponta-a-Ponta

![CI](https://github.com/Ka1ux/fraud-detection-ml-api/actions/workflows/ci.yml/badge.svg) ![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white) ![pytest](https://img.shields.io/badge/pytest-0A9EDC?logo=pytest&logoColor=white) ![License](https://img.shields.io/badge/License-MIT-green)

Projeto **pleno** de Ciência de Dados: um sistema completo de detecção de fraude
em transações de cartão, do dado bruto ao **modelo servido via API**, com
**testes automatizados**. Trata o desafio real de **classe desbalanceada**
(fraude ≈ 4% dos casos).

> Vaga alvo: **Cientista de Dados Pleno**

## 🎯 Problema
Fraude é rara e cara. Um bom detector precisa achar o máximo de fraudes sem
afogar o time de risco em falsos positivos — por isso a métrica correta aqui é
**PR-AUC** (precisão × recall), não acurácia.

## 🧰 Stack
`Python` · `scikit-learn` · `FastAPI` · `pydantic` · `pytest` · `joblib`

## 🏗️ Arquitetura
```
  data.py ─► transacoes.csv
     │
  train.py ─► pipeline (scaler + Gradient Boosting)
     │         ├─ validação cruzada estratificada (PR-AUC)
     │         ├─ ajuste de threshold p/ maximizar F1
     │         └─ persiste modelo_fraude.joblib + metricas.json
     │
  api.py  ─► FastAPI  ── POST /predict ──► {probabilidade, fraude, threshold}
     │                   GET  /health
  tests/  ─► pytest (TestClient) valida contrato e comportamento
```

## 📁 Estrutura
```
7-fraude-mlops/
├── src/
│   ├── data.py     # geração dos dados (fraude rara)
│   ├── train.py    # treino + validação + ajuste de threshold + persistência
│   └── api.py      # API FastAPI de scoring
├── tests/
│   └── test_api.py # testes de contrato e sanidade
├── modelo/         # modelo_fraude.joblib + metricas.json (gerados)
└── requirements.txt
```

## ▶️ Como rodar
```bash
pip install -r requirements.txt
python src/data.py            # gera os dados
python src/train.py           # treina e salva o modelo
uvicorn src.api:app --reload  # sobe a API  (docs em /docs)
pytest -q                     # roda os testes
```

Exemplo de chamada:
```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"valor":900,"hora":3,"num_tentativas":5,"distancia_km":300,"idade_conta_dias":5}'
# -> {"probabilidade_fraude": 0.87, "fraude": true, "threshold": 0.286}
```

## 📊 Resultados
- **PR-AUC (validação cruzada 5-fold):** ~0.67
- **PR-AUC (teste):** ~0.65
- Com o threshold otimizado por F1: **precisão ~0.64 / recall ~0.61** na classe
  fraude — muito acima da base de 4%.

## 🧠 Decisões técnicas (nível pleno)
- **Métrica:** PR-AUC em vez de acurácia/ROC, correta para eventos raros.
- **Threshold ajustável:** o corte de decisão é otimizado e persistido junto do
  modelo, permitindo recalibrar conforme o custo de falso negativo.
- **Contrato validado:** `pydantic` valida a entrada (ex.: hora 0–23) e retorna
  422 em dados inválidos — testado.
- **Reprodutibilidade:** sementes fixas e pipeline serializado com `joblib`.

## 💡 Próximos passos
- Rastreamento de experimentos (MLflow) e monitoramento de *data drift*.
- Containerização (Docker) e CI rodando os testes a cada push.

## 🧠 Habilidades demonstradas

- Modelagem de **classe desbalanceada** (métrica PR-AUC)
- Validação cruzada e **ajuste de threshold**
- Serviço de modelo via **API (FastAPI)**
- **Testes automatizados** (pytest)
- Persistência de modelo (joblib)

---

### 👤 Autor
**Kauã Barroso** — Estudante de Engenharia de Computação, focado em Dados e IA.

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/kau%C3%A3barroso/)
