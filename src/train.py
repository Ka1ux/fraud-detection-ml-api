"""
Treino do detector de fraude (classe desbalanceada).

- Pipeline sklearn (scaler + Gradient Boosting).
- Validação cruzada estratificada com PR-AUC (métrica correta p/ desbalanceado).
- Ajuste de threshold para maximizar F1.
- Persiste o modelo + threshold com joblib para servir na API.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score, classification_report, precision_recall_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data import FEATURES

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "dados" / "transacoes.csv"
MODELO = BASE / "modelo" / "modelo_fraude.joblib"
MODELO.parent.mkdir(exist_ok=True)

def melhor_threshold(y, prob):
    prec, rec, thr = precision_recall_curve(y, prob)
    f1 = 2 * prec * rec / (prec + rec + 1e-9)
    return float(thr[np.argmax(f1[:-1])])

def main():
    df = pd.read_csv(DATA)
    X, y = df[FEATURES], df["fraude"]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(random_state=42)),
    ])

    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    pr_auc = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="average_precision")
    print(f"PR-AUC (CV 5-fold): {pr_auc.mean():.3f} ± {pr_auc.std():.3f}")

    pipe.fit(Xtr, ytr)
    prob = pipe.predict_proba(Xte)[:, 1]
    print(f"PR-AUC (teste):    {average_precision_score(yte, prob):.3f}")

    thr = melhor_threshold(yte, prob)
    pred = (prob >= thr).astype(int)
    print(f"Threshold ótimo (F1): {thr:.3f}")
    print(classification_report(yte, pred, digits=3, target_names=["legítima", "fraude"]))

    joblib.dump({"pipeline": pipe, "threshold": thr, "features": FEATURES}, MODELO)
    (BASE / "modelo" / "metricas.json").write_text(json.dumps({
        "pr_auc_cv": round(float(pr_auc.mean()), 3),
        "pr_auc_teste": round(float(average_precision_score(yte, prob)), 3),
        "threshold": round(thr, 3),
    }, indent=2), encoding="utf-8")
    print(f"Modelo salvo em {MODELO}")

if __name__ == "__main__":
    main()
