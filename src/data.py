"""Gera transações de cartão com fraude rara (~2%) — problema desbalanceado."""
import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(2025)
N = 30000
DATA = Path(__file__).resolve().parent.parent / "dados"
DATA.mkdir(exist_ok=True)

FEATURES = ["valor", "hora", "num_tentativas", "distancia_km", "idade_conta_dias"]

def gerar():
    valor = RNG.gamma(2, 80, N).round(2)
    hora = RNG.integers(0, 24, N)
    tentativas = RNG.poisson(1, N)
    distancia = RNG.exponential(30, N).round(1)
    idade_conta = RNG.integers(1, 2000, N)

    score = (
        -9.0
        + 0.012 * valor
        + 2.4 * ((hora < 6) | (hora >= 23))
        + 1.8 * tentativas
        + 0.035 * distancia
        - 0.0035 * idade_conta
        + RNG.normal(0, 0.25, N)
    )
    prob = 1 / (1 + np.exp(-score))
    fraude = (RNG.random(N) < prob).astype(int)

    df = pd.DataFrame({
        "valor": valor, "hora": hora, "num_tentativas": tentativas,
        "distancia_km": distancia, "idade_conta_dias": idade_conta,
        "fraude": fraude,
    })
    df.to_csv(DATA / "transacoes.csv", index=False)
    print(f"Gerado: {N} transações | fraude = {fraude.mean():.2%}")
    return df

if __name__ == "__main__":
    gerar()
