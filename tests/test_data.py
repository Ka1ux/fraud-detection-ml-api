"""Teste da geração de dados de fraude (classe rara e desbalanceada)."""
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def test_dados_desbalanceados():
    r = subprocess.run([PY, "src/data.py"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    df = pd.read_csv(ROOT / "dados" / "transacoes.csv")
    taxa = df["fraude"].mean()
    assert len(df) > 5000
    assert set(df["fraude"].unique()) <= {0, 1}
    assert 0.01 < taxa < 0.15   # fraude é rara, mas existe
