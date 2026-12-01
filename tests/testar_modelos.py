from pathlib import Path

import joblib
import pandas as pd


PASTA_PROJETO = Path(__file__).resolve().parent.parent

# Carrega o modelo já treinado.
modelo = joblib.load(
    PASTA_PROJETO / "models" / "modelo.joblib"
)

# Carrega os registros separados para teste.
dados_teste = pd.read_csv(
    PASTA_PROJETO / "models" / "dados_teste.csv"
)

# Seleciona o primeiro registro, mantendo o formato de tabela.
solicitacao = dados_teste.drop(
    columns=["loan_status"]
).iloc[[0]]

classe_real = int(dados_teste["loan_status"].iloc[0])

# Aplica o pré-processamento e faz a previsão.
classe_prevista = int(modelo.predict(solicitacao)[0])

print("\nDADOS DA SOLICITAÇÃO:")
print(solicitacao.to_string(index=False))

print("\nClasse registrada no dataset:", classe_real)
print("Classe prevista pela árvore:", classe_prevista)

if classe_prevista == 0:
    print("Resultado: APROVADO pelo modelo.")
else:
    print("Resultado: NEGADO pelo modelo.")