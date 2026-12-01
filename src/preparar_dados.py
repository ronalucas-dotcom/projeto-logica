from pathlib import Path

import pandas as pd


# Localiza a pasta principal do projeto.
PASTA_PROJETO = Path(__file__).resolve().parent.parent

ARQUIVO_ORIGINAL = PASTA_PROJETO / "data" / "credit_risk_dataset.csv"
ARQUIVO_LIMPO = PASTA_PROJETO / "data" / "dados_limpos.csv"


def preparar_dados():
    # Lê o dataset original.
    dados = pd.read_csv(ARQUIVO_ORIGINAL)

    print("\nPRIMEIRAS LINHAS:")
    print(dados.head())

    print("\nINFORMAÇÕES DAS COLUNAS:")
    dados.info()

    print("\nVALORES AUSENTES POR COLUNA:")
    print(dados.isna().sum())

    print("\nQUANTIDADE POR CLASSE:")
    print(dados["loan_status"].value_counts())

    # Mostra as categorias presentes nas colunas de texto.
    print("\nCATEGORIAS:")

    for coluna in dados.select_dtypes(include="object").columns:
        print(coluna, dados[coluna].dropna().unique())

    # Remove registros com pelo menos um valor ausente.
    dados_limpos = dados.dropna().copy()

    print("\nREGISTROS ANTES DA LIMPEZA:", len(dados))
    print("REGISTROS DEPOIS DA LIMPEZA:", len(dados_limpos))

    # Salva sem criar uma coluna adicional de índice.
    dados_limpos.to_csv(ARQUIVO_LIMPO, index=False)

    print("\nArquivo salvo em:", ARQUIVO_LIMPO)


if __name__ == "__main__":
    preparar_dados()