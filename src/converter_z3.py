from pathlib import Path

import joblib
import pandas as pd
from fractions import Fraction

from consultas import analisar_solicitacao, construir_base

PASTA_MODELOS = Path(__file__).resolve().parent.parent / "models"


def converter_arvore_para_z3(modelo):
    base = construir_base(modelo)
    base["quantidade_caminhos"] = modelo.named_steps["arvore"].get_n_leaves()
    return base


def prever_com_z3(modelo, estrutura, solicitacao):
    if len(solicitacao) != 1:
        raise ValueError("Informe exatamente uma solicitação por consulta.")
    dados = solicitacao.iloc[0].to_dict()
    faltantes = [k for k in modelo.feature_names_in_
                 if k != "loan_percent_income" and pd.isna(dados.get(k))]
    if faltantes:
        raise ValueError("Campos ausentes: " + ", ".join(faltantes))
    resultado = analisar_solicitacao(estrutura, dados)
    if resultado["situacao"] == "dados_inconsistentes":
        raise ValueError("Restrições em conflito: " + ", ".join(resultado["restricoes_envolvidas"]))
    if resultado["situacao"] not in ("aprovado", "negado"):
        raise RuntimeError(str(resultado))
    return int(resultado["situacao"] == "negado")


def main():
    caminho_modelo = PASTA_MODELOS / "modelo.joblib"
    caminho_teste = PASTA_MODELOS / "dados_teste.csv"

    modelo = joblib.load(caminho_modelo)
    dados_teste = pd.read_csv(caminho_teste)

    estrutura = converter_arvore_para_z3(modelo)

    print("\nConversão concluída!")
    print(
        "Caminhos convertidos:",
        estrutura["quantidade_caminhos"],
    )

    # Compara inicialmente os primeiros 100 registros.
    entradas = dados_teste.drop(
        columns=["loan_status"]
    ).head(100)

    comparados = 0
    rejeitados = 0

    divergencias = []

    for indice in range(len(entradas)):
        solicitacao = entradas.iloc[[indice]]

        # O CSV arredonda a proporção. Nas duas previsões, derive-a da renda e do valor.
        independentes = solicitacao.drop(columns=["loan_percent_income"])
        try:
            classe_z3 = prever_com_z3(modelo, estrutura, independentes)
        except ValueError:
            rejeitados += 1
            continue
        linha = independentes.iloc[0]
        proporcao = Fraction(str(linha["loan_amnt"])) / Fraction(str(linha["person_income"]))
        entrada = independentes.assign(loan_percent_income=float(proporcao))
        classe_arvore = int(modelo.predict(entrada[modelo.feature_names_in_])[0])
        comparados += 1
        if classe_arvore != classe_z3:
            divergencias.append(
                {
                    "registro": indice,
                    "arvore": classe_arvore,
                    "z3": classe_z3,
                }
            )

    print("\nRegistros comparados:", comparados)
    print("Registros fora dos domínios:", rejeitados)
    print("Divergências:", len(divergencias))

    if divergencias:
        print("\nConfira as diferenças:")
        for divergencia in divergencias:
            print(divergencia)
    else:
        print(
            "\nA árvore e o Z3 concordaram "
            "em todos os registros verificados."
        )


if __name__ == "__main__":
    main()