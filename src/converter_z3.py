from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import z3

from sklearn.tree import _tree


PASTA_PROJETO = Path(__file__).resolve().parent.parent
PASTA_MODELOS = PASTA_PROJETO / "models"


def numero_exato(valor):
    """
    Representa no Z3 o valor exato de um número armazenado em Python,
    sem arredondar seus dígitos.
    """
    numerador, denominador = float(valor).as_integer_ratio()

    return z3.RealVal(f"{numerador}/{denominador}")


def converter_arvore_para_z3(modelo):
    """
    Percorre todos os caminhos da árvore e cria uma implicação
    para cada folha.
    """
    preprocessador = modelo.named_steps["preprocessador"]
    classificador = modelo.named_steps["arvore"]

    arvore = classificador.tree_
    nomes = preprocessador.get_feature_names_out().tolist()

    # Uma variável para cada atributo após o pré-processamento.
    variaveis = [
        z3.Real(f"atributo_{indice}")
        for indice in range(len(nomes))
    ]

    classificacao = z3.Int("loan_status")

    regras = [
        z3.Or(classificacao == 0, classificacao == 1)
    ]

    quantidade_caminhos = 0

    def percorrer(no, condicoes):
        nonlocal quantidade_caminhos

        # Um nó sem atributo de divisão é uma folha.
        if arvore.feature[no] == _tree.TREE_UNDEFINED:
            indice_classe = int(
                np.argmax(arvore.value[no].ravel())
            )

            classe = int(
                classificador.classes_[indice_classe]
            )

            regra = z3.Implies(
                z3.And(*condicoes),
                classificacao == classe,
            )

            regras.append(regra)
            quantidade_caminhos += 1
            return

        # Identifica qual atributo é examinado neste nó.
        indice_atributo = arvore.feature[no]
        atributo = variaveis[indice_atributo]

        # Usa o limite original da árvore, sem arredondamento.
        limite = numero_exato(arvore.threshold[no])

        # Ramo esquerdo: atributo <= limite.
        percorrer(
            arvore.children_left[no],
            condicoes + [atributo <= limite],
        )

        # Ramo direito: atributo > limite.
        percorrer(
            arvore.children_right[no],
            condicoes + [atributo > limite],
        )

    # O nó 0 é a raiz da árvore.
    percorrer(0, [])

    return {
        "variaveis": variaveis,
        "classificacao": classificacao,
        "regras": regras,
        "nomes": nomes,
        "quantidade_caminhos": quantidade_caminhos,
    }


def prever_com_z3(modelo, estrutura, solicitacao):
    """
    Recebe uma tabela com exatamente uma solicitação completa.
    Aplica o pré-processamento e consulta as regras no Z3.
    """
    if len(solicitacao) != 1:
        raise ValueError(
            "Informe exatamente uma solicitação por consulta."
        )

    preprocessador = modelo.named_steps["preprocessador"]

    valores = preprocessador.transform(solicitacao)

    # A árvore do scikit-learn trabalha com entradas float32.
    # Aplicamos a mesma conversão antes de fixar os valores no Z3.
    valores = np.asarray(valores, dtype=np.float32)[0]

    if not np.isfinite(valores).all():
        raise ValueError(
            "A solicitação contém valores numéricos inválidos."
        )

    solver = z3.Solver()
    solver.set(timeout=10000)

    solver.add(*estrutura["regras"])

    # Fixa cada atributo no valor recebido.
    for variavel, valor in zip(
        estrutura["variaveis"],
        valores,
    ):
        solver.add(variavel == numero_exato(valor))

    resultado = solver.check()

    if resultado == z3.unsat:
        raise ValueError(
            "Não existe classificação compatível com esses dados."
        )

    if resultado == z3.unknown:
        raise RuntimeError(
            f"Consulta inconclusiva: {solver.reason_unknown()}"
        )

    classificacao = estrutura["classificacao"]

    classe = solver.model().eval(
        classificacao
    ).as_long()

    # Confere se outra classificação também seria possível.
    solver.add(classificacao != classe)

    verificacao = solver.check()

    if verificacao == z3.sat:
        raise RuntimeError(
            "A conversão permitiu duas classificações "
            "para a mesma solicitação."
        )

    if verificacao == z3.unknown:
        raise RuntimeError(
            "Não foi possível confirmar uma classificação única."
        )

    return classe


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

    previsoes_arvore = modelo.predict(entradas)

    divergencias = []

    for indice in range(len(entradas)):
        solicitacao = entradas.iloc[[indice]]

        classe_arvore = int(previsoes_arvore[indice])

        classe_z3 = prever_com_z3(
            modelo,
            estrutura,
            solicitacao,
        )

        if classe_arvore != classe_z3:
            divergencias.append(
                {
                    "registro": indice,
                    "arvore": classe_arvore,
                    "z3": classe_z3,
                }
            )

    print("\nRegistros comparados:", len(entradas))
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