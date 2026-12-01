from pathlib import Path
from fractions import Fraction

import joblib
import numpy as np
import z3

from restricoes import criar_restricoes, criar_solver


PASTA_PROJETO = Path(__file__).resolve().parent.parent


def condicao_esquerda(atributo, limite):
    """
    Representa o corte da árvore considerando que o
    scikit-learn converte as entradas para float32.
    """
    inferior = np.float32(limite)

    if float(inferior) > limite:
        inferior = np.nextafter(
            inferior,
            np.float32(-np.inf),
        )

    superior = np.nextafter(
        inferior,
        np.float32(np.inf),
    )

    # Fronteira entre os dois números float32 vizinhos.
    fronteira = (
        Fraction.from_float(float(inferior))
        + Fraction.from_float(float(superior))
    ) / 2

    corte = z3.RealVal(
        f"{fronteira.numerator}/{fronteira.denominator}"
    )

    # No empate, o arredondamento escolhe a representação par.
    bits = int(np.asarray(inferior).view(np.uint32))

    if bits % 2 == 0:
        return atributo <= corte

    return atributo < corte


def construir_base(modelo):
    variaveis, restricoes, categorias = criar_restricoes(
        modelo
    )

    preprocessador = modelo.named_steps["preprocessador"]
    arvore = modelo.named_steps["arvore"]

    # Cada posição corresponde a uma entrada da árvore.
    entradas = [
        None
        for _ in preprocessador.get_feature_names_out()
    ]

    for nome, transformador, colunas in (
        preprocessador.transformers_
    ):
        if nome not in ("categoricas", "numericas"):
            continue

        posicao = preprocessador.output_indices_[nome].start

        if nome == "numericas":
            for coluna in colunas:
                entradas[posicao] = variaveis[coluna]
                posicao += 1

        else:
            if transformador.drop is not None:
                raise ValueError(
                    "Este código espera OneHotEncoder sem drop."
                )

            for coluna, opcoes in zip(
                colunas,
                transformador.categories_,
            ):
                for opcao in opcoes:
                    entradas[posicao] = z3.If(
                        variaveis[coluna]
                        == z3.StringVal(str(opcao)),
                        z3.RealVal(1),
                        z3.RealVal(0),
                    )

                    posicao += 1

    if any(entrada is None for entrada in entradas):
        raise ValueError(
            "Não foi possível mapear todas as entradas. "
            "Confira os nomes categoricas e numericas."
        )

    classificacao = z3.Int("loan_status")

    regras = [
        z3.Or(classificacao == 0, classificacao == 1)
    ]

    estrutura = arvore.tree_

    def percorrer(no, caminho):
        filho_esquerdo = estrutura.children_left[no]
        filho_direito = estrutura.children_right[no]

        # Em uma folha, os dois filhos são iguais.
        if filho_esquerdo == filho_direito:
            indice = int(
                np.argmax(estrutura.value[no].ravel())
            )

            classe = int(arvore.classes_[indice])

            regras.append(
                z3.Implies(
                    z3.And(*caminho),
                    classificacao == classe,
                )
            )

            return

        atributo = entradas[estrutura.feature[no]]

        esquerda = condicao_esquerda(
            atributo,
            float(estrutura.threshold[no]),
        )

        percorrer(
            filho_esquerdo,
            caminho + [esquerda],
        )

        percorrer(
            filho_direito,
            caminho + [z3.Not(esquerda)],
        )

    percorrer(0, [])

    return {
        "variaveis": variaveis,
        "restricoes": restricoes,
        "categorias": categorias,
        "classificacao": classificacao,
        "regras": regras,
    }


def adicionar_dados(solver, base, dados):
    for campo, valor in dados.items():
        if campo not in base["variaveis"]:
            raise ValueError(f"Campo desconhecido: {campo}")

        # None significa que a informação não foi fornecida.
        if valor is None:
            continue

        variavel = base["variaveis"][campo]

        if campo in base["categorias"]:
            if not isinstance(valor, str):
                raise ValueError(
                    f"{campo} deve receber uma categoria textual."
                )

            expressao = variavel == z3.StringVal(valor)

        else:
            if isinstance(valor, bool):
                raise ValueError(
                    f"{campo} deve receber um número."
                )

            try:
                numero = Fraction(str(valor))
            except (ValueError, ZeroDivisionError):
                raise ValueError(
                    f"Valor numérico inválido para {campo}."
                )

            if z3.is_int(variavel) and numero.denominator != 1:
                raise ValueError(
                    f"{campo} deve receber um número inteiro."
                )

            valor_z3 = z3.RealVal(
                f"{numero.numerator}/{numero.denominator}"
            )

            expressao = variavel == valor_z3

        solver.assert_and_track(
            expressao,
            z3.Bool(f"informado_{campo}"),
        )


def consultar_classe(solver, classificacao, classe):
    solver.push()

    try:
        solver.add(classificacao == classe)
        resultado = solver.check()

        if resultado == z3.unknown:
            raise RuntimeError(
                "Consulta inconclusiva: "
                + solver.reason_unknown()
            )

        return resultado == z3.sat

    finally:
        solver.pop()


def analisar_solicitacao(base, dados):
    solver = criar_solver(base["restricoes"])
    adicionar_dados(solver, base, dados)

    # Primeiro verifica os dados, sem as regras da árvore.
    consistencia = solver.check()

    if consistencia == z3.unknown:
        return {
            "situacao": "inconclusiva",
            "motivo": solver.reason_unknown(),
        }

    if consistencia == z3.unsat:
        return {
            "situacao": "dados_inconsistentes",
            "restricoes_envolvidas": [
                str(item)
                for item in solver.unsat_core()
            ],
        }

    # Agora inclui as decisões aprendidas pela árvore.
    solver.add(*base["regras"])

    try:
        aprovacao = consultar_classe(
            solver,
            base["classificacao"],
            0,
        )

        negacao = consultar_classe(
            solver,
            base["classificacao"],
            1,
        )

    except RuntimeError as erro:
        return {
            "situacao": "inconclusiva",
            "motivo": str(erro),
        }

    if aprovacao and negacao:
        faltantes = [
            campo
            for campo in base["variaveis"]
            if dados.get(campo) is None
            and campo != "loan_percent_income"
        ]

        return {
            "situacao": "informacoes_insuficientes",
            "aprovacao_possivel": True,
            "negacao_possivel": True,
            "campos_nao_informados": faltantes,
        }

    if aprovacao:
        return {"situacao": "aprovado"}

    if negacao:
        return {"situacao": "negado"}

    return {
        "situacao": "erro_de_modelagem",
        "motivo": (
            "Os dados são consistentes, mas a árvore "
            "não permitiu nenhuma classificação."
        ),
    }


def main():
    modelo = joblib.load(
        PASTA_PROJETO / "models" / "modelo.joblib"
    )

    base = construir_base(modelo)

    exemplos = [
        (
            "Informações parciais",
            {
                "person_age": 30,
                "person_income": 60000,
                "loan_amnt": 15000,
            },
        ),
        (
            "Renda negativa",
            {
                "person_income": -1000,
            },
        ),
        (
            "Relação empréstimo/renda incorreta",
            {
                "person_income": 60000,
                "loan_amnt": 15000,
                "loan_percent_income": 0.5,
            },
        ),
    ]

    for titulo, dados in exemplos:
        print(f"\n--- {titulo} ---")

        resultado = analisar_solicitacao(
            base,
            dados,
        )

        for campo, valor in resultado.items():
            print(f"{campo}: {valor}")


if __name__ == "__main__":
    main()