from pathlib import Path

import joblib
import z3

from consultas import (
    construir_base,
    adicionar_dados,
    analisar_solicitacao,
)
from restricoes import criar_solver


PASTA_PROJETO = Path(__file__).resolve().parent.parent

# Mesmo limite de empréstimo adotado em restricoes.py.
LIMITE_CENTAVOS = 100_000 * 100


def verificar(solver):
    resultado = solver.check()

    if resultado == z3.unknown:
        raise RuntimeError(
            "Consulta inconclusiva: "
            + solver.reason_unknown()
        )

    return resultado


def existe_aprovacao_a_partir_de(solver, centavos, minimo):
    """
    Verifica se existe ALGUM valor aprovado maior ou igual
    ao mínimo informado.
    """
    solver.push()

    try:
        solver.add(centavos >= minimo)
        return verificar(solver) == z3.sat

    finally:
        solver.pop()


def maximizar_emprestimo(base, dados):
    # O valor e a relação empréstimo/renda serão recalculados.
    dados_fixos = {
        campo: valor
        for campo, valor in dados.items()
        if campo not in (
            "loan_amnt",
            "loan_percent_income",
        )
    }

    obrigatorios = [
        campo
        for campo in base["variaveis"]
        if campo not in (
            "loan_amnt",
            "loan_percent_income",
        )
    ]

    faltantes = [
        campo
        for campo in obrigatorios
        if dados_fixos.get(campo) is None
    ]

    if faltantes:
        return {
            "situacao": "informacoes_insuficientes",
            "campos_faltantes": faltantes,
        }

    solver = criar_solver(base["restricoes"])

    adicionar_dados(
        solver,
        base,
        dados_fixos,
    )

    # Primeiro verifica se os dados pessoais e da operação
    # admitem algum empréstimo válido.
    if verificar(solver) == z3.unsat:
        return {
            "situacao": "dados_inconsistentes",
            "restricoes_envolvidas": [
                str(item)
                for item in solver.unsat_core()
            ],
        }

    solver.add(*base["regras"])

    centavos = z3.Int("emprestimo_maximo_centavos")

    solver.add(
        centavos >= 1,
        centavos <= LIMITE_CENTAVOS,
        base["variaveis"]["loan_amnt"]
        == z3.ToReal(centavos) / 100,
        base["classificacao"] == 0,
    )

    # Antes de maximizar, verifica se alguma aprovação existe.
    if verificar(solver) == z3.unsat:
        return {
            "situacao": "sem_emprestimo_aprovado",
            "mensagem": (
                "Nenhum valor permitido foi aprovado "
                "com os demais dados mantidos."
            ),
        }

    inferior = 1
    superior = LIMITE_CENTAVOS

    # Busca binária sobre a existência de aprovação
    # a partir de um valor mínimo.
    while inferior < superior:
        meio = (inferior + superior + 1) // 2

        if existe_aprovacao_a_partir_de(
            solver,
            centavos,
            meio,
        ):
            inferior = meio

        else:
            superior = meio - 1

    maximo_centavos = inferior

    # Confirma que o valor encontrado é aprovado.
    solver.push()

    try:
        solver.add(centavos == maximo_centavos)

        if verificar(solver) != z3.sat:
            raise RuntimeError(
                "O valor máximo encontrado não foi confirmado."
            )

    finally:
        solver.pop()

    # Confirma que nenhum valor maior é aprovado.
    solver.push()

    try:
        solver.add(centavos > maximo_centavos)

        if verificar(solver) != z3.unsat:
            raise RuntimeError(
                "Não foi possível confirmar a maximalidade."
            )

    finally:
        solver.pop()

    valor = (
        f"{maximo_centavos // 100}."
        f"{maximo_centavos % 100:02d}"
    )

    solicitacao = dados_fixos.copy()
    solicitacao["loan_amnt"] = valor

    # Confere também pela função principal de análise.
    confirmacao = analisar_solicitacao(
        base,
        solicitacao,
    )

    if confirmacao["situacao"] != "aprovado":
        raise RuntimeError(
            "A análise principal não confirmou o valor encontrado: "
            + str(confirmacao)
        )

    return {
        "situacao": "maximo_encontrado",
        "valor_maximo": valor,
        "maximalidade_confirmada": True,
        "limite_pesquisado": "100000.00",
        "dados_da_solicitacao": solicitacao,
    }


def main():
    modelo = joblib.load(
        PASTA_PROJETO / "models" / "modelo.joblib"
    )

    base = construir_base(modelo)

    # Não informe o valor do empréstimo:
    # é justamente o que o sistema vai procurar.
    dados = {
        "person_age": 30,
        "person_income": 60000,
        "person_home_ownership": "RENT",
        "person_emp_length": 5,
        "loan_intent": "PERSONAL",
        "loan_grade": "A",
        "loan_int_rate": 10,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 8,
    }

    try:
        resultado = maximizar_emprestimo(base, dados)

        print("\nRESULTADO DA OTIMIZAÇÃO:")

        for campo, valor in resultado.items():
            print(f"{campo}: {valor}")

    except (ValueError, RuntimeError) as erro:
        print("\nNão foi possível concluir:", erro)


if __name__ == "__main__":
    main()