from pathlib import Path

import joblib
import z3


PASTA_PROJETO = Path(__file__).resolve().parent.parent


def criar_restricoes(modelo):
    # Cria as variáveis com seus nomes originais.
    variaveis = {
        "person_age": z3.Int("person_age"),
        "person_income": z3.Real("person_income"),
        "person_home_ownership": z3.String(
            "person_home_ownership"
        ),
        "person_emp_length": z3.Real("person_emp_length"),
        "loan_intent": z3.String("loan_intent"),
        "loan_grade": z3.String("loan_grade"),
        "loan_amnt": z3.Real("loan_amnt"),
        "loan_int_rate": z3.Real("loan_int_rate"),
        "loan_percent_income": z3.Real(
            "loan_percent_income"
        ),
        "cb_person_default_on_file": z3.String(
            "cb_person_default_on_file"
        ),
        "cb_person_cred_hist_length": z3.Int(
            "cb_person_cred_hist_length"
        ),
    }

    v = variaveis

    # Cada restrição recebe um nome para explicar inconsistências.
    restricoes = {
        "idade_entre_18_e_100": z3.And(
            v["person_age"] >= 18,
            v["person_age"] <= 100,
        ),
        "renda_positiva_e_limitada": z3.And(
            v["person_income"] > 0,
            v["person_income"] <= 10_000_000,
        ),
        "tempo_emprego_valido": z3.And(
            v["person_emp_length"] >= 0,
            v["person_emp_length"] <= v["person_age"] - 18,
        ),
        "emprestimo_positivo_e_limitado": z3.And(
            v["loan_amnt"] >= z3.RealVal("0.01"),
            v["loan_amnt"] <= 100_000,
        ),
        "taxa_juros_valida": z3.And(
            v["loan_int_rate"] >= 0,
            v["loan_int_rate"] <= 100,
        ),
        "historico_credito_valido": z3.And(
            v["cb_person_cred_hist_length"] >= 0,
            v["cb_person_cred_hist_length"]
            <= v["person_age"] - 18,
        ),
        "relacao_emprestimo_renda": (
            v["loan_percent_income"]
            * v["person_income"]
            == v["loan_amnt"]
        ),
    }

    # Recupera as categorias que o modelo aprendeu.
    preprocessador = modelo.named_steps["preprocessador"]

    codificador = (
        preprocessador.named_transformers_["categoricas"]
    )

    colunas_categoricas = next(
        colunas
        for nome, transformador, colunas
        in preprocessador.transformers_
        if nome == "categoricas"
    )

    categorias = {}

    for coluna, valores in zip(
        colunas_categoricas,
        codificador.categories_,
    ):
        categorias[coluna] = [
            str(valor) for valor in valores
        ]

        # A variável só pode assumir uma categoria conhecida.
        restricoes[f"categoria_valida_{coluna}"] = z3.Or(
            *[
                v[coluna] == z3.StringVal(valor)
                for valor in categorias[coluna]
            ]
        )

    return variaveis, restricoes, categorias


def criar_solver(restricoes):
    solver = z3.Solver()
    solver.set(timeout=10000)

    # Guarda os nomes para identificar restrições conflitantes.
    for nome, expressao in restricoes.items():
        solver.assert_and_track(
            expressao,
            z3.Bool(nome),
        )

    return solver


def mostrar_resultado(solver):
    resultado = solver.check()

    if resultado == z3.sat:
        print("Dados compatíveis com as restrições.")

    elif resultado == z3.unsat:
        print("Dados inconsistentes.")
        print("Restrições envolvidas no conflito:")

        for nome in solver.unsat_core():
            print("-", nome)

    else:
        print("Consulta inconclusiva.")
        print("Motivo:", solver.reason_unknown())


def main():
    modelo = joblib.load(
        PASTA_PROJETO / "models" / "modelo.joblib"
    )

    variaveis, restricoes, categorias = criar_restricoes(
        modelo
    )

    print("\nTESTE 1: RENDA NEGATIVA")
    solver = criar_solver(restricoes)
    solver.add(variaveis["person_income"] == -1000)
    mostrar_resultado(solver)

    print("\nTESTE 2: RELAÇÃO EMPRÉSTIMO/RENDA INCORRETA")
    solver = criar_solver(restricoes)

    solver.add(
        variaveis["person_income"] == 60000,
        variaveis["loan_amnt"] == 15000,
        variaveis["loan_percent_income"]
        == z3.RealVal("0.5"),
    )

    mostrar_resultado(solver)

    print("\nTESTE 3: RELAÇÃO EMPRÉSTIMO/RENDA CORRETA")
    solver = criar_solver(restricoes)

    solver.add(
        variaveis["person_income"] == 60000,
        variaveis["loan_amnt"] == 15000,
        variaveis["loan_percent_income"]
        == z3.RealVal("0.25"),
    )

    mostrar_resultado(solver)


if __name__ == "__main__":
    main()