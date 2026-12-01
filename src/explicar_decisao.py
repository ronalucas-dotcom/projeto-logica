from pathlib import Path
from fractions import Fraction

import joblib
import pandas as pd
import z3

from consultas import (
    construir_base,
    adicionar_dados,
    analisar_solicitacao,
)
from restricoes import criar_solver


PASTA_PROJETO = Path(__file__).resolve().parent.parent


def verificar_campos(base, dados):
    # A relação empréstimo/renda será calculada automaticamente.
    obrigatorios = [
        campo
        for campo in base["variaveis"]
        if campo != "loan_percent_income"
    ]

    faltantes = [
        campo
        for campo in obrigatorios
        if dados.get(campo) is None
    ]

    if faltantes:
        raise ValueError(
            "Para explicar um pedido completo, informe: "
            + ", ".join(faltantes)
        )


def explicar_caminho(modelo, dados):
    """
    Retorna as condições do caminho percorrido pela árvore.
    Os valores exibidos são apenas para leitura.
    """
    preparados = dados.copy()

    renda = Fraction(str(dados["person_income"]))
    emprestimo = Fraction(str(dados["loan_amnt"]))

    preparados["loan_percent_income"] = float(
        emprestimo / renda
    )

    tabela = pd.DataFrame(
        [preparados],
        columns=modelo.feature_names_in_,
    )

    preprocessador = modelo.named_steps["preprocessador"]
    arvore = modelo.named_steps["arvore"]

    valores = preprocessador.transform(tabela)

    nomes = preprocessador.get_feature_names_out()

    caminho = arvore.decision_path(valores)
    folha = int(arvore.apply(valores)[0])

    explicacao = []

    for no in caminho.indices:
        if no == folha:
            continue

        indice = arvore.tree_.feature[no]
        limite = arvore.tree_.threshold[no]

        # Usa a mesma conversão numérica aplicada pela árvore.
        valor = valores[0, indice].astype("float32")

        operador = "<=" if valor <= limite else ">"

        explicacao.append(
            f"{nomes[indice]}: "
            f"{float(valor):.6g} {operador} {limite:.6g}"
        )

    classe = int(modelo.predict(tabela)[0])

    return classe, explicacao


def buscar_alternativa(base, dados):
    """
    Procura um empréstimo menor que seja aprovado.
    Mantém todos os demais atributos independentes fixos.
    """
    solver = criar_solver(base["restricoes"])

    solver.add(*base["regras"])

    # Não fixa o empréstimo nem sua relação com a renda.
    dados_fixos = {
        campo: valor
        for campo, valor in dados.items()
        if campo not in (
            "loan_amnt",
            "loan_percent_income",
        )
    }

    adicionar_dados(solver, base, dados_fixos)

    v = base["variaveis"]

    # Representa o valor em centavos inteiros.
    centavos = z3.Int("alternativa_centavos")

    solver.add(
        centavos >= 1,
        v["loan_amnt"] == z3.ToReal(centavos) / 100,
    )

    original = Fraction(str(dados["loan_amnt"]))

    valor_original = z3.RealVal(
        f"{original.numerator}/{original.denominator}"
    )

    solver.add(
        v["loan_amnt"] < valor_original,
        base["classificacao"] == 0,
    )

    resultado = solver.check()

    if resultado == z3.unknown:
        return {
            "situacao": "inconclusiva",
            "motivo": solver.reason_unknown(),
        }

    if resultado == z3.unsat:
        return {
            "situacao": "sem_alternativa",
            "mensagem": (
                "Não existe empréstimo menor aprovado "
                "mantendo os demais dados e os domínios adotados."
            ),
        }

    solucao = solver.model()

    quantidade_centavos = solucao.eval(
        centavos
    ).as_long()

    # Mantém o valor monetário exato como texto decimal.
    novo_valor = (
        f"{quantidade_centavos // 100}."
        f"{quantidade_centavos % 100:02d}"
    )

    alternativa = dados_fixos.copy()
    alternativa["loan_amnt"] = novo_valor

    # Confirma a alternativa usando a consulta principal.
    confirmacao = analisar_solicitacao(
        base,
        alternativa,
    )

    if confirmacao["situacao"] != "aprovado":
        return {
            "situacao": "erro_de_verificacao",
            "detalhes": confirmacao,
        }

    return {
        "situacao": "alternativa_encontrada",
        "valor_original": str(dados["loan_amnt"]),
        "novo_valor": novo_valor,
        "dados": alternativa,
    }


def explicar_e_buscar(modelo, base, dados):
    verificar_campos(base, dados)

    resultado = analisar_solicitacao(base, dados)

    print("\nRESULTADO DA ANÁLISE:")
    print(resultado)

    if  [resultado["situacao"] not in ("aprovado", "negado")]:
        return

    classe, caminho = explicar_caminho(
        modelo,
        dados,
    )

    classe_esperada = (
        0 if resultado["situacao"] == "aprovado" else 1
    )

    if classe != classe_esperada:
        raise RuntimeError(
            "A árvore e o Z3 divergiram. "
            "Confira a conversão antes de apresentar uma explicação."
        )

    print("\nCONDIÇÕES QUE LEVARAM À DECISÃO:")

    for condicao in caminho:
        print("-", condicao)

    if resultado["situacao"] == "aprovado":
        print("\nO pedido já foi aprovado pelo modelo.")
        return

    print("\nBUSCANDO UM EMPRÉSTIMO MENOR...")

    alternativa = buscar_alternativa(base, dados)

    if alternativa["situacao"] == "alternativa_encontrada":
        print(
            "\nUma alternativa aprovada é solicitar:",
            alternativa["novo_valor"],
        )
        print("Os demais dados foram mantidos.")

    else:
        print(alternativa)


def main():
    modelo = joblib.load(
        PASTA_PROJETO / "models" / "modelo.joblib"
    )

    base = construir_base(modelo)

    dados = {
        "person_age": 30,
        "person_income": 60000,
        "person_home_ownership": "RENT",
        "person_emp_length": 5,
        "loan_intent": "PERSONAL",
        "loan_grade": "D",
        "loan_amnt": 30000,
        "loan_int_rate": 18,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 8,
    }

    try:
        explicar_e_buscar(modelo, base, dados)

    except (ValueError, RuntimeError) as erro:
        print("\nErro:", erro)


if __name__ == "__main__":
    main()