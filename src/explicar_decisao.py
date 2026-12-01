from pathlib import Path
from fractions import Fraction

import json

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


def explicar_dados_parciais(base, dados, situacao):
    """Identifica dados que, juntos, tornam impossível a classe oposta."""
    solver = criar_solver(base["restricoes"])
    solver.add(*base["regras"])
    adicionar_dados(solver, base, dados)
    solver.add(base["classificacao"] == (1 if situacao == "aprovado" else 0))
    resultado = solver.check()
    if resultado != z3.unsat:
        raise RuntimeError("Não foi possível confirmar a justificativa da decisão.")
    nucleo = {str(item) for item in solver.unsat_core()}
    return {
        "dados_suficientes": {
            campo: valor for campo, valor in dados.items()
            if f"informado_{campo}" in nucleo
        },
        "justificativa": "Com esses dados e as regras da árvore, a classificação oposta é impossível.",
    }


def valor_da_solucao(valor):
    if z3.is_string_value(valor):
        return valor.as_string()
    if z3.is_int_value(valor):
        return valor.as_long()
    fracao = valor.as_fraction()
    decimal = valor.as_decimal(20)
    return str(fracao) if decimal.endswith("?") else decimal


def buscar_alternativa(base, dados):
    """Testa mudanças individuais e, se necessário, mudanças combinadas."""
    independentes = {
        campo: valor for campo, valor in dados.items()
        if campo != "loan_percent_income" and valor is not None
    }
    solver = criar_solver(base["restricoes"])
    solver.add(*base["regras"], base["classificacao"] == 0)
    variaveis = base["variaveis"]
    # Prefere manter o pedido original quando a redução não resolve.
    campos = sorted(independentes, key=lambda campo: campo != "loan_amnt")
    tentativas = [{campo} for campo in campos] + [set(campos)]
    for indice, livres in enumerate(tentativas):
        solver.push()
        fixos = {k: v for k, v in independentes.items() if k not in livres}
        adicionar_dados(solver, base, fixos)
        if "loan_amnt" not in fixos:
            solver.add(z3.IsInt(variaveis["loan_amnt"] * 100))
        if indice == 0 and livres == {"loan_amnt"}:
            solver.add(variaveis["loan_amnt"] < z3.RealVal(str(independentes["loan_amnt"])))
        estado = solver.check()
        if estado == z3.sat:
            modelo = solver.model()
            alternativa = {
                campo: fixos[campo] if campo in fixos else
                valor_da_solucao(modelo.eval(var, model_completion=True))
                for campo, var in variaveis.items() if campo != "loan_percent_income"
            }
            break
        motivo = solver.reason_unknown() if estado == z3.unknown else None
        solver.pop()
    else:
        if motivo:
            return {"situacao": "inconclusiva", "motivo": motivo}
        return {"situacao": "sem_alternativa"}

    confirmacao = analisar_solicitacao(base, alternativa)
    if confirmacao["situacao"] != "aprovado":
        return {"situacao": "erro_de_verificacao", "detalhes": confirmacao}

    alteracoes = {}
    for campo, original in independentes.items():
        novo = alternativa[campo]
        igual = (original == novo if campo in base["categorias"]
                 else Fraction(str(original)) == Fraction(str(novo)))
        if not igual:
            alteracoes[campo] = {"antes": original, "depois": novo}

    if dados.get("loan_percent_income") is not None:
        proporcao = Fraction(str(alternativa["loan_amnt"])) / Fraction(str(alternativa["person_income"]))
        if proporcao != Fraction(str(dados["loan_percent_income"])):
            alteracoes["loan_percent_income"] = {
                "antes": dados["loan_percent_income"], "depois": str(proporcao)
            }

    return {
        "situacao": "alternativa_encontrada",
        "alteracoes": alteracoes,
        "hipoteses_para_campos_ausentes": {
            k: v for k, v in alternativa.items() if k not in independentes
        },
        "dados": alternativa,
        "valor_original": dados.get("loan_amnt"),
        "novo_valor": alternativa["loan_amnt"],
    }


def explicar_decisao(modelo, base, dados, situacao, incluir_alternativa):
    # Com dados parciais, justifica a decisão por consequência lógica.
    faltantes = [
        campo
        for campo in base["variaveis"]
        if campo != "loan_percent_income"
        and dados.get(campo) is None
    ]

    resultado = {"situacao": situacao}
    if faltantes:
        resultado.update(explicar_dados_parciais(base, dados, situacao))
    else:
        classe, caminho = explicar_caminho(modelo, dados)
        if classe != (0 if situacao == "aprovado" else 1):
            raise RuntimeError("A árvore e o Z3 divergiram.")
        resultado["condicoes_do_caminho"] = caminho

    if incluir_alternativa:
        if situacao == "aprovado":
            resultado["mensagem"] = (
                "O pedido já foi aprovado pelo modelo."
            )
        else:
            resultado["alternativa"] = buscar_alternativa(
                base,
                dados,
            )

    return resultado


def explicar_e_buscar(modelo, base, dados):
    resultado = analisar_solicitacao(base, dados)
    if resultado["situacao"] in ("aprovado", "negado"):
        resultado = explicar_decisao(modelo, base, dados, resultado["situacao"], True)
    print(json.dumps(resultado, ensure_ascii=False, indent=2))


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