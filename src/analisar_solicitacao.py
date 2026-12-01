from pathlib import Path
import math

import joblib
import pandas as pd

from converter_z3 import (
    converter_arvore_para_z3,
    prever_com_z3,
)


PASTA_PROJETO = Path(__file__).resolve().parent.parent


def ler_numero(mensagem, inteiro=False, positivo=False):
    """
    Solicita um número e repete a pergunta se ele for inválido.
    """
    while True:
        texto = input(mensagem).strip()

        try:
            # Aceita vírgula como separador decimal.
            valor = float(texto.replace(",", "."))

            if not math.isfinite(valor):
                print("Informe um número finito.")
                continue

            if positivo and valor <= 0:
                print("O valor precisa ser maior que zero.")
                continue

            if not positivo and valor < 0:
                print("O valor não pode ser negativo.")
                continue

            if inteiro:
                if not valor.is_integer():
                    print("Informe um número inteiro.")
                    continue

                return int(valor)

            return valor

        except ValueError:
            print(
                "Número inválido. "
                "Digite sem separador de milhar, como 60000."
            )


def obter_categorias(modelo):
    """
    Recupera as categorias aprendidas no treinamento.
    """
    preprocessador = modelo.named_steps["preprocessador"]

    codificador = (
        preprocessador.named_transformers_["categoricas"]
    )

    # Recupera a lista de colunas usada nesse transformador.
    colunas = next(
        colunas
        for nome, transformador, colunas
        in preprocessador.transformers_
        if nome == "categoricas"
    )

    return {
        coluna: categorias.tolist()
        for coluna, categorias in zip(
            colunas,
            codificador.categories_,
        )
    }


def escolher_categoria(mensagem, opcoes):
    """
    Mostra as categorias disponíveis e permite escolher pelo número.
    """
    print(f"\n{mensagem}")

    for indice, opcao in enumerate(opcoes, start=1):
        print(f"{indice} - {opcao}")

    while True:
        escolha = input("Digite o número da opção: ").strip()

        try:
            indice = int(escolha) - 1

            if 0 <= indice < len(opcoes):
                return opcoes[indice]

        except ValueError:
            pass

        print("Escolha uma das opções apresentadas.")


def coletar_solicitacao(categorias):
    print("\nANÁLISE DE EMPRÉSTIMO")
    print("Informe valores monetários sem separador de milhar.")
    print("Exemplo: digite 60000 para sessenta mil.")

    idade = ler_numero(
        "\nIdade em anos: ",
        inteiro=True,
        positivo=True,
    )

    renda = ler_numero(
        "Renda ANUAL: ",
        positivo=True,
    )

    tempo_emprego = ler_numero(
        "Tempo de emprego em anos: ",
    )

    valor_emprestimo = ler_numero(
        "Valor do empréstimo: ",
        positivo=True,
    )

    taxa_juros = ler_numero(
        "Taxa de juros, no formato do dataset "
        "(ex.: 12.5 para 12,5%): ",
    )

    historico_credito = ler_numero(
        "Tempo de histórico de crédito em anos: ",
        inteiro=True,
    )

    moradia = escolher_categoria(
        "Situação de moradia:",
        categorias["person_home_ownership"],
    )

    finalidade = escolher_categoria(
        "Finalidade do empréstimo:",
        categorias["loan_intent"],
    )

    classificacao_credito = escolher_categoria(
        "Classificação de crédito (loan_grade):",
        categorias["loan_grade"],
    )

    inadimplencia = escolher_categoria(
        "Histórico de inadimplência "
        "(N = não; Y = sim):",
        categorias["cb_person_default_on_file"],
    )

    # Verificações de coerência entre atributos.
    if tempo_emprego > idade:
        raise ValueError(
            "O tempo de emprego não pode ser maior que a idade."
        )

    if historico_credito > idade:
        raise ValueError(
            "O histórico de crédito não pode ser maior que a idade."
        )

    return {
        "person_age": idade,
        "person_income": renda,
        "person_home_ownership": moradia,
        "person_emp_length": tempo_emprego,
        "loan_intent": finalidade,
        "loan_grade": classificacao_credito,
        "loan_amnt": valor_emprestimo,
        "loan_int_rate": taxa_juros,
        "loan_percent_income": valor_emprestimo / renda,
        "cb_person_default_on_file": inadimplencia,
        "cb_person_cred_hist_length": historico_credito,
    }


def main():
    modelo = joblib.load(
        PASTA_PROJETO / "models" / "modelo.joblib"
    )

    estrutura = converter_arvore_para_z3(modelo)
    categorias = obter_categorias(modelo)

    try:
        dados = coletar_solicitacao(categorias)

        # Organiza as colunas na mesma ordem do treinamento.
        solicitacao = pd.DataFrame(
            [dados],
            columns=modelo.feature_names_in_,
        )

        resultado = prever_com_z3(
            modelo,
            estrutura,
            solicitacao,
        )

        print("\nDADOS ANALISADOS:")
        print(solicitacao.to_string(index=False))

        print(
            "\nRelação empréstimo/renda: "
            f"{dados['loan_percent_income']:.2%}"
        )

        if resultado == 0:
            print("\nRESULTADO: APROVADO pelo modelo.")
        else:
            print("\nRESULTADO: NEGADO pelo modelo.")

    except (ValueError, RuntimeError) as erro:
        print(f"\nNão foi possível concluir a análise: {erro}")


if __name__ == "__main__":
    main()