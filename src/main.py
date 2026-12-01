from pathlib import Path
import json

import joblib
from google.genai.errors import APIError

from integrar_llm import (
    criar_cliente,
    interpretar_mensagem,
    explicar_resultado,
)
from consultas import (
    construir_base,
    analisar_solicitacao,
)
from explicar_decisao import (
    explicar_caminho,
    buscar_alternativa,
)
from otimizar_emprestimo import maximizar_emprestimo


PASTA_PROJETO = Path(__file__).resolve().parent.parent


def executar_acao(modelo, base, acao, dados):
    # Consulta de maior empréstimo.
    if acao == "maximizar":
        return maximizar_emprestimo(base, dados)

    # Analisa a solicitação com os dados disponíveis.
    analise = analisar_solicitacao(base, dados)

    if acao == "analisar":
        return analise

    # Só explica ou busca alternativa quando existe uma decisão.
    if analise["situacao"] not in ("aprovado", "negado"):
        return analise

    # As funções atuais de explicação e alternativa
    # precisam dos atributos independentes completos.
    faltantes = [
        campo
        for campo in base["variaveis"]
        if campo != "loan_percent_income"
        and dados.get(campo) is None
    ]

    if faltantes:
        return {
            "situacao": "informacoes_insuficientes",
            "decisao_ja_determinada": analise["situacao"],
            "campos_faltantes_para_esta_funcao": faltantes,
        }

    classe_arvore, caminho = explicar_caminho(
        modelo,
        dados,
    )

    classe_z3 = (
        0 if analise["situacao"] == "aprovado" else 1
    )

    if classe_arvore != classe_z3:
        raise RuntimeError(
            "A árvore e o Z3 divergiram. "
            "Confira a conversão antes de apresentar a explicação."
        )

    resultado = {
        "situacao": analise["situacao"],
        "condicoes_do_caminho": caminho,
    }

    if acao == "alternativa":
        if analise["situacao"] == "aprovado":
            resultado["mensagem"] = (
                "O pedido já foi aprovado pelo modelo."
            )
        else:
            resultado["alternativa"] = buscar_alternativa(
                base,
                dados,
            )

    return resultado


def mostrar_dados(dados):
    print(
        json.dumps(
            dados,
            ensure_ascii=False,
            indent=2,
        )
    )


def main():
    # Carrega o modelo e prepara as regras do Z3.
    try:
        modelo = joblib.load(
            PASTA_PROJETO / "models" / "modelo.joblib"
        )

        base = construir_base(modelo)
        cliente = criar_cliente()

    except (OSError, ValueError, RuntimeError) as erro:
        print("\nNão foi possível iniciar:", erro)
        return

    # Guarda os dados entre as mensagens.
    contexto = {}
    acao_anterior = "analisar"

    print("\nASSISTENTE DE ANÁLISE DE EMPRÉSTIMOS")
    print("Escreva sua solicitação em linguagem natural.")
    print("\nComandos disponíveis:")
    print("/dados - mostrar os dados guardados")
    print("/novo  - iniciar outra solicitação")
    print("/sair  - encerrar")

    while True:
        mensagem = input("\nVocê: ").strip()

        if not mensagem:
            continue

        comando = mensagem.lower()

        if comando == "/sair":
            print("Programa encerrado.")
            break

        if comando == "/novo":
            contexto = {}
            acao_anterior = "analisar"
            print("Nova solicitação iniciada.")
            continue

        if comando == "/dados":
            mostrar_dados(contexto)
            continue

        try:
            # 1. O Gemini interpreta a mensagem.
            interpretacao = interpretar_mensagem(
                cliente,
                mensagem,
                contexto,
                acao_anterior,
                base["categorias"],
            )

            if interpretacao.acao == "outro":
                print(
                    "\nAssistente: informe uma solicitação "
                    "ou pergunta sobre empréstimos."
                )
                continue

            # 2. Recupera apenas os atributos informados.
            atualizacoes = (
                interpretacao.atributos.model_dump(
                    exclude_none=True
                )
            )

            novos_dados = {
                **contexto,
                **atualizacoes,
            }

            # Se renda ou empréstimo mudou, descarta uma
            # relação antiga que não foi informada novamente.
            mudou_base = any(
                campo in atualizacoes
                for campo in (
                    "person_income",
                    "loan_amnt",
                )
            )

            if (
                mudou_base
                and "loan_percent_income" not in atualizacoes
            ):
                novos_dados.pop(
                    "loan_percent_income",
                    None,
                )

            # 3. Valida campos e tipos.
            # Na maximização, valor e relação serão recalculados.
            dados_para_validar = novos_dados

            if interpretacao.acao == "maximizar":
                dados_para_validar = {
                    campo: valor
                    for campo, valor in novos_dados.items()
                    if campo not in (
                        "loan_amnt",
                        "loan_percent_income",
                    )
                }

            validacao = analisar_solicitacao(
                base,
                dados_para_validar,
            )

            # Preserva os dados para complementações ou correções.
            contexto = novos_dados
            acao_anterior = interpretacao.acao

            print("\nDados interpretados:")
            mostrar_dados(contexto)

            # 4. Trata inconsistências e pedidos de esclarecimento.
            if validacao["situacao"] in (
                "dados_inconsistentes",
                "inconclusiva",
                "erro_de_modelagem",
            ):
                resultado = validacao

            elif interpretacao.esclarecimento:
                print(
                    "\nAssistente:",
                    interpretacao.esclarecimento,
                )
                continue

            else:
                # 5. Executa a função correspondente à pergunta.
                resultado = executar_acao(
                    modelo,
                    base,
                    acao_anterior,
                    contexto,
                )

            # 6. Mostra o resultado calculado para conferência.
            print("\nResultado calculado:")
            mostrar_dados(resultado)

            # 7. O Gemini explica o resultado recebido.
            try:
                resposta = explicar_resultado(
                    cliente,
                    resultado,
                )

                print("\nAssistente:", resposta)

            except (APIError, RuntimeError):
                print(
                    "\nA explicação em linguagem natural falhou. "
                    "O resultado calculado está disponível acima."
                )

        except APIError as erro:
            print("\nFalha na comunicação com o Gemini.")
            print("Código:", getattr(erro, "code", "não informado"))
            print("Detalhes:", str(erro))

        except (ValueError, RuntimeError) as erro:
            print("\nNão foi possível concluir:", erro)


if __name__ == "__main__":
    main()