from pathlib import Path
from fractions import Fraction
import sys
import unittest

import joblib
import numpy as np
import pandas as pd
import z3


PASTA_PROJETO = Path(__file__).resolve().parent.parent

# Permite importar os arquivos da pasta src.
sys.path.insert(0, str(PASTA_PROJETO / "src"))

from consultas import (
    construir_base,
    analisar_solicitacao,
    adicionar_dados,
    condicao_esquerda,
)
from restricoes import criar_solver
from otimizar_emprestimo import maximizar_emprestimo


class TestarSistema(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.modelo = joblib.load(
            PASTA_PROJETO / "models" / "modelo.joblib"
        )

        cls.base = construir_base(cls.modelo)

        cls.dados_teste = pd.read_csv(
            PASTA_PROJETO / "models" / "dados_teste.csv"
        )

        cls.casos_validos = []

        # Seleciona até 100 entradas válidas nos domínios adotados.
        for _, linha in cls.dados_teste.head(300).iterrows():
            dados = linha.drop(
                labels=["loan_status", "loan_percent_income"]
            ).to_dict()

            resultado = analisar_solicitacao(
                cls.base,
                dados,
            )

            if resultado["situacao"] == "dados_inconsistentes":
                continue

            if resultado["situacao"] not in (
                "aprovado",
                "negado",
            ):
                raise RuntimeError(
                    "Não foi possível classificar uma entrada "
                    "completa durante os testes: "
                    + str(resultado)
                )

            cls.casos_validos.append((dados, resultado))

            if len(cls.casos_validos) == 100:
                break

        print(
            "\nEntradas válidas selecionadas:",
            len(cls.casos_validos),
        )

    def test_01_arvore_e_z3_concordam(self):
        self.assertGreater(
            len(self.casos_validos),
            0,
            "Nenhuma entrada válida foi selecionada.",
        )

        for dados, resultado in self.casos_validos:
            entrada = dados.copy()

            # Usa a mesma relação exata adotada nas consultas.
            renda = Fraction(str(dados["person_income"]))
            valor = Fraction(str(dados["loan_amnt"]))

            entrada["loan_percent_income"] = float(
                valor / renda
            )

            tabela = pd.DataFrame(
                [entrada],
                columns=self.modelo.feature_names_in_,
            )

            classe_arvore = int(
                self.modelo.predict(tabela)[0]
            )

            classe_z3 = (
                0 if resultado["situacao"] == "aprovado" else 1
            )

            with self.subTest(dados=dados):
                self.assertEqual(
                    classe_arvore,
                    classe_z3,
                    "A árvore e o Z3 divergiram.",
                )

    def test_02_rejeita_renda_negativa(self):
        resultado = analisar_solicitacao(
            self.base,
            {"person_income": -1000},
        )

        self.assertEqual(
            resultado["situacao"],
            "dados_inconsistentes",
        )

        self.assertTrue(
            resultado["restricoes_envolvidas"]
        )

    def test_03_rejeita_relacao_incorreta(self):
        resultado = analisar_solicitacao(
            self.base,
            {
                "person_income": 60000,
                "loan_amnt": 15000,
                "loan_percent_income": 0.5,
            },
        )

        self.assertEqual(
            resultado["situacao"],
            "dados_inconsistentes",
        )

    def test_04_rejeita_categoria_inexistente(self):
        resultado = analisar_solicitacao(
            self.base,
            {"person_home_ownership": "CATEGORIA_INEXISTENTE"},
        )

        self.assertEqual(
            resultado["situacao"],
            "dados_inconsistentes",
        )

    def test_05_confere_fronteiras_dos_cortes(self):
        arvore = self.modelo.named_steps["arvore"].tree_

        for no in range(arvore.node_count):
            if arvore.children_left[no] == arvore.children_right[no]:
                continue

            limite = float(arvore.threshold[no])

            # Examina o corte e números float32 vizinhos.
            centro = np.float32(limite)

            valores = [
                limite,
                float(centro),
                float(
                    np.nextafter(
                        centro,
                        np.float32(-np.inf),
                    )
                ),
                float(
                    np.nextafter(
                        centro,
                        np.float32(np.inf),
                    )
                ),
            ]

            for valor in valores:
                numerador, denominador = valor.as_integer_ratio()

                valor_z3 = z3.RealVal(
                    f"{numerador}/{denominador}"
                )

                esperado = bool(np.float32(valor) <= limite)

                obtido = z3.is_true(
                    z3.simplify(
                        condicao_esquerda(valor_z3, limite)
                    )
                )

                with self.subTest(no=no, valor=valor):
                    self.assertEqual(obtido, esperado)

    def test_06_confere_valor_maximo(self):
        # Escolhe um caso em que já sabemos existir aprovação.
        dados = next(
            (
                dados
                for dados, resultado in self.casos_validos
                if resultado["situacao"] == "aprovado"
            ),
            None,
        )

        self.assertIsNotNone(
            dados,
            "Nenhum caso aprovado foi encontrado para este teste.",
        )

        resultado = maximizar_emprestimo(
            self.base,
            dados,
        )

        self.assertEqual(
            resultado["situacao"],
            "maximo_encontrado",
        )

        # Confirma a aprovação do valor retornado.
        confirmacao = analisar_solicitacao(
            self.base,
            resultado["dados_da_solicitacao"],
        )

        self.assertEqual(
            confirmacao["situacao"],
            "aprovado",
        )

        # Verifica separadamente se algum valor maior é aprovado.
        solver = criar_solver(self.base["restricoes"])
        solver.add(*self.base["regras"])

        fixos = {
            campo: valor
            for campo, valor in dados.items()
            if campo not in (
                "loan_amnt",
                "loan_percent_income",
            )
        }

        adicionar_dados(solver, self.base, fixos)

        centavos = z3.Int("teste_centavos")
        emprestimo = self.base["variaveis"]["loan_amnt"]

        solver.add(
            centavos >= 1,
            emprestimo == z3.ToReal(centavos) / 100,
            emprestimo > z3.RealVal(resultado["valor_maximo"]),
            self.base["classificacao"] == 0,
        )

        self.assertEqual(
            solver.check(),
            z3.unsat,
            "Existe valor maior aprovado ou a consulta "
            "não pôde ser concluída.",
        )


if __name__ == "__main__":
    unittest.main()