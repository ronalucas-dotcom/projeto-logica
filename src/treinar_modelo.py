from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text


# Caminhos das pastas e arquivos.
PASTA_PROJETO = Path(__file__).resolve().parent.parent

ARQUIVO_DADOS = PASTA_PROJETO / "data" / "dados_limpos.csv"
PASTA_MODELOS = PASTA_PROJETO / "models"


def treinar_modelo():
    # 1. Verifica se o dataset preparado existe.
    if not ARQUIVO_DADOS.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {ARQUIVO_DADOS}"
        )

    # 2. Lê os dados preparados.
    dados = pd.read_csv(ARQUIVO_DADOS)

    if "loan_status" not in dados.columns:
        raise ValueError(
            "O dataset precisa conter a coluna loan_status."
        )

    if dados.isna().any().any():
        raise ValueError(
            "Ainda existem valores ausentes. "
            "Confira a preparação dos dados."
        )

    if not dados["loan_status"].isin([0, 1]).all():
        raise ValueError(
            "A coluna loan_status deve conter apenas 0 e 1."
        )

    # 3. Separa entradas e resposta.
    X = dados.drop(columns=["loan_status"])
    y = dados["loan_status"].astype(int)

    # 4. Identifica as colunas categóricas e numéricas.
    colunas_categoricas = X.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()

    colunas_numericas = X.select_dtypes(
        include="number"
    ).columns.tolist()

    print("\nColunas categóricas:")
    print(colunas_categoricas)

    print("\nColunas numéricas:")
    print(colunas_numericas)

    # 5. Divide os dados: 80% treino e 20% teste.
    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print("\nQuantidade de registros:")
    print("Treinamento:", len(X_treino))
    print("Teste:", len(X_teste))

    # 6. Define a transformação das colunas.
    # Categorias viram indicadores numéricos.
    # Colunas numéricas passam sem transformação.
    preprocessador = ColumnTransformer(
        transformers=[
            (
                "categoricas",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                colunas_categoricas,
            ),
            (
                "numericas",
                "passthrough",
                colunas_numericas,
            ),
        ]
    )

    # 7. Define a árvore com profundidade limitada.
    arvore = DecisionTreeClassifier(
        max_depth=4,
        random_state=42,
    )

    # 8. Une preparação e classificação.
    modelo = Pipeline(
        steps=[
            ("preprocessador", preprocessador),
            ("arvore", arvore),
        ]
    )

    # 9. Treina usando apenas o conjunto de treinamento.
    modelo.fit(X_treino, y_treino)

    # 10. Faz previsões para o conjunto de teste.
    previsoes = modelo.predict(X_teste)

    acuracia = accuracy_score(y_teste, previsoes)

    matriz = confusion_matrix(
        y_teste,
        previsoes,
        labels=[0, 1],
    )

    relatorio = classification_report(
        y_teste,
        previsoes,
        labels=[0, 1],
        target_names=["Aprovado (0)", "Negado (1)"],
        zero_division=0,
    )

    print(f"\nAcurácia: {acuracia:.2%}")

    print("\nMatriz de confusão:")
    print("Linhas = classe real; colunas = classe prevista")
    print("Ordem das classes: 0 e 1")
    print(matriz)

    print("\nRelatório de classificação:")
    print(relatorio)

    # 11. Obtém os nomes das entradas após a transformação.
    preprocessador_treinado = modelo.named_steps["preprocessador"]
    arvore_treinada = modelo.named_steps["arvore"]

    nomes_atributos = (
        preprocessador_treinado
        .get_feature_names_out()
        .tolist()
    )

    # Gera uma versão legível da árvore.
    texto_arvore = export_text(
        arvore_treinada,
        feature_names=nomes_atributos,
        decimals=6,
    )

    # 12. Cria a pasta de saída.
    PASTA_MODELOS.mkdir(parents=True, exist_ok=True)

    # Salva preparação e árvore juntas.
    joblib.dump(
        modelo,
        PASTA_MODELOS / "modelo.joblib",
    )

    # Salva as métricas.
    metricas = {
        "acuracia": float(acuracia),
        "matriz_confusao": matriz.tolist(),
        "relatorio": classification_report(
            y_teste,
            previsoes,
            labels=[0, 1],
            target_names=["Aprovado (0)", "Negado (1)"],
            output_dict=True,
            zero_division=0,
        ),
        "quantidade_treino": len(X_treino),
        "quantidade_teste": len(X_teste),
        "profundidade": int(arvore_treinada.get_depth()),
        "quantidade_folhas": int(arvore_treinada.get_n_leaves()),
    }

    with open(
        PASTA_MODELOS / "metricas.json",
        "w",
        encoding="utf-8",
    ) as arquivo:
        json.dump(
            metricas,
            arquivo,
            ensure_ascii=False,
            indent=4,
        )

    # Salva a árvore em texto para leitura.
    with open(
        PASTA_MODELOS / "arvore.txt",
        "w",
        encoding="utf-8",
    ) as arquivo:
        arquivo.write(texto_arvore)

    # Salva o conjunto de teste para verificações posteriores.
    dados_teste = X_teste.copy()
    dados_teste["loan_status"] = y_teste

    dados_teste.to_csv(
        PASTA_MODELOS / "dados_teste.csv",
        index=False,
    )

    print("\nTreinamento concluído!")
    print("Arquivos salvos em:", PASTA_MODELOS)


if __name__ == "__main__":
    treinar_modelo()