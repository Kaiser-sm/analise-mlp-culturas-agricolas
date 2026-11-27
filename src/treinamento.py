import os
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    auc,
    roc_auc_score
)


# 1. CONFIGURAÇÕES #

os.makedirs("resultados", exist_ok=True)

dados = pd.read_csv("data/Crop_recommendation.csv")

X = dados.drop(columns=["label"])
y = dados["label"]

sementes = [42, 7, 21, 17, 100]

arquiteturas = {
    "MLP-1 (16)": (16,),
    "MLP-2 (32)": (32,),
    "MLP-3 (64)": (64,),
    "MLP-4 (32,32)": (32, 32),
    "MLP-5 (32,32,32)": (32, 32, 32)
}

resultados = []
resultados_primeira_execucao = {}


# 2. TREINAMENTO E AVALIAÇÃO #

for semente in sementes:

    print(f"\n===== SEMENTE {semente} =====")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=semente
    )

    # Padronização: ajustada somente no treino
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    for nome, camadas in arquiteturas.items():

        print(f"Treinando {nome}...")

        modelo = MLPClassifier(
            hidden_layer_sizes=camadas,
            activation="relu",
            solver="adam",
            alpha=0.0001,
            learning_rate_init=0.001,
            max_iter=1000,
            random_state=semente
        )

        inicio = time.perf_counter()
        modelo.fit(X_train, y_train)
        tempo_treinamento = time.perf_counter() - inicio

        previsoes = modelo.predict(X_test)
        probabilidades = modelo.predict_proba(X_test)

        acc = accuracy_score(y_test, previsoes)
        prec = precision_score(
            y_test, previsoes, average="macro", zero_division=0
        )
        rec = recall_score(
            y_test, previsoes, average="macro", zero_division=0
        )
        f1_macro = f1_score(
            y_test, previsoes, average="macro", zero_division=0
        )
        f1_ponderado = f1_score(
            y_test, previsoes, average="weighted", zero_division=0
        )
        roc_auc = roc_auc_score(
            y_test,
            probabilidades,
            labels=modelo.classes_,
            multi_class="ovr",
            average="macro"
        )

        resultados.append({
            "Modelo": nome,
            "Semente": semente,
            "Accuracy": acc,
            "Precision_macro": prec,
            "Recall_macro": rec,
            "F1_macro": f1_macro,
            "F1_ponderado": f1_ponderado,
            "ROC_AUC_macro_OVR": roc_auc,
            "Tempo_treinamento_s": tempo_treinamento,
            "Iteracoes": modelo.n_iter_
        })

        # Guardar os resultados da primeira semente
        if semente == sementes[0]:
            resultados_primeira_execucao[nome] = {
                "y_test": y_test.copy(),
                "previsoes": previsoes.copy(),
                "probabilidades": probabilidades.copy(),
                "classes": modelo.classes_.copy()
            }

        print(
            f"Accuracy: {acc:.4f} | "
            f"F1 macro: {f1_macro:.4f} | "
            f"Tempo: {tempo_treinamento:.2f}s"
        )


# 3. SALVAR RESULTADOS #

df_resultados = pd.DataFrame(resultados)

df_resultados.to_csv(
    "resultados/resultados_detalhados.csv",
    index=False
)

resumo = df_resultados.groupby("Modelo").agg(
    Accuracy_media=("Accuracy", "mean"),
    Accuracy_desvio=("Accuracy", "std"),
    F1_macro_medio=("F1_macro", "mean"),
    F1_macro_desvio=("F1_macro", "std"),
    ROC_AUC_medio=("ROC_AUC_macro_OVR", "mean"),
    Tempo_medio_s=("Tempo_treinamento_s", "mean"),
    Iteracoes_medias=("Iteracoes", "mean")
).reset_index()

resumo.to_csv("resultados/resumo_modelos.csv", index=False)

print("\n===== RESUMO DOS EXPERIMENTOS =====")
print(resumo.round(4).to_string(index=False))


# 4. COMPARAÇÃO DO F1-SCORE #

plt.figure(figsize=(10, 6))

sns.barplot(
    data=df_resultados,
    x="Modelo",
    y="F1_macro",
    errorbar="sd"
)

plt.title("Comparação do F1-score Macro entre Arquiteturas MLP")
plt.xlabel("Arquitetura")
plt.ylabel("F1-score Macro")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig("resultados/comparacao_modelos.png", dpi=300)
plt.close()


# 5. SELECIONAR MELHOR MODELO PELA MÉDIA #

melhor_nome = resumo.loc[
    resumo["F1_macro_medio"].idxmax(), "Modelo"
]

print(f"\nMelhor arquitetura pela média do F1 macro: {melhor_nome}")

melhor = resultados_primeira_execucao[melhor_nome]


# 6. MATRIZ DE CONFUSÃO # 

cm = confusion_matrix(
    melhor["y_test"],
    melhor["previsoes"],
    labels=melhor["classes"]
)

plt.figure(figsize=(13, 10))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=melhor["classes"],
    yticklabels=melhor["classes"]
)

plt.title(f"Matriz de Confusão - {melhor_nome} (semente 42)")
plt.xlabel("Classe prevista")
plt.ylabel("Classe real")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig("resultados/matriz_confusao.png", dpi=300)
plt.close()


# 7. CURVA ROC MULTICLASSE - ONE-VS-REST # 

classes = melhor["classes"]

y_binario = label_binarize(
    melhor["y_test"],
    classes=classes
)

probabilidades = melhor["probabilidades"]

fpr_comum = np.linspace(0, 1, 1000)
tpr_classes = []

plt.figure(figsize=(9, 7))

for i, classe in enumerate(classes):

    fpr, tpr, _ = roc_curve(
        y_binario[:, i],
        probabilidades[:, i]
    )

    tpr_interpolado = np.interp(
        fpr_comum,
        fpr,
        tpr
    )

    tpr_interpolado[0] = 0.0
    tpr_classes.append(tpr_interpolado)

# Média das curvas ROC das 22 classes
tpr_medio = np.mean(tpr_classes, axis=0)
tpr_medio[-1] = 1.0

# AUC macro calculada diretamente por classe
auc_macro = roc_auc_score(
    y_binario,
    probabilidades,
    average="macro"
)

plt.plot(
    fpr_comum,
    tpr_medio,
    label=f"ROC média (AUC = {auc_macro:.5f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Classificador aleatório"
)

plt.title(
    f"Curva ROC Multiclasse - {melhor_nome} (semente 42)"
)

plt.xlabel("Taxa de Falsos Positivos")
plt.ylabel("Taxa de Verdadeiros Positivos")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "resultados/curva_roc.png",
    dpi=300
)

plt.close()

print(f"AUC macro da execução 42: {auc_macro:.6f}")
