import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Carregar dataset
dados = pd.read_csv("data/Crop_recommendation.csv")

# Estatísticas descritivas
print("===== ESTATÍSTICAS DESCRITIVAS =====")
print(dados.describe().round(2))

# Verificar valores ausentes
print("\n===== VALORES AUSENTES =====")
print(dados.isnull().sum())

# Verificar duplicatas
print("\n===== REGISTROS DUPLICADOS =====")
print(dados.duplicated().sum())

# Distribuição das culturas
plt.figure(figsize=(12, 6))
sns.countplot(data=dados, y="label", order=dados["label"].value_counts().index)
plt.title("Distribuição das Culturas Agrícolas")
plt.xlabel("Quantidade de amostras")
plt.ylabel("Culturas")
plt.tight_layout()
plt.savefig("distribuicao_culturas.png", dpi=300)
plt.show()

# Correlação entre variáveis numéricas
plt.figure(figsize=(9, 7))
sns.heatmap(
    dados.select_dtypes(include="number").corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Matriz de Correlação das Variáveis")
plt.tight_layout()
plt.savefig("correlacao_variaveis.png", dpi=300)
plt.show()
