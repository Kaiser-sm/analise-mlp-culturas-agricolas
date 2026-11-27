# Análise da Influência da Profundidade e da Largura de Redes MLP na Classificação de Culturas Agrícolas

Projeto acadêmico desenvolvido para a disciplina de Redes Neurais Artificiais, com o objetivo de investigar como diferentes configurações de profundidade e largura de redes neurais do tipo Multilayer Perceptron (MLP) influenciam o desempenho preditivo e o custo computacional na classificação de culturas agrícolas.

## Sobre o projeto

A classificação de culturas agrícolas pode utilizar informações relacionadas às características do solo e às condições climáticas, como níveis de nitrogênio, fósforo e potássio, temperatura, umidade, pH e precipitação.

Neste trabalho, foram avaliadas cinco arquiteturas de redes MLP, variando a quantidade de neurônios e camadas ocultas, utilizando o Crop Recommendation Dataset.

A proposta foi comparar o desempenho das arquiteturas considerando métricas de classificação e tempo de treinamento, investigando se redes mais profundas ou mais largas necessariamente apresentam melhores resultados.

## Objetivo

Responder à seguinte pergunta de pesquisa:

> Como diferentes configurações de profundidade e largura de redes MLP influenciam o desempenho preditivo e o custo computacional na classificação de culturas agrícolas a partir de características do solo e condições climáticas?

## Dataset

Foi utilizado o [Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset), disponibilizado publicamente na plataforma Kaggle.

**Características do conjunto de dados:**

- 2.200 amostras;
- 22 classes de culturas agrícolas;
- 7 atributos de entrada;
- 100 registros por classe;
- Nenhum valor ausente ou registro duplicado identificado na análise inicial.

**Atributos utilizados:**

| Atributo | Descrição |
|---|---|
| N | Nitrogênio |
| P | Fósforo |
| K | Potássio |
| Temperature | Temperatura |
| Humidity | Umidade |
| pH | Potencial hidrogeniônico |
| Rainfall | Precipitação |

A variável de saída corresponde à cultura agrícola associada às características registradas.

## Arquiteturas avaliadas

Foram comparadas cinco configurações de redes MLP:

| Modelo | Camadas ocultas | Neurônios |
|---|---|---|
| MLP-1 | 1 | 16 |
| MLP-2 | 1 | 32 |
| MLP-3 | 1 | 64 |
| MLP-4 | 2 | 32 + 32 |
| MLP-5 | 3 | 32 + 32 + 32 |

Todas as arquiteturas utilizaram os mesmos parâmetros de treinamento:

- Função de ativação: ReLU;
- Otimizador: Adam;
- Regularização L2: α = 0,0001;
- Taxa de aprendizado inicial: 0,001;
- Limite máximo: 1.000 iterações.

## Metodologia experimental

Os experimentos foram implementados utilizando Python e a biblioteca Scikit-learn, por meio da classe `MLPClassifier`.

O protocolo experimental adotou:

- Divisão estratificada de 80% para treinamento e 20% para teste;
- Padronização dos atributos com `StandardScaler`;
- Ajuste do padronizador exclusivamente com os dados de treinamento;
- Cinco sementes aleatórias: 42, 7, 21, 17 e 100;
- Cinco arquiteturas avaliadas em cada semente;
- Total de 25 execuções experimentais.

Foram utilizadas as seguintes métricas:

- Acurácia;
- Precisão macro;
- Recall macro;
- F1-score macro;
- ROC-AUC macro pelo método One-vs-Rest;
- Tempo de treinamento.

Os resultados foram apresentados por meio das médias e dos desvios padrão amostrais das cinco execuções.

## Resultados

A arquitetura MLP-3, com uma camada oculta de 64 neurônios, apresentou o melhor desempenho médio de classificação.

| Modelo | Acurácia média | Tempo médio |
|---|---:|---:|
| MLP-1 | 98,68% | 1,8848 s |
| MLP-2 | 98,86% | 1,8192 s |
| MLP-3 | **98,91%** | 1,9807 s |
| MLP-4 | 98,59% | 1,7800 s |
| MLP-5 | 98,68% | **1,7264 s** |

A MLP-3 alcançou F1-score macro de 0,9891 e ROC-AUC macro média de aproximadamente 0,99994.

Por outro lado, a MLP-5 apresentou o menor tempo médio de treinamento, demonstrando que a arquitetura com maior profundidade não necessariamente apresenta o melhor desempenho preditivo.

### Visualizações

Os experimentos também geraram representações gráficas para auxiliar a análise dos resultados:

- Comparação de desempenho entre arquiteturas;
- Matriz de confusão;
- Curva ROC multiclasse.

Os arquivos correspondentes estão disponíveis no diretório `resultados/`.

## Estrutura do projeto

```text
analise-mlp-culturas-agricolas/
│
├── data/
│   └── Crop_recommendation.csv
│
├── src/
│   └── treinamento.py
│
├── resultados/
│   ├── resultados_detalhados.csv
│   ├── resumo_modelos.csv
│   ├── comparacao_modelos.png
│   ├── matriz_confusao.png
│   └── curva_roc.png
│
├── artigo/
│   ├── main.tex
│   ├── artigo_final.pdf
│   └── figuras/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Como executar

### 1. Clone o repositório

```bash
git clone https://github.com/Kaiser-sm/analise-mlp-culturas-agricolas.git
```

### 2. Entre no diretório

```bash
cd analise-mlp-culturas-agricolas
```

### 3. Crie um ambiente virtual

```bash
python -m venv .venv
```

### 4. Ative o ambiente virtual

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Instale as dependências

```bash
pip install -r requirements.txt
```

### 6. Disponibilize o dataset

Baixe o arquivo `Crop_recommendation.csv` na página do Kaggle e coloque-o dentro do diretório `data/`.

### 7. Execute os experimentos

```bash
python src/treinamento.py
```

Os resultados e as visualizações serão gerados no diretório `resultados/`, conforme configurado no script.

## Tecnologias utilizadas

- Python 3.13.2
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Git e GitHub
- Overleaf / LaTeX

## Artigo científico

O artigo completo, desenvolvido no formato IEEE, está disponível no diretório `artigo/`.

**Título:** Análise da Influência da Profundidade e da Largura de Redes MLP na Classificação de Culturas Agrícolas.

## Autores

- Sean Max Franco Pinheiro
- Eloah Arias de Almeida
- Eduardo Santa Rosa Lima

Ciência da Computação — Universidade da Amazônia (UNAMA).

## Limitações

Os resultados refletem o desempenho das arquiteturas no conjunto de dados utilizado. Como a avaliação foi realizada em apenas um dataset, não é possível afirmar que o desempenho será mantido em outros contextos agrícolas ou regiões geográficas.

## Licença

Projeto desenvolvido para fins acadêmicos e educacionais. Consulte a licença e as condições de uso do dataset original antes de redistribuí-lo.