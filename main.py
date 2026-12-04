import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.datasets import make_moons
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.inspection import DecisionBoundaryDisplay

# Garante que a pasta de resultados existe
os.makedirs("resultados", exist_ok=True)

# Gera 500 pontos 2D em formato de duas luas, com ruído
ruido = 0.3
exemplos = 500
X, y = make_moons(n_samples=exemplos, noise=ruido, random_state=42)

# Organiza em uma tabela
df = pd.DataFrame(X, columns=["x1", "x2"])
df["classe"] = y

# Imprime as informações da tabela
print(df.head())
print(df.shape)
print(df["classe"].value_counts())

# Janela do gráfico
plt.figure(figsize=(6, 5))
plt.scatter(df["x1"], df["x2"], c=df["classe"], cmap="coolwarm", edgecolor="k", s=25)
plt.xlabel("x1")
plt.ylabel("x2")
plt.title(f"Make Moons (n={exemplos}, noise={ruido})")
plt.savefig("resultados/dados_make_moons.png", dpi=150, bbox_inches="tight")
plt.show()

# Valores de k que serão testados
lista_k = [1, 3, 5, 9, 15, 25, 51, 101, 201]

# Validação cruzada: embaralha e divide em 5 folds, mantendo a proporção das classes
# Fica fora do loop porque é a mesma configuração para todos os valores de k
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Lista que vai guardar as médias de cada k 
resultados = []

for k in lista_k:
    # Pipeline: normaliza os dados e depois aplica o KNN
    modelo = Pipeline([
        ("scaler", StandardScaler()),  # média 0 e desvio padrão 1, calculados no treino
        ("knn", KNeighborsClassifier(n_neighbors=k)),  # só o k muda a cada volta
    ])

    # Em cada rodada, treina do zero com 4 folds e valida no outro
    scores = cross_validate(
        modelo, X, y,
        cv=cv,
        scoring=["f1", "precision", "recall"],
        return_train_score=True,  # calcula também as métricas no treino
    )

    # Tabela com as métricas de validação ("test_") de cada fold
    tabela = pd.DataFrame({
        "F1": scores["test_f1"],
        "Precisão": scores["test_precision"],
        "Recall": scores["test_recall"],
    }, index=["Fold 1", "Fold 2", "Fold 3", "Fold 4", "Fold 5"])

    # Adiciona a linha com a média dos 5 folds
    tabela.loc["Média"] = tabela.mean()

    # Imprime a tabela do k atual
    print(f"\n--- Validação cruzada (k = {k}) ---")
    print(tabela.to_string(float_format="%.4f"))
    print(f"F1 treino (média): {scores['train_f1'].mean():.4f}")

    # Guarda as médias dos 5 folds para este k
    resultados.append({
        "k": k,
        "F1 treino": scores["train_f1"].mean(),
        "F1 validação": scores["test_f1"].mean(),
        "Precisão": scores["test_precision"].mean(),
        "Recall": scores["test_recall"].mean(),
    })

# tabela comparando todos os valores de k (médias dos 5 folds)
df_resultados = pd.DataFrame(resultados)

# Distância entre treino e validação (quanto maior, mais sinal de overfitting)
df_resultados["Diferença"] = df_resultados["F1 treino"] - df_resultados["F1 validação"]

print("\n=== Comparação entre os valores de k ===")
print(df_resultados.to_string(index=False, float_format="%.4f"))

# Salva a tabela comparativa para usar no relatório
df_resultados.round(4).to_csv("resultados/tabela_resultados.csv", index=False)

# gráfico K x F1 (treino vs. validação)
plt.figure(figsize=(8, 5))
plt.plot(df_resultados["k"], df_resultados["F1 treino"], marker="o", label="Treino")
plt.plot(df_resultados["k"], df_resultados["F1 validação"], marker="o", label="Validação")

plt.xscale("log")  # espalha os k pequenos, que ficariam amontoados
plt.xticks(lista_k, lista_k)  # mostra no eixo os valores de k testados
plt.xlabel("k (número de vizinhos)")
plt.ylabel("F1 médio")
plt.title(f"K x F1 (noise={ruido})")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("resultados/grafico_f1_vs_k.png", dpi=150, bbox_inches="tight")
plt.show()

# identifica os três cenários
# idxmax/idxmin devolvem a linha com o maior/menor valor da coluna
k_bom = df_resultados.loc[df_resultados["F1 validação"].idxmax()]
k_over = df_resultados.loc[df_resultados["Diferença"].idxmax()]
k_under = df_resultados.loc[df_resultados["F1 validação"].idxmin()]

print("\n=== Três cenários ===")
for nome, linha in [("Overfitting", k_over),
                    ("Boa generalização", k_bom),
                    ("Underfitting", k_under)]:
    print(f"{nome}: k = {int(linha['k'])} | "
          f"treino = {linha['F1 treino']:.4f} | "
          f"validação = {linha['F1 validação']:.4f} | "
          f"diferença = {linha['Diferença']:.4f}")

# Etapa 9: fronteira de decisão para os três cenários
cenarios = [(int(k_over["k"]), "Overfitting"),
            (int(k_bom["k"]), "Boa generalização"),
            (int(k_under["k"]), "Underfitting")]

# Cria uma janela com 3 gráficos lado a lado
fig, eixos = plt.subplots(1, 3, figsize=(15, 4.5))

# Em cada volta, usa um gráfico (ax) e um cenário
for ax, (k, nome) in zip(eixos, cenarios):
    modelo = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=k)),
    ])
    modelo.fit(X, y)  # treina com todos os dados, só para desenhar

    # Fundo: classe que o modelo prevê em cada posição
    DecisionBoundaryDisplay.from_estimator(
        modelo, X, response_method="predict",
        cmap="coolwarm", alpha=0.3, ax=ax,
    )

    # Pontos: os dados reais
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolor="k", s=20)
    ax.set_title(f"{nome} (k = {k})")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")

plt.tight_layout()  # evita que os textos se sobreponham
plt.savefig("resultados/fronteiras.png", dpi=150, bbox_inches="tight")
plt.show()