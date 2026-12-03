# Projeto 2: Efeito do Hiperparâmetro K no KNN

## Sobre o projeto

Este projeto investiga empiricamente como a escolha de um hiperparâmetro afeta a capacidade de aprendizado e de generalização de um modelo de Machine Learning.

- **Modelo:** K-Vizinhos Mais Próximos (`KNeighborsClassifier`)
- **Hiperparâmetro variado:** `n_neighbors` (K), testado com 10 valores distintos
- **Dataset:** Make Moons (sintético, 500 amostras, `noise=0.3`)
- **Validação:** 5-fold Cross-Validation estratificada (`StratifiedKFold`)
- **Métricas:** F1-Score (principal), Precisão e Recall, todos como média dos 5 folds. Também é calculado o F1 de treino para evidenciar o overfitting.

O objetivo é identificar, a partir dos resultados, o valor exato de K correspondente a cada cenário:

1. **Underfitting:** modelo simples demais (K muito grande)
2. **Overfitting:** modelo que decora o ruído dos dados (K muito pequeno)
3. **Boa generalização:** K com o melhor equilíbrio entre treino e validação

## Estrutura do projeto

```
Projeto2-KNN/
├── main.py                 # código do experimento
├── requirements.txt        # dependências
├── README.md               # este arquivo
└── resultados/             # gerada ao rodar o código
    ├── tabela_resultados.csv
    └── grafico_f1_vs_k.png
```

## Pré-requisitos

- Python 3.10 ou superior (testado com 3.13 e 3.14)
- VS Code (opcional, qualquer editor ou terminal funciona)

## Instalação das dependências

1. Abra um terminal na pasta do projeto.

2. Crie o ambiente virtual:

   ```
   python -m venv venv
   ```

3. Ative o ambiente virtual:

   - Windows (PowerShell): `venv\Scripts\activate`
   - Windows (CMD): `venv\Scripts\activate.bat`
   - Linux/Mac: `source venv/bin/activate`

   Quando ativo, aparece `(venv)` no início da linha do terminal.

   > Se o PowerShell bloquear a execução de scripts, rode uma vez:
   > `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

4. Instale as bibliotecas:
   ```
   pip install -r requirements.txt
   ```

## Como executar o experimento

Com o ambiente virtual ativo, na pasta do projeto, rode:

```
python main.py
```

O programa vai:

1. Gerar o dataset
2. Testar cada valor de K com 5-fold Cross-Validation
3. Imprimir no terminal a tabela com F1, Precisão e Recall médios
4. Salvar a tabela em `resultados/tabela_resultados.csv`
5. Salvar o gráfico F1 (treino e validação) × K em `resultados/grafico_f1_vs_k.png`
6. Indicar os valores de K correspondentes a underfitting, overfitting e boa generalização

## Como interpretar os resultados

| Cenário | Comportamento esperado |
|---|---|
| Overfitting | F1 de treino muito alto (próximo de 1.0) e F1 de validação menor |
| Underfitting | F1 de treino e de validação ambos baixos |
| Boa generalização | Maior F1 de validação, com pouca distância em relação ao treino |

No KNN, o sentido é invertido em relação à intuição comum: **K pequeno = modelo mais complexo** e **K grande = modelo mais simples**.

## Tecnologias

- Python
- scikit-learn
- pandas
- matplotlib
- numpy