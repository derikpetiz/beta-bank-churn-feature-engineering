# Beta Bank: modelo explicável de saída de clientes (churn)

> **In English:** Explainable bank churn model built with hypothesis-driven feature engineering. Logistic Regression test F1 rose from 0.4847 to 0.5967 and AUC-ROC from 0.7541 to 0.8472, close to the Random Forest reference (F1 0.6079), while keeping readable coefficients for branch managers. The notebook documents six business hypotheses, leakage-free validation, feature selection and a single final test.

![F1 e AUC-ROC no teste final: LR base, LR final e Random Forest](resultados-teste.png)

Projeto do Sprint 12 (Feature Engineering e Otimização de Modelos) do MBA em Data Science e IA da TripleTen, aprovado na primeira iteração da revisão. Esta versão incorpora os quatro pontos de melhoria apontados pelo revisor.

Este repositório é o estudo de **feature engineering e explicabilidade**. O projeto [Analise_de_Evasao_Beta_Bank](https://github.com/derikpetiz/Analise_de_Evasao_Beta_Bank) é complementar: modelo com demonstração interativa. Código de estudo; o enunciado guiado e o dataset são do curso TripleTen.

## O problema

O Beta Bank está perdendo clientes e a equipe de retenção quer saber quem tem mais chance de sair, com um modelo que os gerentes de agência consigam **explicar**. Por isso o modelo final precisa ser uma **regressão logística**: cada coluna tem um peso legível e um motivo de negócio. Uma floresta aleatória (Random Forest) entra só como referência de desempenho alcançável.

Métricas: **F1-score** e **AUC-ROC**, porque só cerca de 20% dos clientes saem e acertar "ninguém sai" daria ~80% de acurácia sem servir para nada.

## Dados e método

- 10.000 clientes, divisão estratificada fixa (`random_state=12345`): treino 6.000, validação 2.000, teste 2.000.
- Preparação sem vazamento: identificadores removidos, `Tenure` preenchido com a mediana **do treino** (5 anos), one-hot com `drop_first=True` e as mesmas colunas nos três conjuntos.
- Toda estatística (mediana, correlação, importância, escalonamento, limiar) é calculada só no treino. O teste é usado **uma única vez**, no fim, com os limiares escolhidos na validação.
- Seleção de features com dois critérios calculados no treino: correlação com o alvo e importância da Random Forest, comparando subconjuntos de 1 a 17 colunas na validação.

## Hipóteses criadas (feature engineering)

| Hipótese | Ideia de negócio | Técnica | Evidência no treino | Melhorou a LR sozinha? |
|---|---|---|---|---|
| H1 saldo zero | Quem não deixa saldo já desengajou | Indicadora | Saída de 13,3% com saldo zero vs 24,4% com saldo | Não, `Balance` já carregava o efeito |
| H2 saldo/salário | Saldo alto frente ao salário indica cliente de outro banco | Razão | Correlação de só 0,04, com extremos até 1.326 | Não |
| H3 inativo de meia-idade | Inativo entre 50 e 69 anos já decidiu sair | Indicadora (interação) | 85,1% de saída no grupo de 282 clientes | Não pelo F1 (+0,0022), apesar da AUC +0,0068 |
| H4 3+ produtos | Excesso de produtos gera custo e complexidade sem valor percebido | Indicadora | 84,8% de saída; relação em U: 28,0% (1 produto), 7,7% (2), 81,6% (3), 100% (4) | Sim, maior ganho isolado: F1 0,5307 → 0,6141 |
| H5 idade ao quadrado | A saída sobe até a meia-idade e depois cai | Polinômio | 7,8% até 29 anos, pico de 54,2% entre 50 e 59, 12,8% acima de 69 | Sim: F1 0,5468, AUC 0,8094 |
| H6 idade × saldo | Cliente mais velho com saldo alto tem poder de barganha para migrar | Interação | 49,0% de saída no grupo de 469 clientes | Não, correlação de 0,92 com `Balance` |

## Resultados

Validação:

| Modelo | Colunas | F1 | AUC |
|---|---|---|---|
| LR linha de base | 11 | 0,5307 | 0,7937 |
| LR com todas as candidatas | 17 | 0,6348 | 0,8588 |
| **LR subconjunto selecionado (final)** | **12** | **0,6405** | **0,8582** |
| RF de referência | 11 | 0,6555 | 0,8712 |
| RF com colunas criadas | 17 | 0,6478 | 0,8710 |

Teste final (usado uma única vez, limiares da validação):

| Modelo | F1 de teste | AUC de teste |
|---|---|---|
| LR linha de base | 0,4847 | 0,7541 |
| LR com todas as candidatas | 0,5974 | 0,8478 |
| **LR melhorada (final)** | **0,5967** | **0,8472** |
| RF de referência | 0,6079 | 0,8542 |

A engenharia de features levou a regressão logística de F1 0,4847 para 0,5967 no teste (+0,112) e AUC de 0,7541 para 0,8472 (+0,093), a apenas 0,011 de F1 da Random Forest, mantendo a explicabilidade pedida pelo banco. As colunas criadas não ajudaram a RF (F1 de validação 0,6555 → 0,6478), porque as árvores já criam cortes e interações sozinhas.

Coeficientes da LR final (colunas escalonadas) que sustentam a explicação: `Age` +2,60 com `H5_idade_quadrado` −2,01 desenham a curva da idade; `H4_muitos_produtos` +1,04 é o maior empurrão isolado para a saída; `H3_inativo_meia_idade` +0,45 e `Geography_Germany` +0,37 aumentam o risco; `IsActiveMember` −0,34 reduz.

Na prática, a equipe de retenção pode priorizar os clientes de maior risco e agir antes da saída, com um motivo legível para cada alerta em vez de uma caixa-preta.

## Como rodar

1. Coloque o arquivo `Churn.csv` na mesma pasta do notebook (o dataset é do curso e não é redistribuído aqui).
2. Instale as dependências: `pip install -r requirements.txt`
3. Abra `main.ipynb` e rode do início ao fim.

Observação: os números acima foram obtidos no ambiente da plataforma do curso. Em versões mais novas do scikit-learn, a Random Forest pode variar levemente (na casa da terceira casa decimal); a regressão logística e as conclusões se mantêm.

## Estrutura

- `main.ipynb`: notebook completo, na estrutura guiada do projeto (preparação, linha de base, hipóteses, escalonamento, seleção, ajuste, comparação, teste final e conclusões).
- `resultados-teste.png`: gráfico de F1 e AUC-ROC no teste final.
- `requirements.txt`: dependências com versões mínimas testadas.
- `.gitignore`: mantém o dataset do curso e arquivos locais fora do repositório.

Autor: [Derik Petiz](https://www.linkedin.com/in/derikpetiz/), MBA em Data Science e IA (TripleTen).
