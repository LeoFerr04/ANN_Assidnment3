# Dados e verificação de origem

Para reproduzir as análises, coloca os dois originais da UCI em `data/`, na raiz do projeto. Preserva os nomes e o conteúdo binário de cada ficheiro. O [notebook Bank](../notebooks/bank_marketing.ipynb) só precisa de `bank.csv`. Os [testes de dados](../tests/test_data.py) conferem as assinaturas SHA-256 e as colunas quando ambos os ficheiros estão disponíveis. Os intervalos observados descrevem esta amostra. Um valor fora destes intervalos pode ser válido.

## Partições fixas

A divisão estratificada usa a semente 42 e reserva 70% das linhas para treino, 15% para validação e 15% para teste. Os cinco folds internos usam apenas as linhas de treino.

| Dados e ordem das classes | Treino | Validação | Teste |
|---|---:|---:|---:|
| Bank (No, Yes) | 2 800 / 365 | 600 / 78 | 600 / 78 |
| CTG (Normal, Suspect, Pathologic) | 1 159 / 206 / 123 | 248 / 44 / 27 | 248 / 45 / 26 |

Uma única decisão altera a sensibilidade aos subscritores em 1,28 pontos percentuais no teste Bank e aos casos patológicos em 3,85 pontos no teste CTG. Repetir inicializações sobre a mesma divisão mede a variabilidade do treino. A incerteza decorrente da escolha das observações permanece.

## Bank Marketing

Fonte de S. Moro, P. Cortez e P. Rita, [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing), [DOI](https://doi.org/10.24432/C5K306). Consultar também o ficheiro bank-names.txt do [arquivo Bank](https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank.zip). Citação solicitada no arquivo de S. Moro, R. Laureano e P. Cortez, “Using Data Mining for Bank Direct Marketing: An Application of the CRISP-DM Methodology”, ESM 2011, pp. 117–121.

Usa apenas a amostra `data/bank.csv`, 461 474 bytes, SHA-256 `dc8d576e9bda0f41ee891251bd84bab9a39ce576cba715aac08adc2374a01fde`. Separador ponto e vírgula e cabeçalho com 17 nomes. A tabela genérica da página UCI mistura versões. Em particular mostra `day_of_week` e níveis de escolaridade de outra versão. A descrição adicional e o dicionário do arquivo correspondem ao CSV utilizado.

| Campo | Tipo e significado | Unidade ou valores desta amostra |
|---|---|---|
| age | inteiro, idade | 19–87 anos |
| job | categoria profissional | 12 valores incluindo 38 unknown |
| marital | estado civil | single, married, divorced, o último inclui viuvez |
| education | escolaridade | primary, secondary, tertiary, 187 unknown |
| default | existência de incumprimento | no, yes |
| balance | saldo médio anual inteiro | −3 313 a 71 188 EUR, 366 negativos |
| housing | crédito à habitação | no, yes |
| loan | crédito pessoal | no, yes |
| contact | canal de contacto | cellular, telephone, 1 324 unknown |
| day | inteiro, dia do mês do último contacto | aparecem todos os valores de 1 a 31, nenhum dia impossível para o mês, admitindo fevereiro bissexto |
| month | mês do contacto | 12 abreviaturas de jan a dec |
| duration | duração inteira da chamada | 4–3 025 segundos, exclusivamente EDA |
| campaign | contactos na campanha atual, incluindo o último | 1–50 contactos |
| pdays | tempo desde a campanha anterior | −1 para 3 705 sem contacto anterior, máximo de 871 dias |
| previous | contactos anteriores à campanha | 0–25 contactos |
| poutcome | resultado da campanha anterior | success, failure, other, 3 705 unknown |
| y | subscrição do depósito a prazo | no → 0 com 4 000 linhas, yes → 1 com 521 |

Sem células vazias, categorias fora do dicionário ou duplicados exatos. O conjunto de 3 705 registos com pdays = −1 coincide com o de previous = 0 e poutcome = unknown. É informação estrutural. As 506 observações de balance abaixo de −2 047,5 ou acima de 3 596,5 EUR são alertas de Tukey, sem prova de erro. O IQR de pdays é zero devido à massa em −1. Em treino, 2 597 de 3 165 linhas têm esse código. O ficheiro não identifica clientes nem permite uma divisão temporal segura.

## Cardiotocography

D. Campos e J. Bernardes, [UCI Cardiotocography](https://archive.ics.uci.edu/dataset/193/cardiotocography), [DOI](https://doi.org/10.24432/C51S4N). [Arquivo da UCI](https://archive.ics.uci.edu/static/public/193/cardiotocography.zip). `data/CTG.xls`, 1 743 872 bytes, SHA-256 `d6aa62e82625e59f9d5b05bc8fc52af9ea67bdf2a23f1faca8511d5618fcb421`.

| Folha | Dimensão física | Tratamento |
|---|---|---|
| Description | 49 × 14 | Dicionário, origem e transformação temporal por unidade de tempo. |
| Data | 2 131 × 46 | Cabeçalhos nas linhas 1–2. Entradas K–AE, posições 10 a 30 desde zero. NSP em AT, posição 45. Linhas 3–2 128 com rótulo válido. Excluídas a linha vazia 2 129 e as duas de resumo. |
| Raw Data | 2 131 × 40 | Títulos na primeira linha, segunda vazia e as mesmas 2 126 medições. Os tempos b e e e os rótulos confirmam a ordem. Os identificadores seguem em separado. |

As primeiras ocorrências de AC a DP em Data são contagens. As segundas são taxas. O teste externo refez cada divisão por `e − b` em todas as linhas a partir de Raw Data e conferiu as outras 15 colunas. Estão excluídos FileName, Date, SegFile, b, e, LBE, DR, as flags dos padrões, CLASS, linhas sem alvo e colunas de separação. Nenhum valor omisso nas 21 entradas.

| Campos | Tipo e interpretação | Unidade ou domínio |
|---|---|---|
| LB | inteiro, frequência cardíaca fetal basal automática | 106–160 batimentos/minuto |
| AC, FM, UC | reais, acelerações, movimentos fetais e contrações uterinas | eventos/s |
| DL, DS, DP | reais, desacelerações ligeiras, graves e prolongadas | eventos/s |
| ASTV, ALTV | inteiros, fração de tempo com variabilidade anormal de curto e longo prazo | 12–87% e 0–91% |
| MSTV, MLTV | reais, variabilidade média de curto e longo prazo | 0,2–7,0 e 0–50,7, sem unidade especificada na fonte |
| Width, Min, Max | inteiros, largura e extremos do histograma de frequência cardíaca | escala de batimentos/minuto. Width = Max − Min em todas as linhas |
| Nmax, Nzeros | inteiros, picos e zeros do histograma | contagens de 0–18 e de 0–10 |
| Mode, Mean, Median | inteiros, moda, média e mediana do histograma | escala de batimentos/minuto |
| Variance | inteiro, variância indicada pelo sistema | 0–269, escala não especificada pela UCI |
| Tendency | código inteiro da assimetria | −1 esquerda, 0 simétrico, 1 direita |
| NSP | consenso de três especialistas | 1 Normal → 0 (1 655), 2 Suspect → 1 (295), 3 Pathologic → 2 (176) |

Há 14 repetições além da primeira nas 21 entradas e 12 ao incluir NSP. Há também 18 repetições da chave (FileName, b, e). Medições iguais não garantem o mesmo rótulo. Mantiveram-se todas as linhas válidas. DS e DP têm IQR zero. Os 7 e 178 valores assinalados, respetivamente, correspondem a eventos raros. Em treino as associações mais fortes são Mean–Median (0,949), Mode–Median (0,932), Width–Min (−0,900) e Mode–Mean (0,889). As três medidas de localização descrevem o mesmo histograma. A largura inclui o mínimo na sua fórmula.

## Dependência entre segmentos CTG

SegFile é único em cada linha. FileName identifica 352 gravações, cada uma com uma só data. Há 319 gravações com vários segmentos, até 34 por gravação. Para medir sobreposição temporal exigiu-se o mesmo FileName e interseção de duração positiva dos intervalos [b,e). Uma linha conta uma vez em cada coluna de segmentos, ainda que se cruze com várias outras.

| Esquerda / direita | Gravações partilhadas | Segmentos de gravações comuns à esquerda / direita | Segmentos com interseção à esquerda / direita | Pares temporais |
|---|---:|---:|---:|---:|
| Treino / validação | 169 | 1 019 / 305 | 794 / 300 | 1 338 |
| Treino / teste | 160 | 977 / 305 | 735 / 300 | 1 306 |
| Validação / teste | 101 | 209 / 218 | 162 / 175 | 297 |

Dos 319 segmentos de teste, 95,6% pertencem a gravações presentes no treino e 94,0% cruzam-se temporalmente com o treino. Esta análise usa metadados, sem previsões no teste. Com os folds de `stratified_folds` e a semente 42, as validações internas têm, por ordem, 264, 273, 268, 264 e 273 segmentos sobrepostos ao treino respetivo. A divisão aleatória estratificada é a pedida. Para estimar a generalização a novas gravações seria necessário repetir todo o protocolo agrupando por FileName. Não se pode inferir o número de pacientes únicos a partir destes identificadores.

## Pré-processamento e reprodução

Em cada divisão, `fit_preprocessor` calcula as medianas, médias, desvios-padrão e categorias no treino. `transform` reutiliza esse estado na validação. Os pesos de classe também dependem apenas do treino. Uma variável constante recebe escala 1. Os alertas de Tukey servem para inspeção e não eliminam linhas.

- **Bank** usa 51 entradas na divisão fixa. Exclui-se `duration`, que só se conhece no fim da chamada. Um indicador assinala `pdays = −1` e a mediana dos atrasos observados preenche essa posição. O logaritmo com sinal de `balance` preserva os saldos negativos. A transformação `log1p` de `campaign` e `previous` reduz a assimetria. As seis variáveis numéricas são padronizadas. A codificação one-hot evita impor uma ordem às categorias. Mantém-se `unknown` quando observado no treino e uma categoria inédita produz zeros no bloco correspondente.
- **CTG** mantém as 21 medições em escalas comparáveis por padronização. Conservam-se os sinais raros e as medições correlacionadas para que todas as arquiteturas recebam as mesmas entradas. Identificadores e limites temporais ficam disponíveis apenas para a auditoria.

Na raiz do projeto, o exemplo seguinte reproduz as contagens e a auditoria temporal sem treinar modelos. Os gráficos comparam as classes no treino.

```python
from src import data as D, visualization as V

x, y, ids = D.load_ctg(return_ids=True)
parts = D.stratified_split(y)
train = parts["train"]
print(D.split_counts(y, parts))
print(D.recording_overlap(ids, parts))
for fold in D.stratified_folds(y, train):
    print(D.recording_overlap(ids, fold))
print(V.correlated_pairs(x.iloc[train]))
figure = V.plot_distributions(x.iloc[train], "ctg", y[train])
```

As duas fontes da UCI indicam licença [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
