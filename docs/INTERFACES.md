# Dados, avaliação e integração com a rede

## Reproduzir a validação

Na raiz do repositório, usa um ambiente virtual e os [dois ficheiros da UCI](DATASETS.md). Estes comandos reproduzem as dependências diretas verificadas em Python 3.9.7. O ficheiro de dependências da implementação de afinação cobre a leitura dos dados. Os gráficos, modelos de referência, testes e execução do notebook precisam também dos pacotes indicados abaixo.

```sh
python -m pip install numpy==2.0.2 pandas==2.3.3 xlrd==2.0.2 matplotlib==3.9.4 scikit-learn==1.6.1
python -m pip install ipykernel==6.31.0 nbformat==5.10.4 nbclient==0.10.2
python -B -m unittest discover -s tests -v
```

Num ambiente com Jupyter, abre [bank_marketing.ipynb](../notebooks/bank_marketing.ipynb), seleciona o kernel deste ambiente e executa todas as células por ordem. O notebook conserva as figuras e tabelas de validação. As secções de treino das redes apresentam as configurações previstas. Para conferir a execução num kernel novo sem substituir os outputs guardados, usa o seguinte bloco a partir da raiz.

```python
from pathlib import Path
import nbformat
from nbclient import NotebookClient

path = Path("notebooks/bank_marketing.ipynb")
nb = nbformat.read(path, as_version=4)
NotebookClient(nb, kernel_name="python3", timeout=240,
               resources={"metadata": {"path": str(path.parent)}}).execute()
nbformat.validate(nb)
```

Sem os dois ficheiros UCI, sete testes desta componente ficam assinalados como ignorados. Os testes com dados artificiais continuam a verificar as interfaces e os casos de fronteira. Os testes dos otimizadores usam orçamentos curtos. Os valores artificiais servem exclusivamente para testes. A leitura de Excel utiliza `xlrd` através do pandas. O uso de scikit-learn limita-se à referência logística e à verificação independente das métricas.

## Exemplo mínimo de desenvolvimento

```python
from src import data as D, metrics as M, baselines as B, visualization as V

bank, y = D.load_bank()
ctg, yc, ids = D.load_ctg(return_ids=True)
parts = D.stratified_split(y)
folds = D.stratified_folds(y, parts['train'])
prep = D.prepare_split(bank, y, parts, 'bank')
state = prep['state']
val = prep['validation']
models = B.fit_baselines(prep)
ref = B.evaluate_baselines(models, val)
p = ref['logistic']['probabilities']
yv = val['y']
pred = (p >= 0.5).astype(int)
metrics = M.evaluate(yv, p)
```

`dataset` é a string `'bank'` ou `'ctg'`. As linhas de X e as entradas de y têm sempre a mesma ordem. Usam-se índices posicionais globais, inteiros desde zero, mesmo nos folds. `n` designa o número de linhas do conjunto passado à função, `d` o número de entradas, `K` o número de classes (2 ou 3) e `t` o número de pontos de um histórico. Os cálculos reais usam float64. Índices, contagens e rótulos são inteiros. As funções com nomes começados por sublinhado são internas.

## Dados e partições · D

| Função e exemplo | Argumentos e objetivo | Devolução |
|---|---|---|
| `D.load_bank('data/bank.csv')` | `path` opcional, str ou Path. CSV com separador ponto e vírgula. | Par DataFrame (4521,16), y (4521,). Inclui duration para EDA. |
| `D.load_ctg('data/CTG.xls', return_ids=True)` | `path` opcional, str ou Path. `return_ids` bool, por omissão False. | Par DataFrame (2126,21), y (2126,). Com True acrescenta DataFrame (2126,5) com FileName, Date, SegFile, b e e. |
| `D.inspect_data(bank, y, 'bank')` | `frame` DataFrame original, `y` vetor e `dataset`. Audita os domínios. | dict com tabela `variables`, vetor `classes`, contagens `duplicate_rows`, `duplicate_inputs` e verificações próprias do dataset. |
| `D.recording_overlap(ids, D.stratified_split(yc))` | `ids` de CTG e `parts` dict de índices. | DataFrame por par de conjuntos. `rows_*` conta segmentos de gravações comuns, `overlap_*` conta segmentos que se cruzam no tempo e `overlap_pairs` conta pares. |
| `D.stratified_split(y, seed=42)` | `y` inteiro (n,), `seed` int. Fixa treino, validação e teste. | dict com vetores disjuntos `train`, `validation` e `test`. |
| `D.stratified_folds(y, parts['train'], k=5, seed=42)` | `y` completo, `train_indices` de treino externo, `k` e `seed` inteiros. | Lista de k dicionários com vetores `train` e `validation`. |
| `D.split_counts(y, folds[0])` | `y` completo e `parts` externo ou fold. | DataFrame, uma linha por subconjunto, K classes e total. |
| `D.class_weights(y[parts['train']], 2)` | `y_train` (n,), `n_classes` opcional para detetar classes ausentes. | Vetor (K,) com peso por classe. Lança ValueError se algum efetivo for zero. |
| `D.fit_preprocessor(bank.iloc[parts['train']], 'bank')` | `train` DataFrame só de treino, `dataset`. | dict com dataset, medians, mean, scale, levels, names e skewness. Listas one-hot ordenadas. |
| `D.transform(bank.iloc[parts['validation']], state)` | `frame` e `state` ajustado. Ignora duration e quaisquer colunas fora das entradas permitidas. | X (n,d), finito e na ordem de `state['names']`. |
| `D.prepare_fold(train, validation, dataset='bank')` | Dois DataFrames brutos, por ordem posicional. Ajusta só no primeiro. | Duas matrizes float64 compatíveis com `tuning.py`. |
| `D.prepare_split(bank, y, folds[0], 'bank')` | `frame` e `y` completos, `parts` e `dataset`. Ajusta de novo em cada chamada. | dict com `state`, `weights`, `train` e `validation`. Cada subconjunto contém X, y e Y. |
| `D.prepare_test(bank, y, parts, state, decisions_fixed=True)` | `frame`, `y`, partição completa, estado do treino externo, confirmação bool obrigatória para abrir. | dict com X e y. Chamar uma vez depois de congelar todas as decisões e partilhar a matriz. |

**Passa `subset["y"]` à rede, aos otimizadores e às métricas.** O vetor de índices tem forma (n,). Bank usa 0/1 para No/Yes e CTG usa 0/1/2 para Normal/Suspect/Pathologic. `subset["Y"]` é uma representação auxiliar de dimensão (n,1) ou (n,3). A interface de `network.py` rejeita matrizes one-hot.

Bank tem X (3165,51) e (678,51) no treino e na validação. CTG tem X (1488,21) e (319,21). Obtém sempre a dimensão de entrada a partir da matriz de cada fold. O vocabulário pode variar. Uma categoria nova fica com zeros no respetivo bloco.

## Validação cruzada com `src/tuning.py`

O exemplo seguinte prepara os argumentos para a versão de `tuning.py` disponível em `main`. Depende do exemplo mínimo e usa apenas os 70% de treino. A função `D.stratified_folds` devolve índices globais. Os índices de `tuning.stratified_kfold` são relativos a `outer` e coincidem depois da conversão `outer[indices]` com cinco folds e semente 42.

```python
from functools import partial

outer = parts["train"]
jobs = D.study_plan("bank", budget=500)["tuning"]
group = [j for j in jobs if j["architecture"] == "A" and j["algorithm"] == "GD"]
options = dict(
    X=bank.iloc[outer], y=y[outer], architecture="A", task="binary", algorithm="gd",
    rates=sorted({j["learning_rate"] for j in group}),
    seeds=sorted({j["seed"] for j in group}),
    n_splits=5, fold_seed=42, max_epochs=group[0]["max_epochs"],
    batch_size=group[0]["batch_size"],
    prepare_fold=partial(D.prepare_fold, dataset="bank"),
)
```

Para executar a afinação na fase experimental, usa `tuning.tune_learning_rates(**options)` com cada par de arquitetura e algoritmo. Para CTG usa os dados e índices CTG, `dataset="ctg"` e `task="multiclass"`. Cada chamada devolve `runs`, `summary` e `best_learning_rate`. Guarda os resultados completos. Se a taxa for `None`, nenhuma candidata teve mediana finita.

O plano do notebook define seis valores logarítmicos de 10⁻⁴ a 10⁻¹ para GD e de 10⁻⁵ a 10⁻² para Adam, sementes 31–35 e orçamento de 500 épocas equivalentes. Passa estes parâmetros explicitamente. A versão de desenvolvimento de `tuning.py` usa por omissão a mesma grelha para ambos, sementes 101–105 e orçamento de 100. A opção por uma grelha específica de cada algoritmo requer chamadas separadas. A configuração final deve ser comum aos dois módulos antes de iniciar as experiências.

Para usar a seleção devolvida por `tuning.py`, guarda as seis taxas num dicionário `selected[arquitetura, algoritmo]` com as chaves de algoritmo `"GD"` e `"Adam"`. Passa-o a `D.study_plan(dataset, selected=selected)`. A função `D.select_learning_rates` recebe os registos do próprio plano. Para converter uma execução de `tuning.py`, associa o `job` pelo par, taxa, semente e fold, e usa `M.validation_record(job, run["history"], run["elapsed_seconds"], run["gradient_evaluations"])`. Conserva `run["n_validation"]` no registo convertido para ponderar a média dos folds.

## Avaliação · M

Nos exemplos seguintes, `P` é uma matriz float64 (n,3) com probabilidades CTG, `z` são logits com a forma da saída, `yc` corresponde às n linhas de P. Para Bank usar `p` (n,) ou (n,1). Todas as métricas usam valores entre 0 e 1, salvo contagens e perdas. As funções de curvas recebem uma classe positiva de cada vez.

| Função e exemplo | Argumentos e objetivo | Devolução |
|---|---|---|
| `M.confusion_matrix(yv, pred, 2)` | `y`, `predicted` vetores de índices e `n_classes` opcional. | Matriz inteira (K,K), linhas reais, colunas previstas. |
| `M.classification_metrics(yv, pred, 2)` | Mesmos argumentos. Agrega decisões discretas. | dict com matriz, support, precision, recall, f1 (vetores K), accuracy, balanced_accuracy e as nove médias escalares. |
| `M.binary_cross_entropy(yv, p)` | `y` e `probabilities` binárias. | Escalar, BCE média em nats. |
| `M.categorical_cross_entropy(yc, P)` | `y` e `probabilities` (n,K). | Escalar, CE média em nats. |
| `M.logit_cross_entropy(yv, z)` | `y` e `logits` (n,), (n,1) ou (n,K). | Escalar, CE média estável mesmo com logits extremos. |
| `M.roc_curve(yv, p)` | `y` binário e `scores` de probabilidade. | Tuplo FPR, TPR, limiares decrescentes. Todos com u+1 posições para u valores distintos, começando em +∞ no limiar. |
| `M.roc_auc(yv, p)` | `y` e `scores`. | Escalar, área da ROC ou NaN se faltar uma classe real. |
| `M.precision_recall_curve(yv, p)` | `y` e `scores`. | Tuplo precisão, recall (u+1), limiares crescentes (u,). Último ponto (1,0). |
| `M.average_precision(yv, p)` | `y` e `scores`. | Escalar, soma por degraus, zero sem positivos. |
| `M.select_threshold(yv, p)` | `y_validation` e `p_validation` binários. | Float que maximiza o F1 positivo com decisão ≥. Prefere o maior limiar empatado. Sem positivos usa 0,5. |
| `M.evaluate(yv, p, threshold=0.5, logits=z)` | `y`, `probabilities`, `threshold` opcional para Bank, `logits` opcionais para a perda. | dict das métricas discretas mais `cross_entropy`, `threshold`, `roc_auc` e `average_precision` no Bank. Em CTG usa argmax e devolve vetores com sufixo `_ovr` e médias com prefixo `macro_` para o ranking. |

Os prefixos `micro_`, `macro_` e `weighted_` combinam com `precision`, `recall` e `f1`. O suporte zero exclui a classe apenas da balanced accuracy entre as médias de recall não ponderadas. As métricas individuais indefinidas recebem zero. A macro-AUC fica indefinida se uma das AUC for indefinida.

## Referências · B

| Função e exemplo | Argumentos e objetivo | Devolução |
|---|---|---|
| `B.fit_baselines(prep, seed=42)` | `prepared` de D.prepare_split e `seed` int. | dict com classe maioritária, estimador logístico, K, tempos de treino e limiar de validação no Bank. |
| `B.evaluate_baselines(models, val)` | `models` ajustados e `subset` com X e y. | dict por majority, logistic e, no Bank, logistic_tuned. Cada entrada contém probabilities, metrics e seconds. |
| `B.baseline_table(ref)` | `results` da avaliação. | DataFrame por modelo, com métricas escalares e classes separadas por coluna. |
| `B.verify_metrics(yv, p, threshold=0.5)` | `y`, `probabilities` e `threshold` como em M.evaluate. | DataFrame com metric, own, sklearn e absolute_difference, uma linha por elemento. |

## Configurações e registos de execução

| Função e exemplo | Argumentos e objetivo | Devolução |
|---|---|---|
| `D.study_plan('bank', budget=500, selected=None)` | `dataset`, limite inteiro comum e dict opcional das taxas selecionadas. | dict de listas de configurações. Por dataset, `tuning` 900, `final` 270, `imbalance` 90. |
| `D.select_learning_rates(tuning_runs)` | `runs` com 900 registos da fase tuning de um dataset. | Par dict indexado por (arquitetura, algoritmo) e DataFrame de 36 taxas com CE mediana. |
| `M.epoch_equivalents([0, n, n], n, [0, 2, 1])` | `samples_processed` por intervalo, `n_train` int e `extra_full_gradients` vetor ou escalar extra por intervalo, por omissão zero. | Vetor cumulativo (t,). No exemplo resulta [0,3,5]. |
| `M.validation_record(job, hist, seconds, grads, yv, p, weights=None)` | `job` do plano, `history` dict, `seconds` float e `gradient_evaluations` total. `y_validation` e `probabilities` do melhor estado, `weights` vetor ou None, `failure` mensagem opcional, `diverged` bool. | dict com job, histórico, custo, falha, índice `best_epoch`, `best_cost`, `validation_ce`, `validation_macro_f1`, limiar e métricas. Sem previsões, a afinação conserva a CE e o F1 quando disponível. |
| `M.score_frozen_run(record, yt, pt, zt, decisions_fixed=True)` | `record` final ou ponderado, `y` de teste, `probabilities` e `logits` do estado já escolhido. | Atualiza uma vez `record['metrics']` com `default` e, no Bank, `tuned`. Guarda `scores` no Bank. Devolve None. |
| `print(D.encode_runs(runs))` | `runs` lista de registos completos de uma fase. | Texto JSON comprimido em gzip e codificado em Base64. Imprimir sem truncar para preservar os históricos. |
| `D.decode_runs(text)` | `text` copiado do output correspondente. | Lista de dicionários com listas Python. Valores não finitos são null no JSON. Consultar a indicação de falha. |

O plano usa `architecture` A/B/C, `algorithm` GD/Adam/BFGS, `hidden` tuplo, `seed`, `fold` de 0 a 4 ou None, `learning_rate`, `weighted`, `phase` e opções. Treinar a afinação com o fold indicado e reconstruir o plano com `selected` antes dos treinos definitivos. Só o BFGS fica então sem taxa. O executor deve copiar o mesmo vetor inicial para os três algoritmos, usar `default_rng(seed)` separado para as permutações e medir o treino com `perf_counter()`. Passar pesos apenas à perda ponderada. A CE de validação para comparar estados fica sem pesos.

O dicionário de opções para cada otimizador é `{**job, "class_weights": weights}`. Usa `weights = prep["weights"]` na fase ponderada e `None` nas restantes. O plano passa `max_epochs` e as opções BFGS `max_iter`, `alpha0`, `rho`, `c1`, `max_backtracks` e `grad_tol`. Até 39 reduções do passo dão até 40 ensaios, contando o inicial.

Os otimizadores devolvem `theta, hist`. Passa `hist["elapsed_time"]` e `hist["n_evals"]` ao registo. O eixo `epoch_equivalents` já inclui o custo dos gradientes da pesquisa linear. As chamadas de gradiente de mini-batch têm custo proporcional à fração do treino processada. Evita somar o mesmo trabalho novamente.

O registo aceita `val_loss` ou `validation_loss` em conjunto com `train_loss` e `epoch_equivalents`. O índice `best_epoch` conta desde o estado inicial, e `best_cost` indica o respetivo trabalho acumulado. O histórico de `validation_macro_f1` por época é opcional. Para obter o F1 no melhor estado e fixar o limiar de Bank, passa os rótulos e as probabilidades de validação produzidas por `network.predict_proba(theta, layers, Xva, task)`. A perda da rede no teste usa os logits de `network.forward_logits(theta, layers, Xtest)`.

Uma falha ou divergência preserva o histórico parcial e penaliza a repetição inteira com custo de seleção infinito. Na afinação, a média da CE sobre os cinco folds é ponderada por `n_validation` quando disponível. Se nenhum registo indicar o tamanho, os folds recebem peso igual. A mediana das cinco repetições decide a taxa. Em caso de empate, vence a menor.

### Integração para entrega

1. Reúne as funções, constantes e imports em `ann_lib.py`, elimina imports relativos e adapta as chamadas no notebook para usar a biblioteca única. Preserva as docstrings.
2. Guarda os parâmetros do melhor estado de cada execução até fixar todas as escolhas na validação. Prepara o teste uma vez por dataset e partilha a matriz pelas redes e referências. A confirmação `decisions_fixed=True` é explícita. Cabe ao executor garantir uma única abertura por dataset.
3. No `main_assignment3.ipynb`, imprime os arquivos completos por fase e dataset, além das tabelas e figuras legíveis. Divide por arquitetura se necessário. Verifica a leitura dos arquivos guardados com `D.decode_runs` e regista a duração total do estudo.

## Exploração e resultados · V

As funções `plot_` devolvem uma Figure do Matplotlib. Mostrar com `plt.show()` ou guardar com `fig.savefig('figure.pdf', bbox_inches='tight')`. Nos exemplos `train` é o DataFrame de treino do Bank, `ty` são os rótulos alinhados e `xctg`, `cy` os equivalentes CTG. `runs` é uma lista de registos de um dataset, incluindo `final` e `imbalance` para a última comparação. `decision` é `'default'` ou, no Bank, `'tuned'`. `group` é a lista de uma combinação. `axis` aceita `'epoch_equivalents'` e `'elapsed_seconds'`.

| Exemplo | Argumentos e resultado |
|---|---|
| `V.plot_classes(y, 'bank')` | `y` e `dataset`. Barras com contagens e percentagens. |
| `V.plot_distributions(train, 'bank', ty)` | `frame`, `dataset` e `y` opcional. Um histograma por coluna numérica. Sem y mostra contagens globais. |
| `V.plot_categories(train, ty)` | `frame` e `y` opcional. Com y mostra taxas por job, month e poutcome. Sem y mostra as nove categorias. |
| `V.plot_bank_checks(train)` | `frame`. Frequências de unknown, pdays e caixa de balance. |
| `V.plot_correlation(xctg)` | `frame`. Matriz de Pearson sobre colunas numéricas. |
| `V.correlated_pairs(xctg, minimum=0.8)` | `frame` e limite absoluto float. DataFrame de pares únicos e r. |
| `V.plot_ctg_scatter(xctg, cy)` | `frame` e `y`. Três pares de variáveis com cor e símbolo por classe. |
| `V.box_statistics(train.balance)` | `values` vetor real finito. dict com quartis, mediana, IQR, limites, extremos internos e vetor de outliers. |
| `V.outlier_table(train)` | `frame`. DataFrame com estatísticas de Tukey e número de valores sinalizados por coluna. |
| `V.history_quantiles(group, 'train_loss')` | `runs`, chave `loss` de treino ou validação e `axis` opcional. DataFrame com eixo, q1, median, q3 e n disponível em cada ponto. |
| `V.plot_training(runs, 'C', axis='epoch_equivalents')` | `runs`, `architecture` e `axis`. Dois painéis em escala logarítmica, três algoritmos e IQR. |
| `V.summary_tables(runs, 'default')` | `runs` e `decision`. Par de DataFrames, resumo 3 × 3 e detalhe com médias, desvios amostrais, extremos, duração e falhas. |
| `V.mean_confusion(group)` | `runs` e `decision`. Matriz real (K,K) da média após normalização por linha. Linhas vazias recebem zero. |
| `V.plot_confusions(runs)` | `runs` e `decision`. Nove matrizes em escala comum. |
| `V.plot_boxes(runs)` | `runs` e `decision`. Nove caixas manuais de macro-F1. |
| `V.representative_runs(runs)` | `runs`. Lista de três registos escolhidos pela melhor mediana de macro-F1 de validação e proximidade à mediana. Desempate por seed. |
| `V.plot_curves(yv, {'Logistic': p})` | `y` e `series` dict de nomes para vetores (n,). Painéis ROC e PR. Para as redes usar os `scores` dos três registos escolhidos antes do teste. |
| `V.plot_class_metrics(runs)` | `runs` e `decision`. Nove painéis de médias de precisão, recall e F1 por classe. |
| `V.imbalance_table(runs)` | `runs`. DataFrame de 12 linhas Bank ou 6 CTG com médias nas seeds emparelhadas do Adam e efetivos. |
| `V.plot_imbalance(runs)` | `runs`. Uma figura com três painéis de comparação das perdas e decisões. |

Os gráficos usam as execuções bem-sucedidas e o resumo regista as falhas. Nas curvas de treino, entre duas medições usa-se a última já observada e não se extrapola para lá do fim individual. Reportar o número de execuções ainda observadas em caudas com paragens antecipadas. A comparação ponderada restringe-se às seeds que têm os dois resultados.
