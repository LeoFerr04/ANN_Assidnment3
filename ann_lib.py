"""Artificial Neural Networks — Assignment 3 (2026/27).

Self-contained NumPy implementation for Bank Marketing and Cardiotocography.
Consolidates the group's validated development modules in one library.
The only other required code file is main_assignment3.ipynb.
"""

from itertools import combinations, product
import numpy as np
import pandas as pd
from time import perf_counter
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import contextlib
import hashlib
import json
import multiprocessing as mp
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

COMMIT04_PROTOCOL_SHA256 = "75545e53a74b3e282169fd9430885d8cb5cfba6c61d14b7f158b936a5e2d4816"
CONSOLIDATED_CORE_SHA256 = "c97af3b73d8b05beb35a763832360de8a6df52551ffa9b0005989a0ee00c92ec"

# BEGIN TRAINING_CORE
# ===== DATA =====

BANK_NUMERIC = ['age', 'balance', 'day', 'duration', 'campaign', 'pdays', 'previous']
BANK_LEVELS = {
    'job': 'admin. blue-collar entrepreneur housemaid management retired self-employed services student technician unemployed unknown',
    'marital': 'divorced married single',
    'education': 'primary secondary tertiary unknown',
    'default': 'no yes', 'housing': 'no yes', 'loan': 'no yes',
    'contact': 'cellular telephone unknown',
    'month': 'jan feb mar apr may jun jul aug sep oct nov dec',
    'poutcome': 'failure other success unknown',
}
CTG_FEATURES = ['LB', 'AC', 'FM', 'UC', 'DL', 'DS', 'DP', 'ASTV', 'MSTV', 'ALTV',
                'MLTV', 'Width', 'Min', 'Max', 'Nmax', 'Nzeros', 'Mode', 'Mean',
                'Median', 'Variance', 'Tendency']
CLASS_NAMES = {'bank': ['No', 'Yes'], 'ctg': ['Normal', 'Suspect', 'Pathologic']}


def load_bank(path='data/bank.csv'):
    """Lê a amostra Bank e devolve as 16 colunas para EDA e y inteiro (n,)."""
    frame = pd.read_csv(path, sep=';')
    if len(frame) != 4521 or set(frame) != set(BANK_NUMERIC + list(BANK_LEVELS) + ['y']):
        raise ValueError('Expected the 4,521-row bank.csv sample and its original columns')
    y = frame.pop('y').map({'no': 0, 'yes': 1})
    if y.isna().any():
        raise ValueError('Missing or invalid bank target')
    return frame, y.to_numpy(dtype=np.int64)


def load_ctg(path='data/CTG.xls', return_ids=False):
    """Lê as 21 medições de Data e NSP−1. Opcionalmente devolve os IDs em separado."""
    with pd.ExcelFile(path, engine='xlrd') as book:
        sheet = book.parse('Data', header=None)
        raw = book.parse('Raw Data')
    # A primeira série AC ... DP contém contagens. K:AE contém as taxas por segundo.
    if list(sheet.iloc[1, 10:31]) != CTG_FEATURES or sheet.iloc[1, 45] != 'NSP':
        raise ValueError('Unexpected CTG layout')
    valid = sheet[45].isin([1, 2, 3])
    frame = sheet.loc[valid, 10:30].astype(np.float64).reset_index(drop=True)
    frame.columns = CTG_FEATURES
    y = sheet.loc[valid, 45].to_numpy(dtype=np.int64) - 1
    raw = raw.loc[raw.NSP.isin([1, 2, 3])].reset_index(drop=True)
    # Conferir a ordem dos segmentos antes de associar os identificadores.
    if (len(frame) != 2126 or len(raw) != len(frame) or (raw.e <= raw.b).any()
            or not np.array_equal(raw.NSP, y + 1)
            or not np.array_equal(raw[['b', 'e']], sheet.loc[valid, [0, 1]])):
        raise ValueError('Invalid or misaligned CTG segments')
    if return_ids:
        return frame, y, raw[['FileName', 'Date', 'SegFile', 'b', 'e']].copy()
    return frame, y


def _clean_inputs(frame, dataset):
    """Aplica regras de domínio fixas. Os valores inválidos passam a omissos."""
    if dataset == 'ctg':
        clean = frame[CTG_FEATURES].apply(pd.to_numeric, errors='coerce').astype(float)
        for col in CTG_FEATURES:
            if col == 'Tendency':
                clean[col] = clean[col].where(clean[col].isin([-1, 0, 1]))
            else:
                clean[col] = clean[col].where(clean[col] >= 0)
        for col in ['ASTV', 'ALTV']:
            clean[col] = clean[col].where(clean[col] <= 100)
    elif dataset == 'bank':
        clean = frame[list(BANK_LEVELS)].copy()
        for col in BANK_LEVELS:
            clean[col] = clean[col].astype('string').str.strip().replace('', pd.NA)
        minimum = {'age': 1, 'day': 1, 'campaign': 1, 'pdays': -1}
        for col in BANK_NUMERIC:
            if col == 'duration' and col not in frame:
                continue
            values = pd.to_numeric(frame[col], errors='coerce').astype(float)
            lower = -np.inf if col == 'balance' else minimum.get(col, 0)
            clean[col] = values.where((values >= lower) & (values % 1 == 0))
        # Não há ano no ficheiro. Aceita-se 29 de fevereiro.
        limits = dict(zip(BANK_LEVELS['month'].split(), [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]))
        clean['day'] = clean.day.where(clean.day <= clean.month.map(limits).fillna(31))
    else:
        raise ValueError('Expected bank or ctg')
    return clean.replace([np.inf, -np.inf], np.nan)


def inspect_data(frame, y, dataset):
    """Resume domínios, omissões, sentinelas e repetições sem apagar observações."""
    clean = _clean_inputs(frame, dataset)
    missing = frame[clean.columns].isna().sum()
    invalid = clean.isna().sum() - missing
    extra = {}
    if dataset == 'bank':
        for col, levels in BANK_LEVELS.items():
            invalid[col] += (clean[col].notna() & ~clean[col].isin(levels.split())).sum()
        extra = {'never_contacted': int((clean.pdays == -1).sum()),
                 'inconsistent_previous': int(((clean.pdays == -1) != (clean.previous == 0)).sum()),
                 'negative_balance': int((clean.balance < 0).sum())}
    else:
        extra['width_mismatch'] = int((clean.Width != clean.Max - clean.Min).sum())
    numeric = clean.select_dtypes('number')
    summary = pd.DataFrame({'type': frame.dtypes, 'missing': missing, 'invalid': invalid,
                            'unknown': clean.eq('unknown').sum(), 'unique': clean.nunique(),
                            'min': numeric.min(), 'max': numeric.max(), 'skew': numeric.skew()})
    return {'variables': summary, 'classes': np.bincount(y),
            'duplicate_rows': int(clean.assign(target=np.asarray(y)).duplicated().sum()),
            'duplicate_inputs': int(clean.drop(columns='duration', errors='ignore').duplicated().sum()),
            **extra}


def recording_overlap(ids, parts):
    """Conta gravações comuns e segmentos com sobreposição temporal positiva."""
    data = ids.assign(FileName=ids['FileName'].str.strip().str.lower())
    rows = []
    for left, right in combinations(parts, 2):
        a, b = data.iloc[parts[left]], data.iloc[parts[right]]
        pairs = a.merge(b, on='FileName')
        # Os segmentos [b,e) cruzam-se se cada início preceder o outro fim.
        overlap = pairs[(pairs.b_x < pairs.e_y) & (pairs.b_y < pairs.e_x)]
        rows.append([left, right, pairs.FileName.nunique(), pairs.SegFile_x.nunique(),
                     pairs.SegFile_y.nunique(), overlap.SegFile_x.nunique(),
                     overlap.SegFile_y.nunique(), len(overlap)])
    return pd.DataFrame(rows, columns=['left', 'right', 'recordings', 'rows_left', 'rows_right',
                                       'overlap_left', 'overlap_right', 'overlap_pairs'])


def _check_partition(parts, expected):
    """Exige cobertura exata dos índices, sem repetições."""
    arrays = [np.asarray(idx) for idx in parts.values()]
    if any(idx.ndim != 1 or not idx.size or idx.dtype.kind not in 'iu' for idx in arrays):
        raise ValueError('Expected non-empty vectors of integer positions')
    actual = np.concatenate(arrays)
    if len(np.unique(actual)) != len(actual) or not np.array_equal(np.sort(actual), np.sort(expected)):
        raise ValueError('Missing, overlapping or unexpected indices')


def stratified_split(y, seed=42):
    """Divide cada classe em 70/15/15 e devolve índices globais em três vetores."""
    y = np.asarray(y).ravel()
    rng = np.random.default_rng(seed)
    parts = {'train': [], 'validation': [], 'test': []}
    # Distribuir os restos pelos maiores resíduos evita acumular arredondamentos.
    labels, counts = np.unique(y, return_counts=True)
    quotas = 0.7 * counts
    sizes = np.floor(quotas).astype(int)
    extra = round(0.7 * len(y)) - sizes.sum()
    sizes[np.argsort(sizes - quotas, kind='stable')[:extra]] += 1
    remainder = 0
    for label, n_train in zip(labels, sizes):
        indices = rng.permutation(np.flatnonzero(y == label))
        n_val, remainder = divmod(len(indices) - n_train + remainder, 2)
        if n_val == 0 or n_train + n_val >= len(indices):
            raise ValueError('Too few observations for a stratified split')
        chunks = np.split(indices, [n_train, n_train + n_val])
        for name, chunk in zip(parts, chunks):
            parts[name].append(chunk)
    result = {name: rng.permutation(np.concatenate(chunks)) for name, chunks in parts.items()}
    _check_partition(result, np.arange(len(y)))
    return result


def stratified_folds(y, train_indices, k=5, seed=42):
    """Cria k pares treino/validação usando apenas índices globais de treino."""
    y = np.asarray(y).ravel()
    train = np.asarray(train_indices)
    if (train.ndim != 1 or train.size == 0 or train.dtype.kind not in 'iu'
            or np.any((train < 0) | (train >= len(y)))
            or not isinstance(k, (int, np.integer)) or k < 2 or k > train.size):
        raise ValueError('Invalid indices or k')
    _check_partition({'train': train}, train)
    rng = np.random.default_rng(seed)
    buckets = [[] for _ in range(k)]
    offset = 0
    for label in np.unique(y[train]):
        indices = rng.permutation(train[y[train] == label])
        if len(indices) < k:
            raise ValueError('Need at least k training observations per class')
        # Mesma distribuição circular e ordem de baralhamento de tuning.stratified_kfold.
        for j in range(k):
            buckets[(j + offset) % k].append(indices[j::k])
        offset = (offset + len(indices)) % k
    folds = []
    for bucket in buckets:
        val = rng.permutation(np.concatenate(bucket))
        fit = rng.permutation(train[~np.isin(train, val)])
        fold = {'train': fit, 'validation': val}
        _check_partition(fold, train)
        folds.append(fold)
    _check_partition({i: f['validation'] for i, f in enumerate(folds)}, train)
    return folds


def split_counts(y, parts):
    """Devolve uma tabela de contagens por classe e subconjunto."""
    y = np.asarray(y).ravel()
    counts = {name: np.bincount(y[idx], minlength=y.max() + 1) for name, idx in parts.items()}
    table = pd.DataFrame(counts).T
    table['total'] = table.sum(axis=1)
    return table


def class_weights(y_train, n_classes=None):
    """Devolve w[c] = n / (K n_c) para rótulos consecutivos a partir de zero."""
    y = np.asarray(y_train).ravel()
    counts = np.bincount(y, minlength=n_classes or 0)
    if len(y) == 0 or np.any(counts == 0) or (n_classes is not None and len(counts) != n_classes):
        raise ValueError('Every training class must be represented')
    return len(y) / (len(counts) * counts)


def _feature_blocks(frame, dataset):
    """Separa as variáveis contínuas, os indicadores e as categorias antes do ajuste."""
    clean = _clean_inputs(frame.drop(columns='duration', errors='ignore'), dataset)
    if dataset == 'ctg':
        return clean, pd.DataFrame(index=clean.index), pd.DataFrame(index=clean.index)
    categories = clean[list(BANK_LEVELS)].fillna('unknown')
    numeric = clean.drop(columns=list(BANK_LEVELS))
    # A falta de contacto anterior tem significado próprio. Não equivale a -1 dias.
    flags = pd.DataFrame({'never_contacted': numeric.pdays.eq(-1).astype(float)})
    numeric['pdays'] = numeric.pdays.mask(numeric.pdays == -1)
    # O saldo pode ser negativo. Comprimir as caudas sem perder o sinal.
    numeric['balance'] = np.sign(numeric.balance) * np.log1p(numeric.balance.abs())
    for col in ['campaign', 'previous']:
        numeric[col] = np.log1p(numeric[col])
    return numeric, flags, categories


def fit_preprocessor(train, dataset):
    """Ajusta imputação, standardização e níveis one-hot apenas no treino."""
    numeric, flags, categories = _feature_blocks(train, dataset)
    if train.empty:
        raise ValueError('Empty training data')
    medians = numeric.median().fillna(0.0)
    filled = numeric.fillna(medians)
    std = filled.std(ddof=0)
    levels = {col: sorted(categories[col].unique()) for col in categories}
    names = list(numeric) + list(flags)
    names += [f'{col}={value}' for col in levels for value in levels[col]]
    return {'dataset': dataset, 'medians': medians, 'mean': filled.mean(),
            'scale': std.mask(std == 0, 1.0), 'levels': levels, 'names': names,
            'skewness': pd.DataFrame({'raw': train[list(numeric)].apply(
                pd.to_numeric, errors='coerce').skew(), 'prepared': filled.skew()})}


def transform(frame, state):
    """Aplica o estado fixo e devolve X float64 (n,d), sem ajustar estatísticas."""
    numeric, flags, categories = _feature_blocks(frame, state['dataset'])
    scaled = (numeric.fillna(state['medians']) - state['mean']) / state['scale']
    blocks = [scaled.to_numpy(), flags.to_numpy()]
    for col, levels in state['levels'].items():
        # Uma categoria inédita gera zeros em todo o bloco desta variável.
        values = categories[col].to_numpy()[:, None]
        blocks.append(values == np.asarray(levels)[None, :])
    x = np.column_stack(blocks).astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError('Non-finite transformed data')
    return x


def prepare_fold(train, validation, *, dataset):
    """Callback para tuning, ajustado exclusivamente às linhas de treino do fold."""
    state = fit_preprocessor(train, dataset)
    return transform(train, state), transform(validation, state)


def prepare_split(frame, y, parts, dataset):
    """Prepara treino e validação. O teste fica de fora até à avaliação final."""
    if set(parts) not in ({'train', 'validation'}, {'train', 'validation', 'test'}):
        raise ValueError('Expected a training fold or the full split')
    tr, va = parts['train'], parts['validation']
    used = np.union1d(tr, va)
    if (len(frame) != len(y) or np.size(y) != len(y)
            or np.any((used < 0) | (used >= len(y)))):
        raise ValueError('Rows, labels and positions must agree')
    if 'test' in parts:
        _check_partition(parts, np.arange(len(y)))
    else:
        _check_partition(parts, used)
    state = fit_preprocessor(frame.iloc[tr], dataset)
    labels = np.asarray(y).ravel()
    k = len(CLASS_NAMES[dataset])
    result = {'state': state, 'weights': class_weights(labels[tr], k)}
    for name, idx in [('train', tr), ('validation', va)]:
        target = labels[idx]
        result[name] = {'X': transform(frame.iloc[idx], state), 'y': target,
                        'Y': target[:, None].astype(float) if k == 2 else np.eye(k)[target]}
    return result


def study_plan(dataset, budget=500, selected=None):
    """Prepara as configurações por execução, sem treinar nem aceder ao teste."""
    if dataset not in CLASS_NAMES or budget < 1:
        raise ValueError('Invalid dataset or budget')
    hidden = {'A': (10,), 'B': (100,), 'C': (10,) * 10}
    grids = {'GD': np.logspace(-4, -1, 6), 'Adam': np.logspace(-5, -2, 6)}
    common = {'dataset': dataset, 'budget': budget, 'max_epochs': budget,
              'activation': 'tanh', 'init': 'Xavier',
              'output': 'sigmoid' if dataset == 'bank' else 'softmax',
              'split_seed': 42, 'restore': 'min_validation_loss'}
    options = {'GD': {'batch_size': 32},
               'Adam': {'batch_size': 32, 'beta1': .9, 'beta2': .999, 'epsilon': 1e-8},
               'BFGS': {'batch_size': None, 'alpha0': 1., 'rho': .5, 'c1': 1e-4,
                        'max_backtracks': 39, 'grad_tol': 1e-8, 'max_iter': budget}}
    plan = {'tuning': [], 'final': [], 'imbalance': []}
    for arch, layers in hidden.items():
        for algorithm, opt in options.items():
            base = {**common, **opt, 'architecture': arch, 'hidden': layers, 'algorithm': algorithm}
            rate = None
            if algorithm in grids:
                for lr, seed, fold in product(grids[algorithm], range(31, 36), range(5)):
                    plan['tuning'].append({**base, 'phase': 'tuning', 'seed': seed, 'fold': fold,
                                           'learning_rate': float(lr), 'weighted': False})
                if selected is not None:
                    rate = selected[arch, algorithm]
                    if not np.any(np.isclose(rate, grids[algorithm], rtol=1e-12, atol=0)):
                        raise ValueError('Learning rate outside grid')
            for seed in range(1, 31):
                # Reinicializar com a mesma semente e camadas em cada algoritmo.
                job = {**base, 'seed': seed, 'fold': None, 'learning_rate': rate}
                plan['final'].append({**job, 'phase': 'final', 'weighted': False})
                if algorithm == 'Adam':
                    plan['imbalance'].append({**job, 'phase': 'imbalance', 'weighted': True})
    return plan


def select_learning_rates(runs):
    """Minimiza a mediana das cinco médias de CE nos folds da mesma semente."""
    table = pd.DataFrame(runs)
    if table.empty or set(table.phase) != {'tuning'} or table.dataset.nunique() != 1:
        raise ValueError('Expected tuning runs for one dataset')
    keys = ['architecture', 'algorithm', 'learning_rate', 'seed', 'fold']
    expected = pd.DataFrame(study_plan(table.dataset.iloc[0])['tuning'])
    if not table.set_index(keys).index.sort_values().equals(expected.set_index(keys).index.sort_values()):
        raise ValueError('Incomplete, duplicate or unexpected tuning jobs')
    # Uma falha penaliza toda a repetição. Não se escolhe pela sobrevivência seletiva.
    ce = pd.to_numeric(table.validation_ce, errors='coerce')
    table['ce'] = ce.where(~table.failed & np.isfinite(ce), np.inf)
    # Ponderar pelo número de exemplos validados, tal como em tuning.py.
    if 'n_validation' in table:
        # Uma execução falhada pode não ter chegado à validação.
        sizes = table.n_validation.mask(table.failed & table.n_validation.isna(), 1)
        table['n_validation'] = sizes
        if not (np.isfinite(sizes) & (sizes > 0) & (sizes % 1 == 0)).all():
            raise ValueError('Invalid validation fold sizes')
        table['ce'] *= sizes
        sums = table.groupby(keys[:-1])[['ce', 'n_validation']].sum()
        means = sums.ce / sums.n_validation
    else:
        means = table.groupby(keys[:-1]).ce.mean()
    medians = means.groupby(level=keys[:3]).median()
    selected = {}
    for pair, group in medians.groupby(level=keys[:2]):
        if not np.isfinite(group.min()):
            raise ValueError(f'No reliable learning rate for {pair}')
        selected[pair] = float(group.idxmin()[2])
    return selected, medians.rename('median_validation_ce').reset_index()


def _json_value(value):
    """Converte matrizes e escalares NumPy para JSON, incluindo falhas numéricas."""
    if isinstance(value, dict):
        return {key: _json_value(v) for key, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def encode_runs(runs):
    """Produz texto JSON comprimido para imprimir integralmente num output Jupyter."""
    import base64
    import gzip
    import json

    payload = json.dumps(_json_value(runs), allow_nan=False, separators=(',', ':'))
    return base64.b64encode(gzip.compress(payload.encode(), mtime=0)).decode('ascii')


def decode_runs(text):
    """Recupera os registos, com listas em vez de arrays, a partir de um output."""
    import base64
    import gzip
    import json

    return json.loads(gzip.decompress(base64.b64decode(text)))


def prepare_test(frame, y, parts, state, *, decisions_fixed=False):
    """Transforma o teste uma única vez para partilha pelos modelos já fixados."""
    if not decisions_fixed:
        raise ValueError('Freeze preprocessing, models, epochs and thresholds first')
    if (len(frame) != len(y) or np.size(y) != len(y)
            or set(parts) != {'train', 'validation', 'test'}):
        raise ValueError('Expected matching rows, labels and a full split')
    _check_partition(parts, np.arange(len(y)))
    idx = parts['test']
    return {'X': transform(frame.iloc[idx], state), 'y': np.asarray(y).ravel()[idx]}


# ===== METRICS =====

def _metric_labels(y, k=None):
    """Verifica rótulos inteiros (n,) ou (n,1) antes da indexação."""
    values = np.asarray(y)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if (values.ndim != 1 or not values.size or not np.isfinite(values).all()
            or np.any(values < 0) or np.any(values != np.floor(values))
            or (k is not None and np.any(values >= k))):
        raise ValueError('Expected non-empty integer class indices in range')
    return values.astype(np.int64)


def _ratio(num, den):
    """Usa zero para precisão, revocação ou F1 com denominador nulo."""
    return np.divide(num, den, out=np.zeros_like(num, dtype=float), where=np.asarray(den) != 0)


def confusion_matrix(y, predicted, n_classes=None):
    """Conta pares (classe real, classe prevista) numa matriz inteira K × K."""
    y = _metric_labels(y, n_classes)
    pred = _metric_labels(predicted, n_classes)
    if y.size != pred.size:
        raise ValueError('Mismatched lengths')
    k = n_classes or int(max(y.max(), pred.max())) + 1
    return np.bincount(k * y + pred, minlength=k * k).reshape(k, k)


def classification_metrics(y, predicted, n_classes=None):
    """Calcula métricas por classe e agregadas a partir de uma matriz de confusão."""
    cm = confusion_matrix(y, predicted, n_classes)
    tp = np.diag(cm)
    support = cm.sum(axis=1)
    assigned = cm.sum(axis=0)
    # FP + TP = previsões. FN + TP = observações da classe.
    result = {'confusion_matrix': cm, 'support': support,
              'accuracy': tp.sum() / cm.sum(),
              'precision': _ratio(tp, assigned), 'recall': _ratio(tp, support),
              'f1': _ratio(2 * tp, assigned + support)}
    result['balanced_accuracy'] = result['recall'][support > 0].mean()
    for name in ['precision', 'recall', 'f1']:
        result['macro_' + name] = result[name].mean()
        result['weighted_' + name] = np.average(result[name], weights=support)
        # Com uma única classe prevista por exemplo, os três denominadores
        # micro reduzem-se a n (ou 2n no F1).
        result['micro_' + name] = result['accuracy']
    return result


def _probabilities(y, probabilities):
    """Valida probabilidades binárias ou uma distribuição por linha."""
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim == 2 and p.shape[1] == 1:
        p = p[:, 0]
    if p.ndim not in (1, 2) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Invalid probabilities')
    if p.ndim == 2 and not np.allclose(p.sum(axis=1), 1.0, atol=1e-8, rtol=0):
        raise ValueError('Rows must sum to one')
    y = _metric_labels(y, 2 if p.ndim == 1 else p.shape[1])
    if len(p) != len(y):
        raise ValueError('Mismatched lengths')
    return y, p


def binary_cross_entropy(y, probabilities):
    """Entropia cruzada média para P(y=1), com proteção nos extremos."""
    y, p = _probabilities(y, probabilities)
    if p.ndim != 1:
        raise ValueError('Expected a positive-class probability vector')
    eps = np.finfo(float).eps
    p = np.clip(p, eps, 1 - eps)
    return -np.mean(np.where(y == 1, np.log(p), np.log1p(-p)))


def categorical_cross_entropy(y, probabilities):
    """Entropia cruzada média das probabilidades (n,K) para rótulos inteiros."""
    y, p = _probabilities(y, probabilities)
    if p.ndim != 2:
        raise ValueError('Expected a probability matrix')
    eps = np.finfo(float).eps
    return -np.log(np.clip(p[np.arange(len(y)), y], eps, 1 - eps)).mean()


def logit_cross_entropy(y, logits):
    """Avalia diretamente os logits da rede sem saturar as perdas extremas."""
    z = np.asarray(logits, dtype=float)
    if z.ndim == 2 and z.shape[1] == 1:
        z = z[:, 0]
    if z.ndim not in (1, 2) or not np.isfinite(z).all() or len(z) != len(y):
        raise ValueError('Invalid logits')
    y = _metric_labels(y, 2 if z.ndim == 1 else z.shape[1])
    if z.ndim == 1:
        return np.logaddexp(0, (1 - 2 * y) * z).mean()
    shifted = z - z.max(axis=1, keepdims=True)
    return (np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(y)), y]).mean()


def _binary_counts(y, scores):
    """Acumula verdadeiros e falsos positivos no fim de cada bloco de empates."""
    y, scores = _probabilities(y, scores)
    if scores.ndim != 1:
        raise ValueError('Expected binary probabilities')
    order = np.argsort(-scores, kind='stable')
    sorted_scores = scores[order]
    last = np.flatnonzero(np.r_[np.diff(sorted_scores) != 0, True])
    tp = np.cumsum(y[order])[last]
    return tp, last + 1 - tp, sorted_scores[last]


def roc_curve(y, scores):
    """Devolve FPR, TPR e limiares decrescentes. Uma taxa indefinida é NaN."""
    tp, fp, thresholds = _binary_counts(y, scores)
    fpr = np.r_[0, fp] / fp[-1] if fp[-1] else np.full(len(fp) + 1, np.nan)
    tpr = np.r_[0, tp] / tp[-1] if tp[-1] else np.full(len(tp) + 1, np.nan)
    return fpr, tpr, np.r_[np.inf, thresholds]


def roc_auc(y, scores):
    """Integra a ROC por trapézios, atribuindo meio crédito a empates."""
    fpr, tpr, _ = roc_curve(y, scores)
    return np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2)


def precision_recall_curve(y, scores):
    """Devolve precisão, recall e limiares crescentes, com o ponto final (1,0)."""
    tp, fp, thresholds = _binary_counts(y, scores)
    precision = tp / (tp + fp)
    recall = tp / tp[-1] if tp[-1] else np.ones(len(tp))
    return np.r_[precision[::-1], 1.0], np.r_[recall[::-1], 0.0], thresholds[::-1]


def average_precision(y, scores):
    """Soma precisão vezes incremento de recall, sem interpolação linear."""
    precision, recall, _ = precision_recall_curve(y, scores)
    return -np.dot(np.diff(recall), precision[:-1])


def select_threshold(y_validation, p_validation):
    """Maximiza F1 positivo na validação. Em empate escolhe o maior limiar."""
    tp, fp, thresholds = _binary_counts(y_validation, p_validation)
    if tp[-1] == 0:
        return 0.5
    # F1 = 2 TP / (positivos reais + positivos previstos).
    return float(thresholds[np.argmax(2 * tp / (tp[-1] + tp + fp))])


def evaluate(y, probabilities, threshold=0.5, logits=None):
    """Reúne classificação, perda e ranking binário ou um-contra-resto."""
    y, p = _probabilities(y, probabilities)
    if not 0 <= threshold <= 1:
        raise ValueError('Threshold outside [0,1]')
    if p.ndim == 2 and p.shape[1] == 2:
        p = p[:, 1]
    if p.ndim == 1:
        result = classification_metrics(y, p >= threshold, 2)
        result.update(threshold=threshold, roc_auc=roc_auc(y, p),
                      average_precision=average_precision(y, p),
                      cross_entropy=binary_cross_entropy(y, p))
    else:
        k = p.shape[1]
        result = classification_metrics(y, p.argmax(axis=1), k)
        result['cross_entropy'] = categorical_cross_entropy(y, p)
        for name, score in [('roc_auc', roc_auc), ('average_precision', average_precision)]:
            values = np.array([score(y == c, p[:, c]) for c in range(k)])
            result[name + '_ovr'] = values
            result['macro_' + name] = values.mean()
    if logits is not None:
        result['cross_entropy'] = logit_cross_entropy(y, logits)
    return result


def epoch_equivalents(samples_processed, n_train, extra_full_gradients=0):
    """Conta por intervalo os exemplos e gradientes completos adicionais, e acumula."""
    samples = np.asarray(samples_processed, dtype=float)
    extra = np.asarray(extra_full_gradients, dtype=float)
    if (samples.ndim != 1 or not np.isfinite(n_train) or n_train <= 0 or np.any(samples < 0) or np.any(extra < 0)
            or not np.isfinite(samples).all() or not np.isfinite(extra).all()
            or (extra.ndim and extra.shape != samples.shape)):
        raise ValueError('Invalid gradient work per interval')
    return np.cumsum(samples / n_train + extra)


def validation_record(job, history, seconds, gradient_evaluations, y_validation=None,
                      probabilities=None, weights=None, failure=None, diverged=False):
    """Guarda uma execução e fixa decisões usando as previsões do melhor estado."""
    # Os otimizadores devolvem val_loss e podem terminar com falha parcial.
    if 'validation_loss' not in history and 'val_loss' in history:
        history = {**history, 'validation_loss': history['val_loss']}
    diverged = diverged or history.get('diverged', False)
    if history.get('failed') and not failure:
        failure = history.get('status') or 'optimizer_failed'
    record = {**job, 'history': history, 'seconds': float(seconds),
              'gradient_evaluations': gradient_evaluations, 'class_weights': weights,
              'failed': bool(failure or diverged), 'failure': failure, 'diverged': bool(diverged),
              'best_epoch': None, 'validation_ce': np.inf, 'threshold': None, 'metrics': {}}
    if y_validation is not None:
        record['n_validation'] = len(y_validation)
    if record['failed']:
        return record
    if job['weighted'] != (weights is not None):
        raise ValueError('Inconsistent class weights')
    if job['learning_rate'] is None and job['algorithm'] != 'BFGS':
        raise ValueError('Set learning rate before training')
    cost = np.asarray(history['epoch_equivalents'], dtype=float)
    loss = np.asarray(history['validation_loss'], dtype=float)
    required = ['train_loss', 'validation_loss', 'epoch_equivalents']
    if 'validation_macro_f1' in history:
        required.append('validation_macro_f1')
    for name in required:
        values = np.asarray(history[name], dtype=float)
        if values.shape != cost.shape or not np.isfinite(values).all():
            raise ValueError('Invalid history, record failed runs explicitly')
    if (cost.ndim != 1 or not cost.size or cost[0] < 0 or np.any(np.diff(cost) <= 0)
            or cost[-1] > job['budget'] + 1e-9):
        raise ValueError('Invalid cumulative epoch-equivalents')
    best = int(loss.argmin())
    record['best_epoch'] = best
    record['best_cost'] = cost[best]
    record['validation_ce'] = loss[best]
    if 'validation_macro_f1' in history:
        record['validation_macro_f1'] = history['validation_macro_f1'][best]
    if probabilities is not None:
        record['validation_metrics'] = evaluate(y_validation, probabilities)
        record['validation_macro_f1'] = record['validation_metrics']['macro_f1']
    if job['dataset'] == 'bank' and job['phase'] != 'tuning':
        p = np.asarray(probabilities)
        record['threshold'] = select_threshold(y_validation, p[:, -1] if p.ndim == 2 else p)
    return record


def score_frozen_run(record, y, probabilities, logits, *, decisions_fixed=False):
    """Guarda uma avaliação final da rede e reutiliza as previsões nos dois limiares."""
    if (not decisions_fixed or record['phase'] == 'tuning' or record['failed']
            or record['metrics']):
        raise ValueError('Requires a successful, frozen and previously unscored final run')
    results = {'default': evaluate(y, probabilities, logits=logits)}
    if record['dataset'] == 'bank':
        results['tuned'] = evaluate(y, probabilities, record['threshold'], logits)
        p = np.asarray(probabilities)
        record['scores'] = (p[:, -1] if p.ndim == 2 else p).copy()
    record['metrics'] = results


# ===== NETWORK =====

def _validate_layers(layers):
    """Return layer widths as integers; reject invalid architectures."""
    sizes = np.asarray(layers)
    if (sizes.ndim != 1 or sizes.size < 3
            or sizes.dtype.kind not in "iuf"
            or not np.all(np.isfinite(sizes))
            or np.any(sizes < 1)
            or np.any(sizes != np.floor(sizes))):
        raise ValueError("layers must contain input, hidden and output widths")
    return tuple(int(size) for size in sizes)


def _class_count(layers, task):
    """Validate output width and return the number of target classes."""
    if task == "binary" and layers[-1] == 1:
        return 2
    if task == "multiclass" and layers[-1] >= 2:
        return layers[-1]
    raise ValueError("binary requires 1 output; multiclass requires >= 2")


def architecture_layers(n_inputs, architecture, task):
    """Return widths for A (10), B (100), or C (10 hidden layers of 10).

    The binary task has one output; the CTG multiclass task has three.
    """
    hidden = {"A": (10,), "B": (100,), "C": (10,) * 10}
    if architecture not in hidden:
        raise ValueError("architecture must be A, B or C")
    if task not in ("binary", "multiclass"):
        raise ValueError("task must be binary or multiclass")
    output = 1 if task == "binary" else 3
    return _validate_layers((n_inputs, *hidden[architecture], output))


def count_params(layers):
    """Return the number of trainable weights and biases."""
    layers = _validate_layers(layers)
    return sum((n_in + 1) * n_out
               for n_in, n_out in zip(layers[:-1], layers[1:]))


def pack_params(blocks):
    """Flatten [(W1,b1), ...] into one independent float64 vector.

    Weight matrices are flattened in column-major order, matching MATLAB.
    W has shape (fan_out, fan_in) and b has shape (fan_out,).
    """
    return np.concatenate([
        np.concatenate((np.asarray(W, dtype=np.float64).ravel(order="F"),
                        np.asarray(b, dtype=np.float64).ravel()))
        for W, b in blocks
    ])


def unpack_params(theta, layers):
    """Return [(W,b), ...] views of theta in the documented parameter order."""
    layers = _validate_layers(layers)
    theta = np.asarray(theta, dtype=np.float64)
    expected = count_params(layers)
    if theta.ndim != 1 or theta.size != expected:
        raise ValueError(f"theta must have shape ({expected},)")
    if not np.all(np.isfinite(theta)):
        raise ValueError("theta must contain finite values")
    blocks = []
    pos = 0
    for n_in, n_out in zip(layers[:-1], layers[1:]):
        n_weights = n_in * n_out
        W = theta[pos:pos+n_weights].reshape((n_out, n_in), order="F")
        pos += n_weights
        b = theta[pos:pos+n_out]
        pos += n_out
        blocks.append((W, b))
    return blocks


def init_params(layers, seed=42):
    """Initialize weights with Glorot uniform, biases with zeros."""
    layers = _validate_layers(layers)
    rng = np.random.default_rng(seed)
    blocks = []
    for n_in, n_out in zip(layers[:-1], layers[1:]):
        limit = np.sqrt(6.0 / (n_in + n_out))
        W = rng.uniform(-limit, limit, size=(n_out, n_in))
        b = np.zeros(n_out, dtype=np.float64)
        blocks.append((W, b))
    return pack_params(blocks)


def sigmoid(z):
    """Compute the sigmoid without overflow for large positive/negative logits."""
    z = np.asarray(z, dtype=np.float64)
    t = np.exp(-np.abs(z))
    return np.where(z >= 0.0, 1.0 / (1.0 + t), t / (1.0 + t))


def softmax(z):
    """Compute row-wise softmax for a 2-D matrix of logits."""
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] < 2:
        raise ValueError("softmax expects shape (n_samples, n_classes)")
    shifted = z - np.max(z, axis=1, keepdims=True)
    exp_shifted = np.exp(shifted)
    return exp_shifted / exp_shifted.sum(axis=1, keepdims=True)


def _forward_cache(theta, layers, X):
    """Return output logits, the input/hidden activations, and parameters."""
    layers = _validate_layers(layers)
    X = np.asarray(X, dtype=np.float64)
    if (X.ndim != 2 or X.shape[0] == 0 or X.shape[1] != layers[0]
            or not np.all(np.isfinite(X))):
        raise ValueError("X must contain finite rows matching input width")
    blocks = unpack_params(theta, layers)
    activations = [X]
    for W, b in blocks[:-1]:
        activations.append(np.tanh(activations[-1] @ W.T + b))
    W, b = blocks[-1]
    logits = activations[-1] @ W.T + b
    if not np.all(np.isfinite(logits)):
        raise FloatingPointError("network produced non-finite logits")
    return logits, activations, blocks


def forward_logits(theta, layers, X):
    """Compute raw output logits with shape (n_samples, output_width)."""
    return _forward_cache(theta, layers, X)[0]


def forward(theta, layers, X, task):
    """Compute class probabilities: (n,) binary or (n,K) multiclass."""
    layers = _validate_layers(layers)
    _class_count(layers, task)
    z = forward_logits(theta, layers, X)
    return sigmoid(z[:, 0]) if task == "binary" else softmax(z)


def predict_proba(theta, layers, X, task):
    """Return positive-class probabilities or a matrix of class probabilities."""
    return forward(theta, layers, X, task)


def _targets_and_weights(Y, n_samples, n_classes, class_weights):
    """Validate zero-based class IDs and get fixed per-observation weights."""
    y = np.asarray(Y)
    # A single-column vector is also accepted; one-hot arrays are not.
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if (y.ndim != 1 or y.size != n_samples
            or y.dtype.kind not in "biuf"
            or not np.all(np.isfinite(y))
            or np.any(y != np.floor(y))
            or np.any(y < 0) or np.any(y >= n_classes)):
        raise ValueError("Y must contain one zero-based class ID per row")
    y = y.astype(np.int64)
    if class_weights is None:
        return y, None
    weights = np.asarray(class_weights, dtype=np.float64)
    if (weights.shape != (n_classes,)
            or not np.all(np.isfinite(weights)) or np.any(weights <= 0)):
        raise ValueError("class_weights must be positive, one per class")
    return y, weights[y]


def _cross_entropy_logits(logits, y, task, with_delta):
    """Return per-row cross-entropy and optionally its logit derivatives."""
    if task == "binary":
        # log(1 + exp(z)) for y=0; log(1 + exp(-z)) for y=1.
        # Avoid subtracting nearly equal large numbers.
        signed = (1.0 - 2.0 * y) * logits[:, 0]
        losses = np.logaddexp(0.0, signed)
        if not with_delta:
            return losses, None
        delta = ((1.0 - 2.0 * y) * sigmoid(signed)).reshape(-1, 1)
        return losses, delta

    # logsumexp(z) - z_y, calculated after shifting by the row maximum.
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    norm = exps.sum(axis=1, keepdims=True)
    rows = np.arange(y.size)
    losses = np.log(norm[:, 0]) - shifted[rows, y]
    if not with_delta:
        return losses, None
    delta = exps / norm
    delta[rows, y] -= 1.0
    return losses, delta


def loss(theta, layers, X, Y, task, class_weights=None):
    """Return mean cross-entropy computed directly from the logits.

    When weights are provided, the objective is mean(w[y] * CE).
    Weights must be derived externally from the training set only; do not
    recompute them within mini-batches or normalize by batch weight sum.
    """
    layers = _validate_layers(layers)
    n_classes = _class_count(layers, task)
    logits = forward_logits(theta, layers, X)
    y, weights = _targets_and_weights(Y, logits.shape[0], n_classes,
                                      class_weights)
    losses, _ = _cross_entropy_logits(logits, y, task, False)
    return float(np.mean(losses if weights is None else weights * losses))


def loss_grad(theta, layers, X, Y, task, class_weights=None):
    """Return (scalar loss, flat analytical gradient) using backpropagation.

    X: float64 array (n_samples, n_features); Y: 0-based class labels (n,).
    theta and gradient use identical parameter ordering. Class weights
    are optional fixed positive weights with shape (2,) or (K,).
    """
    layers = _validate_layers(layers)
    n_classes = _class_count(layers, task)
    logits, activations, blocks = _forward_cache(theta, layers, X)
    n = logits.shape[0]
    y, weights = _targets_and_weights(Y, n, n_classes, class_weights)
    losses, delta = _cross_entropy_logits(logits, y, task, True)
    if weights is not None:
        losses = weights * losses
        delta = delta * weights[:, None]
    objective = float(np.mean(losses))
    delta /= n

    gradients = []
    for i in range(len(blocks) - 1, -1, -1):
        W, _ = blocks[i]
        a_prev = activations[i]
        dW = delta.T @ a_prev
        db = delta.sum(axis=0)
        gradients.append((dW, db))
        if i > 0:
            delta = (delta @ W) * (1.0 - a_prev**2)
    return objective, pack_params(gradients[::-1])


def gradient_check(theta, layers, X, Y, task, class_weights=None,
                   epsilon=1e-5, relative_floor=1e-8):
    """Check every weight/bias using central finite differences.

    Reports maximum absolute and componentwise relative error:
      abs(g_analytic - g_numeric) /
      max(relative_floor, abs(g_analytic) + abs(g_numeric)).
    Also returns a global L2 relative error and index of the worst
    relative error. Near-zero gradients can inflate componentwise error;
    inspect both absolute and relative measures.
    """
    epsilon = float(epsilon)
    relative_floor = float(relative_floor)
    if (not np.isfinite(epsilon) or epsilon <= 0 or
            not np.isfinite(relative_floor) or relative_floor <= 0):
        raise ValueError("epsilon and relative_floor must be positive")
    theta = np.asarray(theta, dtype=np.float64)
    objective, analytical = loss_grad(theta, layers, X, Y, task, class_weights)
    numerical = np.empty_like(analytical)
    work = theta.copy()
    # Loops over parameters, not observations; each loss is vectorized.
    for i in range(theta.size):
        original = theta[i]
        work[i] = original + epsilon
        plus = loss(work, layers, X, Y, task, class_weights)
        work[i] = original - epsilon
        minus = loss(work, layers, X, Y, task, class_weights)
        work[i] = original
        numerical[i] = (plus - minus) / (2.0 * epsilon)

    abs_error = np.abs(analytical - numerical)
    denominator = np.maximum(relative_floor, np.abs(analytical) + np.abs(numerical))
    relative = abs_error / denominator
    return {
        "loss": objective,
        "n_parameters": theta.size,
        "epsilon": epsilon,
        "relative_floor": relative_floor,
        "max_relative_error": float(np.max(relative)),
        "max_absolute_error": float(np.max(abs_error)),
        "l2_relative_error": float(
            np.linalg.norm(analytical - numerical)
            / max(relative_floor, np.linalg.norm(analytical) + np.linalg.norm(numerical))
        ),
        "worst_parameter_index": int(np.argmax(relative)),
    }


def verify_network_gradients(seed=42, n_inputs=21, n_samples=9,
                             class_weighted=False):
    """Verify all 3 x 2 architectures/tasks on reproducible synthetic inputs.

    This is a development check, independent of both real datasets.
    """
    if n_samples < 3:
        raise ValueError("at least three observations required")
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_samples, n_inputs))
    results = []
    for task, n_classes in (("binary", 2), ("multiclass", 3)):
        y = np.arange(n_samples) % n_classes
        weights = None
        if class_weighted:
            weights = n_samples / (n_classes * np.bincount(y, minlength=n_classes))
            # Deliberately non-uniform even when the sequence is balanced.
            if np.allclose(weights, weights[0]):
                y = np.zeros(n_samples, dtype=np.int64)
                y[-(n_classes - 1):] = np.arange(1, n_classes)
                weights = n_samples / (n_classes * np.bincount(y, minlength=n_classes))
        for architecture in ("A", "B", "C"):
            layers = architecture_layers(n_inputs, architecture, task)
            theta = init_params(layers, seed)
            result = gradient_check(theta, layers, X, y, task, weights)
            results.append({"task": task, "architecture": architecture,
                            "weighted": class_weighted, **result})
    return results


# ===== OPTIMIZERS =====

def _positive_int(value, name):
    """Validate an integer configuration value."""
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value < 1 or int(value) != value:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _positive_float(value, name):
    """Validate a finite positive scalar configuration value."""
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _validation_f1(theta, layers, X, y, task):
    """Macro-F1 at the fixed 0.5/argmax rule, never at a tuned threshold."""
    p = predict_proba(theta, layers, X, task)
    pred = (p >= 0.5).astype(int) if task == "binary" else np.argmax(p, axis=1)
    return float(classification_metrics(y, pred, 2 if task == "binary" else layers[-1])["macro_f1"])


def _setup(theta0, layers, Xtr, Ytr, Xva, Yva, task, opts):
    """Validate data via the network API and create independent run state."""
    opts = {} if opts is None else dict(opts)
    budget = _positive_int(opts.get("max_epochs", 100), "max_epochs")
    theta = np.asarray(theta0, dtype=np.float64).copy()
    Xtr = np.asarray(Xtr, dtype=np.float64)
    Xva = np.asarray(Xva, dtype=np.float64)
    Ytr = np.asarray(Ytr)
    Yva = np.asarray(Yva)
    weights = opts.get("class_weights")
    # Weights are fitted outside the optimizer using training labels only.
    # Validation CE remains unweighted for comparable model selection.
    train_ce = loss(theta, layers, Xtr, Ytr, task, weights)
    val_ce = loss(theta, layers, Xva, Yva, task)
    if not np.isfinite(train_ce) or not np.isfinite(val_ce):
        raise FloatingPointError("initial loss must be finite")
    hist = {
        "epoch_equivalents": [0.0], "train_loss": [train_ce],
        "val_loss": [val_ce], "elapsed_seconds": [0.0],
        "accepted": [True], "best_val_loss": val_ce,
        "best_epoch_equivalent": 0.0, "n_evals": 0.0,
        "gradient_calls": 0, "iterations": 0,
        "status": "budget_exhausted", "failed": False, "diverged": False,
    }
    if opts.get("track_validation_f1", False):
        hist["validation_macro_f1"] = [_validation_f1(theta, layers, Xva, Yva, task)]
    return theta, Xtr, Ytr, Xva, Yva, weights, opts, budget, hist


def _record(hist, cost, train_ce, val_ce, start, accepted=True, val_f1=None):
    """Append one training observation and track the epoch-equivalent cost."""
    hist["epoch_equivalents"].append(float(cost))
    hist["train_loss"].append(float(train_ce))
    hist["val_loss"].append(float(val_ce))
    hist["elapsed_seconds"].append(perf_counter() - start)
    hist["accepted"].append(bool(accepted))
    if "validation_macro_f1" in hist:
        hist["validation_macro_f1"].append(float(hist["validation_macro_f1"][-1] if val_f1 is None else val_f1))


def _select(theta, best, hist, val_ce, cost):
    """Retain a copy only when the observed validation loss improves."""
    if val_ce < hist["best_val_loss"]:
        hist["best_val_loss"] = float(val_ce)
        hist["best_epoch_equivalent"] = float(cost)
        return theta.copy()
    return best


def _finish(hist, start, cost, status, failed=False, diverged=False):
    """Finalize run statistics even when numerical failure stops training."""
    hist["n_evals"] = float(cost)
    hist["elapsed_time"] = perf_counter() - start
    hist["status"] = status
    hist["failed"] = bool(failed)
    hist["diverged"] = bool(diverged)


def _train_minibatch(theta0, layers, Xtr, Ytr, Xva, Yva, task, opts, method):
    """Implement the shared seeded mini-batch loop of GD and Adam."""
    start = perf_counter()
    theta, Xtr, Ytr, Xva, Yva, weights, opts, budget, hist = _setup(
        theta0, layers, Xtr, Ytr, Xva, Yva, task, opts)
    lr = _positive_float(opts.get("learning_rate", 0.01 if method == "gd" else 0.001), "learning_rate")
    batch = _positive_int(opts.get("batch_size", 32), "batch_size")
    rng = np.random.default_rng(opts.get("seed", 42))
    n = len(Xtr)
    best = theta.copy()
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    seen = 0
    updates = 0
    # Adam constants specified in the assignment.
    beta1, beta2, epsilon = 0.9, 0.999, 1e-8
    for epoch in range(1, budget + 1):
        order = rng.permutation(n)
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                for i in range(0, n, batch):
                    idx = order[i:i + batch]
                    seen += len(idx)
                    hist["gradient_calls"] += 1
                    batch_loss, g = loss_grad(theta, layers, Xtr[idx], Ytr[idx], task, weights)
                    if not np.isfinite(batch_loss) or not np.all(np.isfinite(g)):
                        raise FloatingPointError("nonfinite mini-batch objective")
                    updates += 1
                    if method == "adam":
                        m = beta1 * m + (1 - beta1) * g
                        v = beta2 * v + (1 - beta2) * g**2
                        m_hat = m / (1 - beta1**updates)
                        v_hat = v / (1 - beta2**updates)
                        theta = theta - lr * m_hat / (np.sqrt(v_hat) + epsilon)
                    else:
                        theta = theta - lr * g
                    if not np.all(np.isfinite(theta)):
                        raise FloatingPointError("nonfinite parameters")
                train_ce = loss(theta, layers, Xtr, Ytr, task, weights)
                val_ce = loss(theta, layers, Xva, Yva, task)
                if not np.isfinite(train_ce) or not np.isfinite(val_ce):
                    raise FloatingPointError("nonfinite epoch loss")
        except FloatingPointError:
            hist["iterations"] = updates
            _finish(hist, start, seen / n, "numerical_failure", True, True)
            return best, hist
        val_f1 = _validation_f1(theta, layers, Xva, Yva, task) if "validation_macro_f1" in hist else None
        _record(hist, epoch, train_ce, val_ce, start, val_f1=val_f1)
        best = _select(theta, best, hist, val_ce, epoch)
    hist["iterations"] = updates
    _finish(hist, start, seen / n, "budget_exhausted")
    return best, hist


def train_gradient_descent(theta0, layers, Xtr, Ytr, Xva, Yva, task, opts=None):
    """Train with mini-batch GD; return best validation parameters and history."""
    return _train_minibatch(theta0, layers, Xtr, Ytr, Xva, Yva, task, opts, "gd")


def train_adam(theta0, layers, Xtr, Ytr, Xva, Yva, task, opts=None):
    """Train with bias-corrected Adam; return best validation parameters and history."""
    return _train_minibatch(theta0, layers, Xtr, Ytr, Xva, Yva, task, opts, "adam")


def bfgs_line_search(objective, theta, f, g, direction, remaining,
                     alpha0=1.0, rho=0.5, c1=1e-4, max_backtracks=30,
                     min_alpha=1e-12):
    """Backtrack until Armijo decrease; count every evaluated trial.

    Return alpha, trial loss, trial gradient, number of evaluations, success.
    The objective returns (loss, gradient). A nonfinite trial is rejected.
    """
    slope = float(g @ direction)
    if not np.isfinite(slope) or slope >= 0:
        return 0.0, f, g, 0, False
    alpha = alpha0
    evaluations = 0
    for _ in range(max_backtracks + 1):
        if alpha < min_alpha or evaluations >= remaining:
            break
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                trial = theta + alpha * direction
                if np.all(np.isfinite(trial)):
                    evaluations += 1
                    ft, gt = objective(trial)
                    if (np.isfinite(ft) and np.all(np.isfinite(gt))
                            and ft <= f + c1 * alpha * slope):
                        return alpha, ft, gt, evaluations, True
        except FloatingPointError:
            pass
        alpha *= rho
    return 0.0, f, g, evaluations, False


def train_bfgs(theta0, layers, Xtr, Ytr, Xva, Yva, task, opts=None):
    """Train full-batch BFGS with Armijo search and inverse-Hessian updates.

    Each full gradient (initial or line search, accepted or rejected) costs
    one epoch-equivalent. Failed searches never overwrite the best model.
    """
    start = perf_counter()
    theta, Xtr, Ytr, Xva, Yva, weights, opts, budget, hist = _setup(
        theta0, layers, Xtr, Ytr, Xva, Yva, task, opts)
    max_iter = _positive_int(opts.get("max_iter", budget), "max_iter")
    grad_tol = _positive_float(opts.get("grad_tol", 1e-6), "grad_tol")
    step_tol = _positive_float(opts.get("step_tol", 1e-10), "step_tol")
    alpha0 = _positive_float(opts.get("alpha0", 1.0), "alpha0")
    rho = _positive_float(opts.get("rho", 0.5), "rho")
    c1 = _positive_float(opts.get("c1", 1e-4), "c1")
    min_alpha = _positive_float(opts.get("min_alpha", 1e-12), "min_alpha")
    max_backtracks = _positive_int(opts.get("max_backtracks", 30) + 1, "max_backtracks + 1") - 1
    if rho >= 1 or c1 >= 1:
        raise ValueError("rho and c1 must lie between zero and one")
    best = theta.copy()
    H = np.eye(theta.size, dtype=np.float64)
    cost = 1
    train_ce, val_ce = hist["train_loss"][0], hist["val_loss"][0]

    def objective(t):
        """Return full-training weighted or unweighted CE and gradient."""
        return loss_grad(t, layers, Xtr, Ytr, task, weights)

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            f, g = objective(theta)
            if not np.isfinite(f) or not np.all(np.isfinite(g)):
                raise FloatingPointError("nonfinite initial gradient")
    except FloatingPointError:
        hist["gradient_calls"] = cost
        _finish(hist, start, cost, "numerical_failure", True, True)
        return best, hist
    _record(hist, cost, train_ce, val_ce, start, accepted=False)
    status = "budget_exhausted"
    failed = diverged = False
    for _ in range(max_iter):
        if np.linalg.norm(g, ord=np.inf) <= grad_tol:
            status = "gradient_tolerance"
            break
        if cost >= budget:
            break
        # A non-descent or invalid Hessian approximation triggers a reset.
        with np.errstate(over="ignore", invalid="ignore"):
            p = -(H @ g)
            slope = float(g @ p)
        if not np.all(np.isfinite(p)) or not np.isfinite(slope) or slope >= 0:
            H = np.eye(theta.size)
            p = -g
        alpha, ft, gt, used, ok = bfgs_line_search(
            objective, theta, f, g, p, budget - cost,
            alpha0, rho, c1, max_backtracks, min_alpha)
        # Rejected trial gradients still count. Curves hold the previous
        # accepted iterate, rather than treating rejected trials as models.
        for _ in range(used - int(ok)):
            cost += 1
            _record(hist, cost, train_ce, val_ce, start, accepted=False)
        if not ok:
            if cost < budget:
                status, failed = "line_search_failed", True
            break
        cost += 1
        candidate = theta + alpha * p
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                next_val = loss(candidate, layers, Xva, Yva, task)
                if not np.isfinite(next_val):
                    raise FloatingPointError("nonfinite validation loss")
        except FloatingPointError:
            _record(hist, cost, train_ce, val_ce, start, accepted=False)
            status, failed, diverged = "numerical_failure", True, True
            break
        s, y = candidate - theta, gt - g
        theta, f, g = candidate, ft, gt
        train_ce, val_ce = f, next_val
        hist["iterations"] += 1
        val_f1 = _validation_f1(theta, layers, Xva, Yva, task) if "validation_macro_f1" in hist else None
        _record(hist, cost, train_ce, val_ce, start, val_f1=val_f1)
        best = _select(theta, best, hist, val_ce, cost)
        if np.linalg.norm(s) <= step_tol * (1 + np.linalg.norm(theta)):
            status = "step_tolerance"
            break
        # Equivalent rank-two inverse-BFGS update in O(P^2), not O(P^3).
        # Reset H for nonpositive or numerically insignificant curvature.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            sy = float(s @ y)
            curvature_floor = 1e-12 * np.linalg.norm(s) * np.linalg.norm(y)
            if np.isfinite(sy) and sy > max(curvature_floor, 0.0):
                Hy = H @ y
                H += ((1.0 + float(y @ Hy) / sy) / sy) * np.outer(s, s)
                H -= (np.outer(Hy, s) + np.outer(s, Hy)) / sy
                H = (H + H.T) * 0.5
                if not np.all(np.isfinite(H)):
                    H = np.eye(theta.size)
            else:
                H = np.eye(theta.size)
    else:
        if cost < budget:
            status = "max_iterations"
    hist["gradient_calls"] = cost
    _finish(hist, start, cost, status, failed, diverged)
    return best, hist


# ===== TUNING =====

DEFAULT_RATES = tuple(float(v) for v in np.logspace(-4, -1, 6))
DEFAULT_TUNING_SEEDS = (101, 102, 103, 104, 105)


def _labels(y):
    """Return a nonempty one-dimensional vector of nonnegative class IDs."""
    y = np.asarray(y)
    if (y.ndim != 1 or y.size == 0 or y.dtype.kind not in "biuf"
            or not np.all(np.isfinite(y)) or np.any(y < 0)
            or np.any(y != np.floor(y))):
        raise ValueError("y must be a nonempty vector of integer class IDs")
    return y.astype(np.int64)


def _integer(value, name, minimum):
    """Validate an integer configuration value and its lower bound."""
    if (isinstance(value, (bool, np.bool_)) or not np.isfinite(value)
            or value != int(value) or value < minimum):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def stratified_kfold(y, n_splits=5, seed=42):
    """Return reproducible (train_indices, validation_indices) for each fold.

    Each class is shuffled independently. Round-robin allocation keeps
    per-class fold counts within one and overall fold sizes within one.
    Every observation is used in exactly one validation fold.
    """
    y = _labels(y)
    n_splits = _integer(n_splits, "n_splits", 2)
    classes, counts = np.unique(y, return_counts=True)
    if classes.size < 2 or np.min(counts) < n_splits:
        raise ValueError("every class must have at least n_splits observations")
    rng = np.random.default_rng(seed)
    buckets = [[] for _ in range(n_splits)]
    offset = 0
    for cls in classes:
        indices = rng.permutation(np.flatnonzero(y == cls))
        for fold in range(n_splits):
            # Slice the shuffled class list by stride; rotate remainder
            # assignment so minority classes do not enlarge the same folds.
            start = (fold - offset) % n_splits
            buckets[fold].append(indices[start::n_splits])
        offset = (offset + len(indices)) % n_splits
    folds = []
    for bucket in buckets:
        va = rng.permutation(np.concatenate(bucket))
        in_validation = np.zeros(y.size, dtype=bool)
        in_validation[va] = True
        tr = rng.permutation(np.flatnonzero(~in_validation))
        folds.append((tr, va))
    return folds


def _take_rows(X, indices):
    """Select rows positionally, preserving DataFrame columns when present."""
    if hasattr(X, "iloc"):
        return X.iloc[indices].copy()
    return np.asarray(X)[indices].copy()


def _prepare_folds(X, y, task, n_splits, fold_seed, prepare_fold):
    """Prepare each fold independently; never fit on its validation rows."""
    y = _labels(y)
    expected = {"binary": (0, 1), "multiclass": (0, 1, 2)}
    if task not in expected or tuple(np.unique(y)) != expected[task]:
        raise ValueError("task must match labels 0/1 (Bank) or 0/1/2 (CTG)")
    if len(X) != y.size:
        raise ValueError("X and y must contain the same number of rows")
    folds = stratified_kfold(y, n_splits, fold_seed)
    prepared = []
    for fold_id, (tr, va) in enumerate(folds):
        raw_tr, raw_va = _take_rows(X, tr), _take_rows(X, va)
        if prepare_fold is None:
            # Only suitable for numeric inputs that need no fitted transform.
            Xtr, Xva = raw_tr, raw_va
        else:
            # Callback must fit every learned transform on raw_tr only.
            Xtr, Xva = prepare_fold(raw_tr, raw_va)
        Xtr = np.asarray(Xtr, dtype=np.float64)
        Xva = np.asarray(Xva, dtype=np.float64)
        if (Xtr.ndim != 2 or Xva.ndim != 2
                or Xtr.shape[0] != tr.size or Xva.shape[0] != va.size
                or Xtr.shape[1] == 0 or Xtr.shape[1] != Xva.shape[1]
                or not np.all(np.isfinite(Xtr)) or not np.all(np.isfinite(Xva))):
            raise ValueError("preprocessing must return finite aligned matrices")
        prepared.append({
            "fold": fold_id, "train_indices": tr, "validation_indices": va,
            "Xtr": Xtr, "Ytr": y[tr], "Xva": Xva, "Yva": y[va],
        })
    return prepared


def _settings(rates, seeds, max_epochs, batch_size):
    """Enforce the assignment's log grid, repetition count and mini-batch settings."""
    rates = np.asarray(rates, dtype=np.float64)
    if rates.ndim != 1:
        raise ValueError("rates must be a one-dimensional sequence")
    rates = np.sort(rates)
    if (rates.ndim != 1 or rates.size < 6 or not np.all(np.isfinite(rates))
            or np.any(rates <= 0) or np.any(np.diff(rates) <= 0)
            or not np.allclose(np.diff(np.log(rates)), np.diff(np.log(rates))[0],
                              rtol=1e-6, atol=1e-12)):
        raise ValueError("provide at least six distinct positive, logarithmically spaced rates")
    seeds = tuple(_integer(s, "tuning seed", 0) for s in seeds)
    if len(seeds) < 5 or len(set(seeds)) != len(seeds) or any(1 <= s <= 30 for s in seeds):
        raise ValueError("use at least five distinct tuning seeds outside 1..30")
    return (rates, seeds, _integer(max_epochs, "max_epochs", 1),
            _integer(batch_size, "batch_size", 1))


def _tune_prepared(prepared, architecture, task, algorithm, rates, seeds,
                   max_epochs, batch_size):
    """Train every candidate on the same folds and seeds and retain all results."""
    trainers = {"gd": train_gradient_descent, "adam": train_adam}
    if algorithm not in trainers:
        raise ValueError("learning-rate tuning is only required for gd and adam")
    trainer = trainers[algorithm]
    runs = []
    summaries = []
    for rate in rates:
        rate = float(rate)
        seed_scores = []
        failed_runs = 0
        for seed in seeds:
            fold_scores = []
            fold_sizes = []
            for fold in prepared:
                Xtr, Ytr = fold["Xtr"], fold["Ytr"]
                Xva, Yva = fold["Xva"], fold["Yva"]
                layers = architecture_layers(Xtr.shape[1], architecture, task)
                # Reinitializing with the same seed gives paired comparisons
                # across algorithms and learning rates of the same fold.
                theta0 = init_params(layers, seed)
                _, history = trainer(theta0, layers, Xtr, Ytr, Xva, Yva, task, {
                    "learning_rate": rate, "max_epochs": max_epochs,
                    "batch_size": batch_size, "seed": seed,
                })
                val = float(history["best_val_loss"])
                failed = bool(history["failed"] or history["diverged"]
                              or not np.isfinite(val))
                failed_runs += int(failed)
                fold_score = np.inf if failed else val
                fold_scores.append(fold_score)
                fold_sizes.append(len(Yva))
                runs.append({
                    "architecture": architecture, "task": task,
                    "algorithm": algorithm, "learning_rate": rate,
                    "seed": seed, "fold": fold["fold"], "layers": list(layers),
                    "n_train": len(Ytr), "n_validation": len(Yva),
                    "best_validation_ce": val if np.isfinite(val) else None,
                    "failed": failed, "status": history["status"],
                    "gradient_evaluations": float(history["n_evals"]),
                    "elapsed_seconds": float(history["elapsed_time"]),
                    "history": history,
                })
            # Weight folds by validation size. A failed fold invalidates
            # that repetition rather than silently dropping a bad outcome.
            seed_score = float(np.average(fold_scores, weights=fold_sizes))
            seed_scores.append(seed_score)
        median = float(np.median(seed_scores))
        summaries.append({
            "learning_rate": rate, "median_validation_ce": median,
            "per_seed_validation_ce": [
                {"seed": seed, "validation_ce": score}
                for seed, score in zip(seeds, seed_scores)
            ],
            "failed_runs": failed_runs,
            "n_runs": len(seeds) * len(prepared),
        })
    valid = [s for s in summaries if np.isfinite(s["median_validation_ce"])]
    # Deterministic tie break favors the smaller learning rate.
    best = min(valid, key=lambda s: (s["median_validation_ce"], s["learning_rate"])) if valid else None
    fold_info = [{
        "fold": f["fold"], "train_indices": f["train_indices"].tolist(),
        "validation_indices": f["validation_indices"].tolist(),
        "n_features": int(f["Xtr"].shape[1]),
    } for f in prepared]
    return {
        "architecture": architecture, "task": task, "algorithm": algorithm,
        "max_epochs": max_epochs, "batch_size": batch_size,
        "seeds": list(seeds), "folds": fold_info,
        "criterion": "median over seeds of validation-size-weighted fold best CE",
        "best_learning_rate": None if best is None else best["learning_rate"],
        "best_median_validation_ce": None if best is None else best["median_validation_ce"],
        "summary": summaries, "runs": runs,
    }


def tune_learning_rates(X, y, architecture, task, algorithm, *,
                        rates=DEFAULT_RATES, seeds=DEFAULT_TUNING_SEEDS,
                        n_splits=5, fold_seed=42, max_epochs=100,
                        batch_size=32, prepare_fold=None):
    """Tune one algorithm and architecture using only the fixed training partition.

    X can be a raw DataFrame or numeric matrix. prepare_fold(X_fit, X_val)
    must fit preprocessing on X_fit alone and return transformed matrices.
    None is for numeric inputs requiring no data-fitted transformations.
    The held-out 15% validation and test partitions must not be passed.
    Every run's loss history, elapsed time, cost and status are returned.
    """
    rates, seeds, budget, batch = _settings(rates, seeds, max_epochs, batch_size)
    # Reject invalid methods before attempting expensive preprocessing.
    if architecture not in ("A", "B", "C") or algorithm not in ("gd", "adam"):
        raise ValueError("use architecture A/B/C and algorithm gd/adam")
    prepared = _prepare_folds(X, y, task, n_splits, fold_seed, prepare_fold)
    return _tune_prepared(prepared, architecture, task, algorithm,
                          rates, seeds, budget, batch)


def tune_dataset(X, y, task, *, rates=DEFAULT_RATES, seeds=DEFAULT_TUNING_SEEDS,
                 n_splits=5, fold_seed=42, max_epochs=100, batch_size=32,
                 prepare_fold=None):
    """Tune both mini-batch algorithms for each of the three architectures.

    Reuses a single set of fold partitions and fold-specific transformations,
    ensuring fair comparisons across all six combinations on this dataset.
    """
    rates, seeds, budget, batch = _settings(rates, seeds, max_epochs, batch_size)
    prepared = _prepare_folds(X, y, task, n_splits, fold_seed, prepare_fold)
    results = {}
    for architecture in ("A", "B", "C"):
        for algorithm in ("gd", "adam"):
            results[(architecture, algorithm)] = _tune_prepared(
                prepared, architecture, task, algorithm, rates, seeds, budget, batch)
    return results


# ===== BASELINES =====

def fit_baselines(prepared, seed=42):
    """Ajusta as duas referências e fixa o limiar binário usando a validação."""
    from sklearn.linear_model import LogisticRegression

    train, val = prepared['train'], prepared['validation']
    start = perf_counter()
    counts = np.bincount(train['y'])
    majority = int(counts.argmax())
    majority_time = perf_counter() - start
    start = perf_counter()
    # O solver lbfgs usa a perda multinomial quando há três classes.
    model = LogisticRegression(solver='lbfgs', C=1.0, max_iter=2000, tol=1e-8, random_state=seed)
    model.fit(train['X'], train['y'])
    elapsed = perf_counter() - start
    result = {'majority': majority, 'logistic': model, 'n_classes': len(counts),
              'seconds': {'majority': majority_time, 'logistic': elapsed}}
    if len(counts) == 2:
        p = model.predict_proba(val['X'])[:, 1]
        result['threshold'] = select_threshold(val['y'], p)
    return result


def evaluate_baselines(models, subset):
    """Avalia probabilidades e decisões congeladas num subconjunto já transformado."""
    x, y = subset['X'], subset['y']
    k = models['n_classes']
    majority = np.zeros((len(y), k))
    majority[:, models['majority']] = 1.0
    logistic = models['logistic'].predict_proba(x)
    results = {}
    for name, p in [('majority', majority), ('logistic', logistic)]:
        scores = p[:, 1] if k == 2 else p
        results[name] = {'probabilities': scores, 'metrics': evaluate(y, scores),
                         'seconds': models['seconds'][name]}
    if k == 2:
        results['logistic_tuned'] = {'probabilities': logistic[:, 1],
                                     'metrics': evaluate(y, logistic[:, 1], models['threshold']),
                                     'seconds': models['seconds']['logistic']}
    return results


def baseline_table(results):
    """Resume as métricas escalares e por classe de cada referência."""
    rows = {}
    for name, result in results.items():
        row = {'train_seconds': result['seconds']}
        for key, value in result['metrics'].items():
            if np.ndim(value) == 0:
                row[key] = value
            elif np.ndim(value) == 1:
                row.update({f'{key}_{c}': v for c, v in enumerate(value)})
        rows[name] = row
    return pd.DataFrame(rows).T


def verify_metrics(y, probabilities, threshold=0.5):
    """Compara, elemento a elemento, as métricas próprias e as do scikit-learn."""
    from sklearn import metrics as sk

    y = np.asarray(y).ravel()
    p = np.asarray(probabilities, dtype=float)
    if p.ndim == 2 and p.shape[1] <= 2:
        p = p[:, -1]
    binary = p.ndim == 1
    k = 2 if binary else p.shape[1]
    labels = np.arange(k)
    pred = (p >= threshold).astype(int) if binary else p.argmax(axis=1)
    own = evaluate(y, p, threshold)
    ref = {'confusion_matrix': sk.confusion_matrix(y, pred, labels=labels),
           'accuracy': sk.accuracy_score(y, pred),
           'balanced_accuracy': sk.balanced_accuracy_score(y, pred),
           'cross_entropy': sk.log_loss(y, p, labels=labels)}
    for avg in [None, 'micro', 'macro', 'weighted']:
        values = sk.precision_recall_fscore_support(y, pred, labels=labels, average=avg, zero_division=0)
        prefix = avg + '_' if avg else ''
        for key, value in zip(['precision', 'recall', 'f1', 'support'], values):
            if value is not None:
                ref[prefix + key] = value
    if binary:
        ref['roc_auc'] = sk.roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan
        ref['average_precision'] = sk.average_precision_score(y, p)
    else:
        for name, func in [('roc_auc', sk.roc_auc_score), ('average_precision', sk.average_precision_score)]:
            scores = [func(y == c, p[:, c]) if name != 'roc_auc' or 0 < (y == c).sum() < len(y)
                      else np.nan for c in labels]
            ref[name + '_ovr'] = np.array(scores)
            ref['macro_' + name] = np.mean(scores)
    rows = []
    for key, value in ref.items():
        for idx in np.ndindex(np.shape(value)):
            a = float(np.asarray(own[key])[idx])
            b = float(np.asarray(value)[idx])
            label = key + ('[' + ','.join(map(str, idx)) + ']' if idx else '')
            rows.append([label, a, b, abs(a - b)])
    return pd.DataFrame(rows, columns=['metric', 'own', 'sklearn', 'absolute_difference'])


# ===== VISUALIZATION =====

COLORS = ['#17639b', '#c05416', '#00836b', '#7c549c']
UNITS = {'age': 'years', 'balance': 'EUR', 'duration': 's', 'pdays': 'days',
         'day': 'day of month', 'campaign': 'calls', 'previous': 'calls',
         'LB': 'bpm', 'AC': '1/s', 'FM': '1/s', 'UC': '1/s', 'DL': '1/s',
         'DS': '1/s', 'DP': '1/s', 'ASTV': '%', 'ALTV': '%', 'Width': 'bpm',
         'Min': 'bpm', 'Max': 'bpm', 'Mode': 'bpm', 'Mean': 'bpm', 'Median': 'bpm',
         'Nmax': 'peaks', 'Nzeros': 'zeros'}
ARCHITECTURES = ['A', 'B', 'C']
ALGORITHMS = ['GD', 'Adam', 'BFGS']


def _panels(count, title, columns=3, height=2.6):
    """Organiza painéis, reservando espaço para o título e para os eixos."""
    cols = min(columns, count)
    rows = (count + cols - 1) // cols
    fig, grid = plt.subplots(rows, cols, figsize=(3.95 * cols, height * rows + .45),
                             squeeze=False, layout='constrained')
    fig.suptitle(title, fontsize=13, fontweight='bold')
    for ax in grid.flat:
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.18)
    for ax in grid.flat[count:]:
        ax.set_visible(False)
    return fig, grid.ravel()[:count]


def plot_classes(y, dataset):
    """Mostra as contagens e percentagens das classes."""
    names = CLASS_NAMES[dataset]
    counts = np.bincount(y, minlength=len(names))
    fig, (ax,) = _panels(1, 'Class distribution', height=3)
    bars = ax.bar(names, counts, color=COLORS[:len(names)], width=.65)
    ax.bar_label(bars, labels=[f'{v:,} ({100*v/len(y):.1f}%)' for v in counts], padding=3, fontsize=9)
    ax.set(ylim=(0, counts.max() * 1.18), ylabel='Observations')
    return fig


def plot_distributions(frame, dataset, y=None):
    """Mostra histogramas globais ou frequências relativas dentro de cada classe."""
    cols = BANK_NUMERIC if dataset == 'bank' else CTG_FEATURES
    title = 'Numeric distributions' if y is None else 'Distributions within each class'
    fig, axes = _panels(len(cols), title)
    for ax, col in zip(axes, cols):
        values = frame[col].dropna()
        bins = np.histogram_bin_edges(values, bins=25 if values.nunique() > 10 else values.nunique())
        if y is None:
            ax.hist(values, bins=bins, color=COLORS[0], edgecolor='white', linewidth=.35)
        else:
            for c, name in enumerate(CLASS_NAMES[dataset]):
                group = frame.loc[np.asarray(y) == c, col].dropna()
                if len(group):
                    ax.hist(group, bins=bins, histtype='step', linewidth=1.5, color=COLORS[c],
                            weights=np.full(len(group), 100 / len(group)), label=name)
        ax.set_xlabel(f'{col} ({UNITS[col]})' if col in UNITS else col, fontsize=9)
        ax.set_ylabel('Count' if y is None else 'Within class (%)', fontsize=8)
    if y is not None:
        axes[0].legend(fontsize=8)
    return fig


def plot_categories(frame, y=None):
    """Mostra contagens das categorias Bank ou taxas de subscrição por categoria."""
    cols = list(BANK_LEVELS) if y is None else ['job', 'month', 'poutcome']
    title = 'Categorical distributions' if y is None else 'Subscription rate by group'
    fig, axes = _panels(len(cols), title, height=3.35)
    for ax, col in zip(axes, cols):
        labels = frame[col].fillna('unknown')
        if y is None:
            values = labels.value_counts()
        else:
            values = pd.Series(np.asarray(y), index=frame.index).groupby(labels).mean().mul(100)
        values = values.reindex(BANK_LEVELS[col].split()).dropna() if col == 'month' else values.sort_values(ascending=False)
        bars = ax.barh(values.index, values, color=COLORS[0 if y is None else 2])
        ax.invert_yaxis()
        ax.bar_label(bars, fmt='%d' if y is None else '%.1f', fontsize=8, padding=2)
        ax.set(title=col, xlabel='Count' if y is None else 'Subscribed (%)',
               xlim=(0, max(1, values.max() * 1.28)))
    return fig


def box_statistics(values):
    """Calcula quartis, limites, extremos observados e outliers de Tukey."""
    x = np.asarray(values, dtype=float).ravel()
    if not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected finite observations')
    q1, median, q3 = np.quantile(x, [.25, .50, .75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    inside = (x >= lower) & (x <= upper)
    return {'q1': q1, 'median': median, 'q3': q3, 'iqr': iqr,
            'lower': lower, 'upper': upper, 'low': x[inside].min(),
            'high': x[inside].max(), 'outliers': x[~inside]}


def outlier_table(frame):
    """Conta observações fora dos limites de Tukey por coluna numérica."""
    rows = {}
    for name in frame.select_dtypes('number'):
        stats = box_statistics(frame[name].dropna())
        stats['count'] = len(stats.pop('outliers'))
        rows[name] = stats
    return pd.DataFrame(rows).T


def _draw_box(ax, position, values, color):
    """Desenha a caixa com retângulo, linhas e marcadores elementares."""
    s = box_statistics(values)
    ax.add_patch(Rectangle((position - .31, s['q1']), .62, s['iqr'],
                           facecolor=color + '35', edgecolor=color, linewidth=1.4))
    ax.hlines(s['median'], position - .31, position + .31, color=color, linewidth=2.1)
    for tip, edge in [(s['low'], s['q1']), (s['high'], s['q3'])]:
        ax.vlines(position, tip, edge, color=color)
        ax.hlines(tip, position - .15, position + .15, color=color)
    ax.scatter(np.full(len(s['outliers']), position), s['outliers'], s=11,
               facecolors='none', edgecolors=color, alpha=.7)


def plot_bank_checks(frame):
    """Quantifica categorias unknown, ausência de contacto prévio e saldos extremos."""
    fig, axes = _panels(3, 'Missing information and extreme balances', height=3.4)
    counts = frame[list(BANK_LEVELS)].eq('unknown').sum()
    counts = counts[counts > 0].sort_values()
    bars = axes[0].barh(counts.index, counts, color=COLORS[0])
    axes[0].bar_label(bars, padding=2)
    axes[0].set(xlim=(0, len(frame) * 1.1), title='“unknown”', xlabel='Count')
    contact = frame.pdays.eq(-1)
    bars = axes[1].bar(['Never (−1)', 'Previous'], [contact.sum(), (~contact).sum()], color=COLORS[:2])
    axes[1].bar_label(bars, padding=2)
    axes[1].set(ylim=(0, len(frame) * 1.1), title='pdays', ylabel='Records')
    _draw_box(axes[2], 0, frame.balance.dropna(), COLORS[2])
    axes[2].set(xticks=[], ylabel='Balance (EUR)', title='Tukey outliers')
    return fig


def plot_correlation(frame):
    """Desenha a matriz de correlações de Pearson das variáveis numéricas."""
    corr = frame.select_dtypes('number').corr()
    size = 6 if len(corr) < 10 else 9
    fig, ax = plt.subplots(figsize=(size, size), layout='constrained')
    im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
    fig.colorbar(im, ax=ax, shrink=.75, label='Pearson r')
    ax.set_xticks(range(len(corr)), corr.columns, rotation=65, ha='right', fontsize=8)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=8)
    ax.set_title('Numeric correlations')
    for i, j in zip(*np.tril_indices(len(corr), -1)):
        value = corr.iat[i, j]
        if len(corr) < 10 or abs(value) >= .7:
            ax.text(j, i, f'{value:.2f}', ha='center', va='center', fontsize=7,
                    color='white' if abs(value) > .58 else 'black')
    return fig


def correlated_pairs(frame, minimum=0.8):
    """Ordena os pares únicos com correlação absoluta pelo menos igual ao mínimo."""
    corr = frame.select_dtypes('number').corr()
    pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1)).stack()
    pairs.index.names = ['first', 'second']
    return pairs[pairs.abs() >= minimum].sort_values(key=abs, ascending=False).rename('r').reset_index()


def plot_ctg_scatter(frame, y):
    """Relaciona três pares de medições CTG, distinguindo as classes."""
    pairs = [('ASTV', 'MSTV'), ('LB', 'Median'), ('AC', 'DP')]
    fig, axes = _panels(3, 'CTG segments by fetal state', height=3.35)
    for ax, (a, b) in zip(axes, pairs):
        for c, name in enumerate(CLASS_NAMES['ctg']):
            group = frame.loc[np.asarray(y) == c]
            ax.scatter(group[a], group[b], s=10, marker=['o', 's', '^'][c], alpha=.52, color=COLORS[c], label=name)
        ax.set_xlabel(f'{a} ({UNITS[a]})')
        ax.set_ylabel(f'{b} ({UNITS[b]})' if b in UNITS else b)
    axes[1].legend(fontsize=8)
    return fig


def _successful(runs, phase='final'):
    """Seleciona uma fase de um único dataset e exclui falhas explícitas."""
    if len({r['dataset'] for r in runs}) != 1:
        raise ValueError('Provide runs for one dataset')
    return [r for r in runs if r['phase'] == phase and not r['failed']]


def _group(runs, arch, algorithm):
    """Filtra uma combinação de arquitetura e algoritmo."""
    return [r for r in runs if r['architecture'] == arch and r['algorithm'] == algorithm]


def history_quantiles(runs, loss, axis='epoch_equivalents'):
    """Alinha pelo último estado já disponível, sem extrapolar além de cada treino."""
    histories = [r['history'] for r in runs if not r['failed']]
    grid = np.unique(np.concatenate([h[axis] for h in histories]))
    values = np.full((len(histories), len(grid)), np.nan)
    for i, history in enumerate(histories):
        cost = np.asarray(history[axis], dtype=float)
        if np.any(np.diff(cost) <= 0):
            raise ValueError('Expected increasing cumulative costs')
        valid = (grid >= cost[0]) & (grid <= cost[-1])
        # Para BFGS, os saltos incluem todas as avaliações durante a pesquisa linear.
        last = np.searchsorted(cost, grid[valid], side='right') - 1
        values[i, valid] = np.asarray(history[loss])[last]
    q1, median, q3 = np.nanquantile(values, [.25, .5, .75], axis=0)
    return pd.DataFrame({axis: grid, 'q1': q1, 'median': median, 'q3': q3,
                         'n': np.isfinite(values).sum(axis=0)})


def plot_training(runs, architecture, axis='epoch_equivalents'):
    """Compara as medianas e intervalos interquartis dos três algoritmos."""
    valid = _successful(runs)
    fig, axes = _panels(2, f'Architecture {architecture} · median and interquartile range', height=3.5)
    for ax, key in zip(axes, ['train_loss', 'validation_loss']):
        for i, algorithm in enumerate(ALGORITHMS):
            group = _group(valid, architecture, algorithm)
            if not group:
                continue
            q = history_quantiles(group, key, axis)
            # O piso só afeta a representação de perdas exatamente nulas.
            ax.step(q[axis], q['median'].clip(lower=1e-15), color=COLORS[i], label=algorithm, where='post')
            ax.fill_between(q[axis], q.q1.clip(lower=1e-15), q.q3.clip(lower=1e-15),
                            color=COLORS[i], alpha=.16, step='post')
        ax.set(yscale='log', title='Training' if key == 'train_loss' else 'Validation',
               xlabel='Epoch-equivalents' if axis == 'epoch_equivalents' else 'Elapsed time (s)',
               ylabel='Cross-entropy')
        ax.legend(fontsize=8)
    return fig


def summary_tables(runs, decision='default'):
    """Produz a tabela 3 × 3 e médias das restantes métricas, contabilizando falhas."""
    valid = _successful(runs)
    grid = pd.DataFrame(index=ARCHITECTURES, columns=ALGORITHMS)
    details = []
    for arch in ARCHITECTURES:
        for alg in ALGORITHMS:
            group = _group(valid, arch, alg)
            attempts = _group([r for r in runs if r['phase'] == 'final'], arch, alg)
            row = {'architecture': arch, 'algorithm': alg, 'n': len(group),
                   'failed': len(attempts) - len(group)}
            details.append(row)
            if not group:
                grid.loc[arch, alg] = 'No successful runs'
                continue
            scores = [r['metrics'][decision] for r in group]
            for name in scores[0]:
                if name == 'confusion_matrix':
                    continue
                values = np.asarray([m[name] for m in scores])
                if values.ndim == 1:
                    row[name] = values.mean()
                else:
                    for c, value in enumerate(values.mean(axis=0)):
                        row[f'{name}_{c}'] = value
            f1 = np.array([m['macro_f1'] for m in scores])
            row.update(accuracy_sd=pd.Series([m['accuracy'] for m in scores]).std(),
                       macro_f1_sd=pd.Series(f1).std(), median=np.median(f1),
                       best=f1.max(), worst=f1.min(),
                       seconds=np.mean([r['seconds'] for r in group]))
            grid.loc[arch, alg] = (
                f"Acc {row['accuracy']:.4f} ± {row['accuracy_sd']:.4f}\n"
                f"F1 {row['macro_f1']:.4f} ± {row['macro_f1_sd']:.4f}\n"
                f"Med {row['median']:.4f} · best {row['best']:.4f} · worst {row['worst']:.4f}\n"
                f"{row['seconds']:.3f} s · n={len(group)}")
    return grid, pd.DataFrame(details).set_index(['architecture', 'algorithm'])


def mean_confusion(runs, decision='default'):
    """Normaliza cada matriz por linha antes de calcular a média do grupo."""
    matrices = np.array([r['metrics'][decision]['confusion_matrix'] for r in runs if not r['failed']], dtype=float)
    totals = matrices.sum(axis=2, keepdims=True)
    normalized = np.divide(matrices, totals, out=np.zeros_like(matrices), where=totals != 0)
    return normalized.mean(axis=0)


def plot_confusions(runs, decision='default'):
    """Desenha as nove matrizes de confusão normalizadas na mesma escala."""
    valid = _successful(runs)
    labels = CLASS_NAMES[runs[0]['dataset']]
    fig, axes = _panels(9, 'Mean row-normalized confusion matrices', height=3)
    for ax, (arch, alg) in zip(axes, [(a, g) for a in ARCHITECTURES for g in ALGORITHMS]):
        group = _group(valid, arch, alg)
        ax.set_title(f'{arch} · {alg} (n={len(group)})', fontsize=10)
        if not group:
            continue
        cm = mean_confusion(group, decision)
        ax.grid(False)
        ax.imshow(cm, cmap='Blues', vmin=0, vmax=1)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(range(len(labels)), labels)
        ax.set(xlabel='Predicted', ylabel='Actual')
        for (i, j), value in np.ndenumerate(cm):
            ax.text(j, i, f'{value:.1%}', ha='center', va='center', fontsize=9,
                    color='white' if value > .55 else 'black')
    return fig


def plot_boxes(runs, decision='default'):
    """Compara macro-F1 nas nove configurações com caixas desenhadas à mão."""
    valid = _successful(runs)
    fig, ax = plt.subplots(figsize=(9, 3.9), layout='constrained')
    names = []
    for arch in ARCHITECTURES:
        for i, alg in enumerate(ALGORITHMS):
            scores = [r['metrics'][decision]['macro_f1'] for r in _group(valid, arch, alg)]
            if scores:
                _draw_box(ax, len(names), scores, COLORS[i])
            names.append(f'{arch} · {alg}')
    ax.set_xticks(range(9), names, fontsize=9)
    ax.set(ylabel='Macro-F1', title='Variation across initializations', xlim=(-.6, 8.6))
    ax.grid(axis='y', alpha=.2)
    return fig


def representative_runs(runs):
    """Escolhe algoritmo e repetição por macro-F1 de validação, sem ler o teste."""
    valid = _successful(runs)
    chosen = []
    for arch in ARCHITECTURES:
        groups = [_group(valid, arch, alg) for alg in ALGORITHMS]
        groups = [g for g in groups if g]
        if not groups:
            raise ValueError(f'No valid runs for {arch}')
        medians = [np.median([r['validation_macro_f1'] for r in g]) for g in groups]
        idx = int(np.argmax(medians))
        # Para 30 repetições a mediana pode ficar entre duas. Desempata pela semente.
        chosen.append(min(groups[idx], key=lambda r: (abs(r['validation_macro_f1'] - medians[idx]), r['seed'])))
    return chosen


def plot_curves(y, series):
    """Mostra ROC e precisão-recall para um dicionário nome → probabilidade positiva."""
    fig, axes = _panels(2, 'Binary ranking performance', height=3.7)
    for i, (name, p) in enumerate(series.items()):
        fpr, tpr, _ = roc_curve(y, p)
        precision, recall, _ = precision_recall_curve(y, p)
        axes[0].plot(fpr, tpr, color=COLORS[i % len(COLORS)], label=name)
        axes[1].step(recall, precision, where='post', color=COLORS[i % len(COLORS)], label=name)
    axes[0].plot([0, 1], [0, 1], '--', color='gray', linewidth=1)
    axes[1].axhline(np.mean(y), ls='--', color='gray', linewidth=1)
    axes[0].set(title='ROC', xlabel='False positive rate', ylabel='True positive rate')
    axes[1].set(title='Precision–recall', xlabel='Recall', ylabel='Precision')
    for ax in axes:
        ax.set(xlim=(-.01, 1.01), ylim=(-.01, 1.03))
        ax.legend(fontsize=8)
    return fig


def plot_class_metrics(runs, decision='default'):
    """Compara médias por classe em cada uma das nove combinações."""
    valid = _successful(runs)
    names = CLASS_NAMES[runs[0]['dataset']]
    fig, axes = _panels(9, 'Class-wise performance', height=2.5)
    for ax, (arch, alg) in zip(axes, [(a, g) for a in ARCHITECTURES for g in ALGORITHMS]):
        group = _group(valid, arch, alg)
        if not group:
            continue
        for i, name in enumerate(['precision', 'recall', 'f1']):
            values = np.mean([r['metrics'][decision][name] for r in group], axis=0)
            ax.bar(np.arange(len(names)) + (i - 1) * .24, values, width=.23,
                   label=name.capitalize(), color=COLORS[i])
        ax.set_xticks(range(len(names)), names)
        ax.set(ylim=(0, 1.25), title=f'{arch} · {alg}')
    axes[0].legend(ncol=3, fontsize=7, loc='upper center')
    return fig


def imbalance_table(runs):
    """Compara o Adam sem e com pesos nas mesmas sementes por arquitetura."""
    base = _successful(runs)
    weighted = _successful(runs, 'imbalance')
    binary = runs[0]['dataset'] == 'bank'
    rows = []
    for arch in ARCHITECTURES:
        groups = [_group(group, arch, 'Adam') for group in [base, weighted]]
        paired = {r['seed'] for r in groups[0]} & {r['seed'] for r in groups[1]}
        if not paired:
            raise ValueError(f'No paired seeds for {arch}')
        for label, group in zip(['Plain', 'Weighted'], groups):
            for decision in (['default', 'tuned'] if binary else ['default']):
                metrics = [r['metrics'][decision] for r in group if r['seed'] in paired]
                row = {'architecture': arch, 'loss': label, 'decision': decision, 'n': len(paired)}
                for key in ['accuracy', 'balanced_accuracy', 'macro_f1']:
                    row[key] = np.mean([m[key] for m in metrics])
                for c in range(1, 2 if binary else 3):
                    for key in ['precision', 'recall']:
                        row[f'{key}_{c}'] = np.mean([m[key][c] for m in metrics])
                rows.append(row)
    return pd.DataFrame(rows)


def plot_imbalance(runs):
    """Compara métricas emparelhadas do estudo de desequilíbrio."""
    table = imbalance_table(runs)
    fig, axes = _panels(3, 'Class weighting and decision rule · Adam', height=4)
    for ax, arch in zip(axes, ARCHITECTURES):
        group = table[table.architecture == arch]
        cols = table.columns[4:]
        width = .8 / len(group)
        for i, (_, row) in enumerate(group.iterrows()):
            offset = (i - (len(group) - 1) / 2) * width
            label = row.loss
            if len(group) == 4:
                label += ' · 0.5' if row.decision == 'default' else ' · tuned'
            ax.bar(np.arange(len(cols)) + offset, row[cols].astype(float), width=width,
                   label=label, color=COLORS[i])
        ax.set_xticks(range(len(cols)), [c.replace('_', ' ') for c in cols], rotation=50, ha='right')
        ax.set(ylim=(0, 1.28), title=f'{arch} · {group.n.iloc[0]} pairs')
    axes[0].legend(fontsize=7, ncol=2, loc='upper center')
    return fig


# ===== EXPERIMENTS =====

DATASETS = ("bank", "ctg")
TASKS = {"bank": "binary", "ctg": "multiclass"}
DEFAULT_BUDGET = 500
_WORKER_CONTEXT = None


def _json_bytes(value):
    """Canonical JSON bytes; numerical failures become null, never invalid JSON."""
    return json.dumps(_json_value(value), sort_keys=True, ensure_ascii=False,
                      allow_nan=False, separators=(",", ":")).encode("utf-8")


def _digest(value):
    """Stable identity for a job, manifest, or checkpoint payload."""
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _read_json(path):
    """Read one complete JSON file; malformed content is an explicit error."""
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def _atomic_json(path, value):
    """Save atomically in the destination directory, including on Windows."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
            name = file.name
            file.write(_json_bytes(value))
            file.flush()
            os.fsync(file.fileno())
        os.replace(name, path)
    finally:
        if name is not None and os.path.exists(name):
            os.unlink(name)


@contextlib.contextmanager
def _study_lock(directory):
    """Prevent two controllers writing to the same study directory."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / ".running"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f"Study locked: {lock}. If a prior process crashed, "
                           "check that it stopped before removing the lock file.") from exc
    try:
        with os.fdopen(fd, "w") as file:
            file.write(str(os.getpid()))
        yield
    finally:
        lock.unlink(missing_ok=True)


def prepare_experiment_data(dataset, data_dir="data"):
    """Read original sources, fixed outer split and five training-only folds.

    No test feature transformation takes place here. The original data and
    outer indices remain in the controller; only fitted train/val arrays
    are passed to workers.
    """
    data_dir = Path(data_dir)
    if dataset == "bank":
        path = data_dir / "bank.csv"
        frame, y = load_bank(path)
        ids = None
    elif dataset == "ctg":
        path = data_dir / "CTG.xls"
        frame, y, ids = load_ctg(path, return_ids=True)
    else:
        raise ValueError("unknown dataset")
    source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    split = stratified_split(y, seed=42)
    outer = split["train"]
    folds = []
    for tr, va in stratified_kfold(y[outer], n_splits=5, seed=42):
        folds.append({"train": outer[tr], "validation": outer[va]})
    # The two original fold implementations must agree, not silently choose
    # a different split when both modules are combined.
    expected = stratified_folds(y, outer, k=5, seed=42)
    for left, right in zip(folds, expected):
        for name in ("train", "validation"):
            if not np.array_equal(left[name], right[name]):
                raise RuntimeError("inconsistent stratified CV implementations")
    final = prepare_split(frame, y, split, dataset)
    prepared_folds = [prepare_split(frame, y, fold, dataset) for fold in folds]
    # Do not pass an object containing raw test rows to child processes.
    def worker_subset(prepared):
        """Strip fitted state and one-hot targets not used by the network."""
        return {name: {"X": prepared[name]["X"], "y": prepared[name]["y"]}
                for name in ("train", "validation")} | {"weights": prepared["weights"]}
    context = {"dataset": dataset, "final": worker_subset(final),
               "folds": [worker_subset(p) for p in prepared_folds]}
    return {"dataset": dataset, "frame": frame, "y": y, "ids": ids,
            "source_hash": source_hash, "split": split, "folds": folds,
            "prepared": final, "worker_context": context}


def _code_hash():
    """Reuse Commit 04 checkpoints only for this exact consolidated training core."""
    text = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    start = b"# BEGIN " + b"TRAINING_CORE\n"
    end = b"\n# END " + b"TRAINING_CORE"
    core = text.split(start, 1)[1].split(end, 1)[0]
    digest = hashlib.sha256(core).hexdigest()
    # The canonical implementation is a namespace-only consolidation of
    # Commit 04. Changes inside the core invalidate its earlier checkpoints.
    return COMMIT04_PROTOCOL_SHA256 if digest == CONSOLIDATED_CORE_SHA256 else digest

def study_manifest(bundle, budget):
    """Identify a study by inputs, exact schedule, software and fixed partitions."""
    dataset = bundle["dataset"]
    return {"schema": 1, "dataset": dataset, "budget": int(budget),
            "dataset_sha256": bundle["source_hash"], "code_sha256": _code_hash(),
            "partition_sha256": _digest({"split": bundle["split"], "folds": bundle["folds"]}),
            "plan_sha256": _digest(study_plan(dataset, budget=budget)),
            "numpy": np.__version__, "pandas": pd.__version__,
            "python": ".".join(map(str, sys.version_info[:2]))}


def _ensure_manifest(directory, manifest):
    """Create or strictly validate the manifest before reusing checkpoints."""
    path = Path(directory) / "manifest.json"
    if path.exists():
        if _read_json(path) != manifest:
            raise ValueError(f"Study configuration changed: {path}. Choose a new results directory.")
    else:
        _atomic_json(path, manifest)


def run_experiment_job(job, context):
    """Run one tuning, final, or weighted job using only training/validation."""
    dataset = job["dataset"]
    if context["dataset"] != dataset:
        raise ValueError("job dataset and worker data differ")
    phase = job["phase"]
    prep = context["folds"][job["fold"]] if phase == "tuning" else context["final"]
    train, val = prep["train"], prep["validation"]
    Xtr, Ytr, Xva, Yva = train["X"], train["y"], val["X"], val["y"]
    task = TASKS[dataset]
    layers = architecture_layers(Xtr.shape[1], job["architecture"], task)
    theta0 = init_params(layers, seed=job["seed"])
    weights = prep["weights"] if job["weighted"] else None
    options = {**job, "class_weights": weights, "track_validation_f1": phase != "tuning"}
    trainer = {"GD": train_gradient_descent, "Adam": train_adam,
               "BFGS": train_bfgs}[job["algorithm"]]
    started = perf_counter()
    try:
        theta, history = trainer(theta0, layers, Xtr, Ytr, Xva, Yva, task, options)
        probs = (predict_proba(theta, layers, Xva, task)
                 if phase != "tuning" and not history["failed"] else None)
        record = validation_record(job, history, history["elapsed_time"], history["n_evals"],
                                     Yva, probs, weights)
    except (FloatingPointError, MemoryError) as exc:
        # Numerical/memory failure is reported; programming/configuration errors
        # are not swallowed and must stop the study for correction.
        record = validation_record(job, {}, perf_counter() - started, None,
                                     Yva, weights=weights,
                                     failure=type(exc).__name__ + ": " + str(exc),
                                     diverged=isinstance(exc, FloatingPointError))
        theta = None
    record["n_train"] = len(Ytr)
    record["n_parameters"] = count_params(layers)
    record["layers"] = list(layers)
    record["initial_sha256"] = hashlib.sha256(theta0.tobytes()).hexdigest()
    if not record["failed"]:
        if phase != "tuning":
            actual = loss(theta, layers, Xva, Yva, task)
            if not np.isclose(actual, record["validation_ce"], rtol=1e-10, atol=1e-12):
                raise RuntimeError("returned parameters do not match best validation loss")
        else:
            theta = None  # tuning checkpoints need histories, not parameters
    else:
        theta = None
    return {"job": job, "record": record, "theta": theta}


def _worker_init(context):
    """Install read-only training/validation inputs once per spawned process."""
    global _WORKER_CONTEXT
    _WORKER_CONTEXT = context


def _worker_job(job):
    """Picklable process-pool task, using an initializer rather than per-job data."""
    return run_experiment_job(job, _WORKER_CONTEXT)


def _checkpoint_path(directory, job):
    """A stable file name identifies the exact job, not just its seed."""
    return Path(directory) / job["phase"] / (_digest(job) + ".json")


def _load_checkpoint(directory, job):
    """Read and validate a completed checkpoint; None means no completed run."""
    path = _checkpoint_path(directory, job)
    if not path.exists():
        return None
    body = _read_json(path)
    if body.get("job") != _json_value(job) or body.get("checksum") != _digest(body.get("payload")):
        raise ValueError(f"Checkpoint identity or checksum mismatch: {path}")
    result = body["payload"]
    record = result["record"]
    if result["job"] != body["job"] or any(record.get(k) != v for k, v in body["job"].items()):
        raise ValueError(f"Wrong recorded job: {path}")
    if not record["failed"] and job["phase"] != "tuning":
        theta = np.asarray(result["theta"], dtype=float)
        if theta.shape != (record["n_parameters"],) or not np.isfinite(theta).all():
            raise ValueError(f"Missing frozen parameters: {path}")
    return result


def _store_checkpoint(directory, result):
    """Commit a completed run on disk immediately, with a content checksum."""
    job = result["job"]
    payload = _json_value(result)
    _atomic_json(_checkpoint_path(directory, job),
                 {"job": job, "payload": payload, "checksum": _digest(payload)})


def _report_progress(progress, completed, total, job, record, resumed=False):
    """Notify the controller after a completed or recovered run."""
    if progress is not None:
        progress(completed, total, job, record, resumed)


def run_experiment_stage(jobs, context, directory, workers=1, progress=None):
    """Execute/resume a stage, preserving order and recording each completed fit.

    Wide full-memory BFGS is deliberately serialized to reduce RAM pressure.
    The controller only writes checkpoints; workers never touch output files.
    """
    jobs = list(jobs)
    if (not isinstance(workers, int) or isinstance(workers, bool) or workers < 1
            or len({_digest(job) for job in jobs}) != len(jobs)):
        raise ValueError("workers must be positive and jobs unique")
    completed, pending = {}, []
    for job in jobs:
        result = _load_checkpoint(directory, job)
        if result is None:
            pending.append(job)
        else:
            completed[_digest(job)] = result
            _report_progress(progress, len(completed), len(jobs), job, result["record"], True)

    def save_result(result):
        """Save before reporting; keep a deterministic output list."""
        job = result["job"]
        _store_checkpoint(directory, result)
        completed[_digest(job)] = result
        _report_progress(progress, len(completed), len(jobs), job, result["record"])

    regular = [j for j in pending if not (j["algorithm"] == "BFGS" and j["architecture"] == "B")]
    heavy = [j for j in pending if j["algorithm"] == "BFGS" and j["architecture"] == "B"]
    for group, n_workers in ((regular, workers), (heavy, 1)):
        if not group:
            continue
        if n_workers == 1:
            for job in group:
                save_result(run_experiment_job(job, context))
        else:
            pool = ProcessPoolExecutor(max_workers=min(n_workers, len(group)),
                                       mp_context=mp.get_context("spawn"),
                                       initializer=_worker_init, initargs=(context,))
            iterator = iter(group)
            futures = set()
            try:
                # Bound queued work so an interrupt does not drain hundreds
                # of already-submitted jobs before returning control.
                for _ in range(min(n_workers * 2, len(group))):
                    futures.add(pool.submit(_worker_job, next(iterator)))
                while futures:
                    done, futures = wait(futures, return_when=FIRST_COMPLETED)
                    for future in done:
                        save_result(future.result())
                        job = next(iterator, None)
                        if job is not None:
                            futures.add(pool.submit(_worker_job, job))
            finally:
                pool.shutdown(wait=True, cancel_futures=True)
    return [completed[_digest(job)] for job in jobs]


def _load_complete_stage(jobs, directory):
    """Refuse to evaluate an incomplete stage instead of starting new training."""
    outputs = []
    for job in jobs:
        result = _load_checkpoint(directory, job)
        if result is None:
            raise ValueError("Training incomplete. Run the train stage first.")
        outputs.append(result)
    return outputs


def _freeze_payload(manifest, selected, tuned, trained):
    """Freeze tuning selections, checkpoints and curve representatives before testing."""
    records = [r["record"] for r in trained]
    representatives = representative_runs(records)
    return {"manifest": manifest,
            "selected": [{"architecture": a, "algorithm": m, "learning_rate": rate}
                         for (a, m), rate in sorted(selected.items())],
            "tuning_checksums": [_digest(item) for item in tuned],
            "training_checksums": [_digest(item) for item in trained],
            "representatives": [{"architecture": r["architecture"], "algorithm": r["algorithm"],
                                 "seed": r["seed"]} for r in representatives]}


def _append_training_session(directory, started, status):
    """Keep actual controller wall times across completed and interrupted sessions."""
    path = Path(directory) / "training_sessions.json"
    previous = _read_json(path) if path.exists() else []
    previous.append({"elapsed_seconds": perf_counter() - started, "status": status})
    _atomic_json(path, previous)


def train_study(bundle, directory, budget=DEFAULT_BUDGET, workers=1, progress=None):
    """Complete all 900 tuning, 270 final and 90 weighted fits for one dataset.

    Uses the agreed study plan, trains only on training/validation, and stores
    fixed model choices, thresholds and weights before returning.
    """
    directory = Path(directory)
    manifest = study_manifest(bundle, budget)
    with _study_lock(directory):
        _ensure_manifest(directory, manifest)
        started = perf_counter()
        status = "failed"
        try:
            plan = study_plan(bundle["dataset"], budget=budget)
            context = bundle["worker_context"]
            tuned = run_experiment_stage(plan["tuning"], context, directory, workers, progress)
            selected, summary = select_learning_rates([r["record"] for r in tuned])
            _atomic_json(directory / "tuning_summary.json", summary.to_dict(orient="records"))
            plan = study_plan(bundle["dataset"], budget=budget, selected=selected)
            trained = run_experiment_stage(plan["final"] + plan["imbalance"], context,
                                           directory, workers, progress)
            frozen = _freeze_payload(manifest, selected, tuned, trained)
            frozen_path = directory / "frozen.json"
            if frozen_path.exists() and _read_json(frozen_path) != frozen:
                raise ValueError("Frozen decisions differ; do not overwrite existing study")
            _atomic_json(frozen_path, frozen)
            status = "complete"
            return frozen
        except KeyboardInterrupt:
            status = "interrupted"
            raise
        finally:
            _append_training_session(directory, started, status)


def load_frozen_study(bundle, directory, budget=DEFAULT_BUDGET):
    """Check all checkpoint identities and the freeze marker without accessing test."""
    directory = Path(directory)
    manifest = study_manifest(bundle, budget)
    if not (directory / "manifest.json").exists() or not (directory / "frozen.json").exists():
        raise ValueError("No frozen complete study. Finish training first.")
    if _read_json(directory / "manifest.json") != manifest:
        raise ValueError("Study manifest differs from current code, data or budget")
    plan = study_plan(bundle["dataset"], budget=budget)
    tuned = _load_complete_stage(plan["tuning"], directory)
    selected, _ = select_learning_rates([r["record"] for r in tuned])
    plan = study_plan(bundle["dataset"], budget=budget, selected=selected)
    trained = _load_complete_stage(plan["final"] + plan["imbalance"], directory)
    frozen = _freeze_payload(manifest, selected, tuned, trained)
    if _read_json(directory / "frozen.json") != frozen:
        raise ValueError("Frozen choices/checkpoints changed")
    return frozen, tuned, trained


def evaluate_study(bundle, directory, budget=DEFAULT_BUDGET, *, decisions_fixed=False):
    """Evaluate every frozen successful model and baselines on the test set once.

    A cached, checksummed evaluation is returned on repeated calls. This
    stage does no tuning, fits no network, and selects no threshold/model.
    """
    if not decisions_fixed:
        raise ValueError("Confirm that all training and decisions are fixed")
    directory = Path(directory)
    with _study_lock(directory):
        frozen, _, trained = load_frozen_study(bundle, directory, budget)
        freeze_hash = _digest(frozen)
        output_path = directory / "evaluation.json"
        if output_path.exists():
            cached = _read_json(output_path)
            if cached.get("freeze_sha256") != freeze_hash or cached.get("checksum") != _digest(cached.get("payload")):
                raise ValueError("Cached evaluation does not match the frozen study")
            return cached["payload"]
        # Fit fixed-configuration reference models using train/validation only,
        # before the test feature matrix is transformed.
        evaluation_started = perf_counter()
        baseline_models = fit_baselines(bundle["prepared"], seed=42)
        val = bundle["prepared"]["validation"]
        validation_refs = evaluate_baselines(baseline_models, val)
        metric_checks = verify_metrics(val["y"], validation_refs["logistic"]["probabilities"])
        subset = prepare_test(bundle["frame"], bundle["y"], bundle["split"],
                                bundle["prepared"]["state"], decisions_fixed=True)
        records, task = [], TASKS[bundle["dataset"]]
        for item in trained:
            record = item["record"].copy()
            if not record["failed"]:
                theta, layers = np.asarray(item["theta"], dtype=float), record["layers"]
                p = predict_proba(theta, layers, subset["X"], task)
                z = forward_logits(theta, layers, subset["X"])
                score_frozen_run(record, subset["y"], p, z, decisions_fixed=True)
            records.append(record)
        refs = evaluate_baselines(baseline_models, subset)
        payload = {"dataset": bundle["dataset"], "frozen": frozen,
                   "runs": records, "test_y": subset["y"], "baselines": refs,
                   "validation_baselines": validation_refs,
                   "metric_verification": metric_checks.to_dict(orient="records"),
                   "max_metric_difference": float(metric_checks.absolute_difference.max()),
                   "evaluation_elapsed_seconds": perf_counter() - evaluation_started}
        payload = _json_value(payload)
        _atomic_json(output_path, {"freeze_sha256": freeze_hash, "checksum": _digest(payload),
                                   "payload": payload})
        return payload


def collect_study_outputs(bundle, directory, budget=DEFAULT_BUDGET):
    """Collect all validated run records for the final notebook without new scoring."""
    directory = Path(directory)
    frozen, tuned, _ = load_frozen_study(bundle, directory, budget)
    path = directory / "evaluation.json"
    if not path.exists():
        raise ValueError("Complete the separate evaluation stage before collecting results")
    body = _read_json(path)
    if body.get("freeze_sha256") != _digest(frozen) or body.get("checksum") != _digest(body.get("payload")):
        raise ValueError("Evaluation checksum or freeze mismatch")
    sessions_path = directory / "training_sessions.json"
    sessions = _read_json(sessions_path) if sessions_path.exists() else []
    return {"frozen": frozen, "tuning_runs": [r["record"] for r in tuned],
            "evaluation": body["payload"], "training_sessions": sessions,
            "recorded_training_wall_seconds": sum(s["elapsed_seconds"] for s in sessions)}


def export_study_figures(evaluation, directory):
    """Export all required final plots and tables from frozen metrics, no fitting."""
    import matplotlib.pyplot as plt

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    runs = evaluation["runs"]

    def save(figure, name):
        """Save and close a figure; keep test results unchanged."""
        figure.savefig(directory / (name + ".png"), dpi=160, bbox_inches="tight")
        plt.close(figure)

    for arch in "ABC":
        save(plot_training(runs, arch), "training_" + arch)
        save(plot_training(runs, arch, axis="elapsed_seconds"), "training_time_" + arch)
    decisions = ["default", "tuned"] if evaluation["dataset"] == "bank" else ["default"]
    for decision in decisions:
        grid, details = summary_tables(runs, decision)
        grid.to_csv(directory / f"summary_{decision}.csv")
        details.to_csv(directory / f"metrics_{decision}.csv")
        save(plot_confusions(runs, decision), f"confusion_{decision}")
        save(plot_boxes(runs, decision), f"macro_f1_{decision}")
    if evaluation["dataset"] == "bank":
        by_key = {(r["architecture"], r["algorithm"], r["seed"]): r
                  for r in runs if r["phase"] == "final" and not r["failed"]}
        chosen = evaluation["frozen"]["representatives"]
        scores = {f'{r["architecture"]} {r["algorithm"]}': by_key[
            (r["architecture"], r["algorithm"], r["seed"])]["scores"] for r in chosen}
        save(plot_curves(np.asarray(evaluation["test_y"]), scores), "roc_pr")
    else:
        save(plot_class_metrics(runs), "class_metrics")
    imbalance_table(runs).to_csv(directory / "imbalance.csv", index=False)
    save(plot_imbalance(runs), "imbalance")
    baseline_table(evaluation["baselines"]).to_csv(directory / "baselines.csv")
    pd.DataFrame(evaluation["metric_verification"]).to_csv(directory / "metric_verification.csv", index=False)


def smoke_study(bundle, directory, workers=1, progress=None):
    """Exercise all 18 network combinations, weighted runs and real CV callbacks.

    Only one seed and two epoch-equivalents; one tuning job per architecture
    and mini-batch algorithm per dataset. No test access or official results.
    """
    dataset = bundle["dataset"]
    plan = study_plan(dataset, budget=2)
    tuning_jobs = [j for j in plan["tuning"] if j["seed"] == 31 and j["fold"] == 0
                   and np.isclose(j["learning_rate"], (1e-4 if j["algorithm"] == "GD" else 1e-5),
                                  rtol=1e-12, atol=0)]
    # Select explicit demo rates, never an empirical final tuning selection.
    selected = {(a, m): (1e-4 if m == "GD" else 1e-5)
                for a in "ABC" for m in ("GD", "Adam")}
    chosen = study_plan(dataset, budget=2, selected=selected)
    jobs = tuning_jobs + [j for j in chosen["final"] + chosen["imbalance"] if j["seed"] == 1]
    result = run_experiment_stage(jobs, bundle["worker_context"], directory, workers, progress)
    if len(result) != 18 or any(r["record"]["failed"] for r in result):
        raise RuntimeError("Real-data smoke test did not pass all 18 jobs")
    return result
# END TRAINING_CORE


# ===== FINAL NOTEBOOK WORKFLOW =====

def notebook_config(budget=None, workers=2, data_dir="data", results_dir=None):
    """Choose one common study budget and checkpoint directory, without test access.

    If budget is omitted and exactly one existing standard study directory
    is found, reuse its budget. Otherwise the agreed default is 500.
    A smaller budget is permitted by the assignment but must be fixed,
    justified, and applied equally before test evaluation.
    """
    if workers < 1 or int(workers) != workers:
        raise ValueError("workers must be a positive integer")
    if budget is None:
        candidates = [p for p in Path("results").glob("study_budget*")
                      if p.is_dir() and p.name.removeprefix("study_budget").isdigit()
                      and any((p / d / "manifest.json").exists() for d in DATASETS)]
        if len(candidates) > 1:
            raise ValueError("Multiple studies found. Set budget and results_dir explicitly.")
        budget = int(candidates[0].name.removeprefix("study_budget")) if candidates else DEFAULT_BUDGET
    if budget < 1 or int(budget) != budget:
        raise ValueError("budget must be a positive integer")
    budget = int(budget)
    root = Path(results_dir) if results_dir else Path("results") / f"study_budget{budget}"
    data_dir = Path(data_dir)
    for path in (data_dir / "bank.csv", data_dir / "CTG.xls"):
        if not path.is_file():
            raise FileNotFoundError(f"Place the original UCI file at {path}")
    # Spawned workers inherit these settings. Existing BLAS threads in the
    # notebook kernel can only be fixed reliably before importing NumPy.
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    config = {"budget": budget, "workers": int(workers), "data_dir": data_dir,
              "results_dir": root, "started": perf_counter()}
    print(f"Seed 42 | budget {budget} | workers {workers} | results {root}")
    print("Fixed study: 1,800 tuning + 540 final + 180 weighted fits; test is not used for selection.")
    return config


def _notebook_display(obj):
    """Display Jupyter output; print a readable representation outside a kernel."""
    try:
        from IPython.display import display
    except ImportError:
        print(obj)
    else:
        display(obj)


def _notebook_figure(fig):
    """Embed a PNG in the notebook even when its kernel uses an Agg backend."""
    from io import BytesIO
    from IPython.display import Image, display
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=120, bbox_inches="tight")
    display(Image(data=buffer.getvalue()))
    plt.close(fig)


def notebook_prepare(config):
    """Load both original datasets and construct fixed outer and inner splits."""
    return {dataset: prepare_experiment_data(dataset, config["data_dir"])
            for dataset in DATASETS}


def notebook_data_report(bundle):
    """Report source audit, fixed class counts, preprocessing and class weights."""
    dataset = bundle["dataset"]
    frame, y, split = bundle["frame"], bundle["y"], bundle["split"]
    prep = bundle["prepared"]
    audit = inspect_data(frame, y, dataset)
    print(f"{dataset.upper()} | {len(y)} observations | {frame.shape[1]} original features")
    variables = audit["variables"].copy()
    variables["unit_or_domain"] = [UNITS.get(name, "category" if name in BANK_LEVELS else "UCI scale/code")
                                   for name in variables.index]
    _notebook_display(variables)
    _notebook_display(pd.Series({k: v for k, v in audit.items() if k != "variables"},
                                name="Source inspection"))
    table = split_counts(y, split)
    _notebook_display(table.rename(columns=dict(enumerate(CLASS_NAMES[dataset]))))
    _notebook_display(pd.concat([split_counts(y, fold) for fold in bundle["folds"]],
                                keys=range(5), names=["fold", "subset"]))
    names = prep["state"]["names"]
    print(f"Model input dimension: {len(names)} | names: {names}")
    print("Training and validation shapes:", prep["train"]["X"].shape, prep["validation"]["X"].shape)
    _notebook_display(prep["state"]["skewness"])
    weights = [prep["weights"]] + [p["weights"] for p in bundle["worker_context"]["folds"]]
    _notebook_display(pd.DataFrame(weights, index=["outer training", *[f"fold {i}" for i in range(5)]],
                                  columns=CLASS_NAMES[dataset]))
    if dataset == "ctg":
        print("Recording overlap is a protocol limitation, not a feature.")
        _notebook_display(recording_overlap(bundle["ids"], split))
        _notebook_display(pd.concat([recording_overlap(bundle["ids"], f) for f in bundle["folds"]],
                                    keys=range(5), names=["fold"]))


def notebook_eda(bundle):
    """Render the required exploratory plots; associations use training rows only."""
    dataset = bundle["dataset"]
    frame, y = bundle["frame"], bundle["y"]
    idx = bundle["split"]["train"]
    train, labels = frame.iloc[idx], y[idx]
    _notebook_figure(plot_classes(y, dataset))
    _notebook_figure(plot_distributions(train, dataset))
    _notebook_figure(plot_distributions(train, dataset, labels))
    if dataset == "bank":
        _notebook_figure(plot_categories(train))
        _notebook_figure(plot_categories(train, labels))
        _notebook_figure(plot_bank_checks(train))
    else:
        _notebook_figure(plot_ctg_scatter(train, labels))
        print("Strong correlations in training (absolute correlation >= 0.8):")
        _notebook_display(correlated_pairs(train))
    _notebook_figure(plot_correlation(train))
    print("Tukey outlier counts in training: alerts, not automatic deletion.")
    _notebook_display(outlier_table(train))


def notebook_gradient_verification(bundles):
    """Verify every parameter of both real input dimensions and three architectures.

    Central finite differences use a small deterministic class-balanced
    subset of preprocessed training rows, not validation or test rows.
    """
    rows = []
    rng = np.random.default_rng(42)
    for dataset in DATASETS:
        task = TASKS[dataset]
        train = bundles[dataset]["prepared"]["train"]
        y = train["y"]
        idx = np.concatenate([rng.permutation(np.flatnonzero(y == c))[:3]
                              for c in range(len(CLASS_NAMES[dataset]))])
        x, target = train["X"][idx], y[idx]
        for arch in ARCHITECTURES:
            layers = architecture_layers(x.shape[1], arch, task)
            theta = init_params(layers, 42)
            result = gradient_check(theta, layers, x, target, task)
            _, gradient = loss_grad(theta, layers, x, target, task)
            blocks = unpack_params(gradient, layers)
            norms = [float(np.sqrt(np.sum(w*w) + np.sum(b*b))) for w, b in blocks]
            rows.append({"dataset": dataset, "architecture": arch, "layers": layers,
                         "first_layer_gradient_norm": norms[0],
                         "output_layer_gradient_norm": norms[-1],
                         "first_to_output_ratio": norms[0] / max(norms[-1], 1e-15),
                         **result})
    table = pd.DataFrame(rows)
    _notebook_display(table)
    print("Largest componentwise relative error:", table.max_relative_error.max())
    print("Largest absolute error:", table.max_absolute_error.max())
    if (table.max_absolute_error.max() >= 1e-7 or table.l2_relative_error.max() >= 1e-6
            or table.max_relative_error.max() >= 1e-2):
        raise RuntimeError("Gradient verification did not meet development tolerances")
    return table


def notebook_plan(config):
    """Display the common budget, exact counts, tuning grid and BFGS options."""
    plan = study_plan("bank", config["budget"])
    _notebook_display(pd.Series({phase: 2 * len(jobs) for phase, jobs in plan.items()},
                                name="Planned fits (both datasets)"))
    rates = pd.DataFrame(plan["tuning"])
    _notebook_display(rates.groupby("algorithm")["learning_rate"].unique())
    print("Seeds: 31–35 for tuning; 1–30 for final and weighted runs. Batch size: 32.")
    bfgs = next(job for job in plan["final"] if job["algorithm"] == "BFGS")
    _notebook_display(pd.Series({key: bfgs[key] for key in
                                ("alpha0", "rho", "c1", "max_backtracks", "grad_tol", "max_iter", "budget")},
                                name="BFGS configuration"))


def _notebook_progress(completed, total, job, record, resumed):
    """Limit notebook output while reporting checkpoint progress."""
    if completed == 1 or completed % 50 == 0 or completed == total or record["failed"]:
        status = "cached" if resumed else "failed" if record["failed"] else "saved"
        print(f'{job["dataset"]} {job["phase"]}: {completed}/{total} ({status})', flush=True)


def notebook_train(config, bundles):
    """Run/resume both complete training schedules; do not open test data."""
    for dataset in DATASETS:
        directory = config["results_dir"] / dataset
        if (directory / "frozen.json").exists():
            frozen, _, _ = load_frozen_study(bundles[dataset], directory, config["budget"])
            print(f"{dataset}: complete frozen study reused.")
        else:
            frozen = train_study(bundles[dataset], directory, config["budget"],
                                 config["workers"], _notebook_progress)
        _notebook_display(pd.DataFrame(frozen["selected"]))
        print(f'{dataset}: {len(frozen["tuning_checksums"])} tuning and '
              f'{len(frozen["training_checksums"])} final/weighted checkpoints.')
    print("Both studies are frozen; no test scores have been computed by this step.")


def notebook_tuning_tables(config, bundles):
    """Display every learning-rate candidate's actual aggregated validation score."""
    for dataset in DATASETS:
        frozen, tuned, _ = load_frozen_study(bundles[dataset],
                                              config["results_dir"] / dataset, config["budget"])
        selected, summary = select_learning_rates([item["record"] for item in tuned])
        summary["selected"] = [np.isclose(row.learning_rate, selected[row.architecture, row.algorithm],
                                          rtol=1e-12, atol=0)
                               for row in summary.itertuples()]
        # Preserve the table of all 36 candidates per dataset, including failures.
        with pd.option_context("display.max_rows", None, "display.max_columns", None):
            _notebook_display(summary)
        print(f"{dataset}: {len(tuned)} tuning records, "
              f'{sum(item["record"]["failed"] for item in tuned)} failures.')


def notebook_evaluate(config, bundles):
    """Evaluate only after both studies are frozen; reuse previous frozen scores."""
    for dataset in DATASETS:
        load_frozen_study(bundles[dataset], config["results_dir"] / dataset, config["budget"])
    results = {}
    for dataset in DATASETS:
        path = config["results_dir"] / dataset
        evaluate_study(bundles[dataset], path, config["budget"], decisions_fixed=True)
        results[dataset] = collect_study_outputs(bundles[dataset], path, config["budget"])
    print("The same frozen test results will be reused on subsequent executions.")
    return results


def notebook_results(result):
    """Show every required final performance table and figure from frozen data."""
    evaluation = result["evaluation"]
    dataset, runs = evaluation["dataset"], evaluation["runs"]
    print(f'{dataset.upper()} | maximum metric comparison difference = {evaluation["max_metric_difference"]:.3e}')
    _notebook_display(pd.DataFrame(evaluation["metric_verification"]))
    print("Test reference models:")
    _notebook_display(baseline_table(evaluation["baselines"]).T)
    print("Training/validation loss, median and IQR. Time figures use measured elapsed seconds.")
    for arch in ARCHITECTURES:
        _notebook_figure(plot_training(runs, arch))
        _notebook_figure(plot_training(runs, arch, axis="elapsed_seconds"))
    for decision in (["default", "tuned"] if dataset == "bank" else ["default"]):
        print(f"Test decision rule: {decision} (threshold selected only on validation for tuned Bank).")
        grid, details = summary_tables(runs, decision)
        with pd.option_context("display.max_rows", None, "display.max_columns", None):
            _notebook_display(grid)
            _notebook_display(details)
        _notebook_figure(plot_confusions(runs, decision))
        _notebook_figure(plot_boxes(runs, decision))
    if dataset == "bank":
        chosen = result["frozen"]["representatives"]
        key = {(r["architecture"], r["algorithm"], r["seed"]): r
               for r in runs if r["phase"] == "final" and not r["failed"]}
        scores = {f'{r["architecture"]} {r["algorithm"]}': key[
            (r["architecture"], r["algorithm"], r["seed"])]["scores"] for r in chosen}
        _notebook_display(pd.DataFrame(chosen))
        _notebook_figure(plot_curves(np.asarray(evaluation["test_y"]), scores))
    else:
        _notebook_figure(plot_class_metrics(runs))
    _notebook_display(imbalance_table(runs))
    _notebook_figure(plot_imbalance(runs))


def notebook_discussion(result):
    """Calculate evidence for the discussion without making new test-based decisions."""
    ev = result["evaluation"]
    all_runs = [r for r in ev["runs"] if r["phase"] == "final"]
    grouped = []
    majority = ev["baselines"]["majority"]["metrics"]["macro_f1"]
    logistic = ev["baselines"]["logistic"]["metrics"]["macro_f1"]
    print(f"Reference majority macro-F1={majority:.4f}; logistic macro-F1={logistic:.4f}.")
    for arch in ARCHITECTURES:
        for alg in ALGORITHMS:
            attempts = _group(all_runs, arch, alg)
            group = [r for r in attempts if not r["failed"]]
            if not group:
                grouped.append({"architecture": arch, "algorithm": alg,
                                "n": 0, "failed": len(attempts)})
                continue
            def values(r):
                """Extract selected-state and final-state gaps and minority collapse."""
                hist = r["history"]
                i = r["best_epoch"]
                cm = np.asarray(r["metrics"]["default"]["confusion_matrix"])
                f1 = hist.get("validation_macro_f1")
                return [r["metrics"]["default"]["macro_f1"],
                        r["metrics"]["default"]["accuracy"], r["seconds"],
                        hist["validation_loss"][i] - hist["train_loss"][i],
                        hist["validation_loss"][-1] - hist["train_loss"][-1],
                        r["best_cost"], int(np.argmax(f1) != i) if f1 is not None else np.nan,
                        int(np.count_nonzero(cm.sum(axis=0)) == 1)]
            mean = np.asarray([values(r) for r in group], dtype=float).mean(axis=0)
            grouped.append(dict(zip(
                ["architecture", "algorithm", "n", "failed", "parameters",
                 "test_macro_f1", "test_accuracy", "seconds",
                 "selected_val_train_gap", "last_val_train_gap", "best_cost",
                 "fraction_different_f1_epoch", "fraction_single_class_prediction",
                 "macro_f1_vs_majority", "macro_f1_vs_logistic"],
                [arch, alg, len(group), len(attempts)-len(group), group[0]["n_parameters"],
                 *mean, mean[0]-majority, mean[0]-logistic])))
    table = pd.DataFrame(grouped)
    _notebook_display(table)
    pivot = table.pivot(index="architecture", columns="algorithm", values="test_macro_f1")
    print("Descriptive macro-F1 change from Reference A to each alternative (not model selection):")
    _notebook_display(pivot.subtract(pivot.loc["A"], axis="columns"))
    print("A positive train–validation CE gap suggests possible overfitting. "
          "Macro-F1 and balanced accuracy weight minority classes more than accuracy. "
          "The same fixed split means the reported spread measures initialization, not split variability.")
    if ev["dataset"] == "ctg":
        print("CTG recording overlap can inflate validation and test performance; "
              "these results do not establish clinical generalization to new recordings.")
    else:
        print("Compare the default and validation-tuned Bank thresholds using the separate tables; "
              "a higher recall can increase the number of unproductive contacts. Duration was excluded.")


def _archive_parts(dataset, phase, records, chunk_chars=120000):
    """Encode all run records as checksummed, lossless chunks for notebook outputs."""
    encoded = encode_runs(records)
    parts = [encoded[i:i+chunk_chars] for i in range(0, len(encoded), chunk_chars)]
    sha = hashlib.sha256(encoded.encode("ascii")).hexdigest()
    return [{"ann_archive": 1, "dataset": dataset, "phase": phase,
             "encoding": "base64+gzip+json", "part": i+1, "parts": len(parts),
             "sha256": sha, "records": len(records), "data": part}
            for i, part in enumerate(parts)]


def notebook_archive(result):
    """Persist all tuning, unweighted and weighted records directly in cell outputs.

    application/json contains the complete encoded chunks, not a truncated
    dataframe or an external file reference. read_notebook_archive() verifies
    and reconstructs the original records from the saved notebook.
    """
    dataset = result["evaluation"]["dataset"]
    runs = result["evaluation"]["runs"]
    sets = {"tuning": result["tuning_runs"],
            "final": [r for r in runs if r["phase"] == "final"],
            "imbalance": [r for r in runs if r["phase"] == "imbalance"]}
    from IPython.display import display
    for phase, records in sets.items():
        chunks = _archive_parts(dataset, phase, records)
        print(f"{dataset} {phase}: {len(records)} complete run records; "
              f"{len(chunks)} lossless output chunks; SHA-256 {chunks[0]['sha256']}")
        for chunk in chunks:
            # Compact visible description with machine-readable full payload.
            display({"text/plain": f'{dataset} {phase}: archive chunk {chunk["part"]}/{chunk["parts"]}',
                     "application/json": chunk}, raw=True, metadata={"application/json": {"expanded": False}})


def read_notebook_archive(path, dataset, phase):
    """Recover every record for one dataset and phase from an executed notebook."""
    notebook = _read_json(path)
    chunks = []
    for cell in notebook["cells"]:
        for output in cell.get("outputs", []):
            value = output.get("data", {}).get("application/json")
            if (isinstance(value, dict) and value.get("ann_archive") == 1
                    and value.get("dataset") == dataset and value.get("phase") == phase):
                chunks.append(value)
    if not chunks:
        raise ValueError("No matching executed archive found")
    chunks.sort(key=lambda c: c["part"])
    first = chunks[0]
    if (len(chunks) != first["parts"] or [c["part"] for c in chunks] != list(range(1, len(chunks)+1))
            or any(c["parts"] != first["parts"] or c["sha256"] != first["sha256"]
                   or c["records"] != first["records"] for c in chunks)):
        raise ValueError("Incomplete, duplicate, or inconsistent archive chunks")
    encoded = "".join(c["data"] for c in chunks)
    if hashlib.sha256(encoded.encode("ascii")).hexdigest() != first["sha256"]:
        raise ValueError("Archive checksum mismatch")
    records = decode_runs(encoded)
    if len(records) != first["records"]:
        raise ValueError("Archive record count mismatch")
    return records


def notebook_runtime(config, results):
    """Report accumulated training/controller and evaluation time transparently."""
    rows = []
    for dataset, result in results.items():
        e = result["evaluation"]
        all_runs = result["tuning_runs"] + e["runs"]
        rows.append({"dataset": dataset, "attempted_fits": len(all_runs),
                     "sum_fit_seconds": sum(r["seconds"] for r in all_runs),
                     "recorded_training_wall_seconds": result["recorded_training_wall_seconds"],
                     "evaluation_seconds": e["evaluation_elapsed_seconds"]})
    table = pd.DataFrame(rows)
    _notebook_display(table)
    print("Recorded cumulative study wall time (training controllers + test evaluation; excludes earlier EDA):",
          table.recorded_training_wall_seconds.sum() + table.evaluation_seconds.sum(), "seconds")
    print("Current complete notebook invocation:", perf_counter() - config["started"], "seconds.")
