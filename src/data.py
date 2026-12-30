"""Leitura, auditoria, partições e preparação dos dados do Assignment 3."""

from itertools import combinations, product

import numpy as np
import pandas as pd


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
