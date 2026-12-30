"""Leitura, auditoria, partições e preparação dos dados do Assignment 3."""

from itertools import combinations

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
    if set(frame) != set(BANK_NUMERIC + list(BANK_LEVELS) + ['y']):
        raise ValueError('Unexpected bank.csv columns')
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
    if (len(frame) != 2126 or len(raw) != len(frame)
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
    """Conta gravações partilhadas e segmentos afetados em cada par de subconjuntos."""
    groups = ids['FileName'].str.strip().str.lower()
    rows = []
    for left, right in combinations(parts, 2):
        a, b = groups.iloc[parts[left]], groups.iloc[parts[right]]
        shared = set(a).intersection(b)
        rows.append([left, right, len(shared), a.isin(shared).sum(), b.isin(shared).sum()])
    return pd.DataFrame(rows, columns=['left', 'right', 'recordings', 'rows_left', 'rows_right'])
