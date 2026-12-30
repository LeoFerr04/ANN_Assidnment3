"""Modelos de referência e verificação independente das métricas."""

from time import perf_counter

import numpy as np
import pandas as pd

from .metrics import evaluate, select_threshold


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
