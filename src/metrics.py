"""Métricas para classificação de rótulo único, implementadas apenas com NumPy."""

import numpy as np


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
