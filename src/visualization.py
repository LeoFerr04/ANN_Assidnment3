"""Gráficos e tabelas de exploração e comparação de classificadores."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from .data import BANK_LEVELS, BANK_NUMERIC, CLASS_NAMES, CTG_FEATURES
from .metrics import precision_recall_curve, roc_curve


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
