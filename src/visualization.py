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
    axes[1].set(ylim=(0, len(frame) * 1.1), title='pdays', ylabel='Clients / records')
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
