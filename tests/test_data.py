"""Verificações sobre os ficheiros oficiais e dados artificiais de fronteira."""

from hashlib import sha256
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from src import data as d


class PortableDataTests(unittest.TestCase):
    """Verifica partições e codificação sem depender dos ficheiros UCI."""

    def test_stratification(self):
        """As validações internas cobrem apenas o treino, uma vez por linha."""
        y = np.repeat([0, 1, 2], [113, 41, 22])
        parts = d.stratified_split(y)
        train = parts['train']
        np.testing.assert_array_equal(train, d.stratified_split(y, 42)['train'])
        np.testing.assert_array_equal(np.sort(np.concatenate(list(parts.values()))), np.arange(y.size))
        folds = d.stratified_folds(y, train)
        held = [f['validation'] for f in folds]
        np.testing.assert_array_equal(np.sort(np.concatenate(held)), np.sort(train))
        self.assertLessEqual(np.ptp([len(v) for v in held]), 1)
        for f in folds:
            np.testing.assert_array_equal(np.sort(np.r_[f['train'], f['validation']]), np.sort(train))
            counts = np.bincount(y[f['train']])
            np.testing.assert_allclose(d.class_weights(y[f['train']]) * counts, counts.sum() / 3)
        for invalid in [[], [0.5], [-1], [1, 1]]:
            with self.assertRaises(ValueError):
                d.stratified_folds(y, invalid)

    def test_invalid_positions(self):
        """Rejeita índices fracionários ou fora do conjunto e rótulos desalinhados."""
        frame = pd.DataFrame(index=range(5))
        y = np.arange(5) % 2
        for invalid in [[-1], [1.5], [5], [False], [0]]:
            with self.assertRaises(ValueError):
                d.prepare_split(frame, y, {'train': [0, 1], 'validation': invalid}, 'bank')
        parts = {'train': [0, 1], 'validation': [2], 'test': [3, 4]}
        with self.assertRaises(ValueError):
            d.prepare_split(frame, np.eye(2)[y], parts, 'bank')
        with self.assertRaises(ValueError):
            d.prepare_test(frame.iloc[:-1], y, parts, {}, decisions_fixed=True)

    def test_fold_preparation(self):
        """As categorias e médias da validação não entram no ajuste."""
        train = pd.DataFrame({key: levels.split()[0] for key, levels in d.BANK_LEVELS.items()},
                             index=[10, 20, 30])
        train = train.assign(age=[20, 30, 40], balance=[-90, 0, 50], day=1, campaign=1,
                             pdays=-1, previous=0, duration=5)
        val = train.iloc[:1].assign(age=80, job='new', duration=500)
        state = d.fit_preprocessor(train, 'bank')
        fit, held = d.prepare_fold(train, val, dataset='bank')
        np.testing.assert_array_equal(held, d.transform(val.drop(columns='duration'), state))
        self.assertAlmostEqual(fit[:, 0].mean(), 0)
        self.assertAlmostEqual(held[0, 0], 50 / np.std([20, 30, 40]))
        self.assertEqual(held[0, state['names'].index('job=admin.')], 0)
        self.assertEqual(held[0, state['names'].index('never_contacted')], 1)
        self.assertTrue(np.isfinite(held).all())


@unittest.skipUnless(Path('data/bank.csv').is_file() and Path('data/CTG.xls').is_file(),
                     'Requires both UCI datasets in data/')
class DataTests(unittest.TestCase):
    """Testa dimensões, domínios, divisões, fugas e transformações."""

    @classmethod
    def setUpClass(cls):
        """Lê uma vez, sem tocar nos exemplos do professor."""
        cls.bank = d.load_bank()
        x, y, cls.ids = d.load_ctg(return_ids=True)
        cls.ctg = (x, y)

    def test_sources(self):
        """Confere assinaturas, tipos e classes."""
        for path, digest in [
            ('bank.csv', 'dc8d576e9bda0f41ee891251bd84bab9a39ce576cba715aac08adc2374a01fde'),
            ('CTG.xls', 'd6aa62e82625e59f9d5b05bc8fc52af9ea67bdf2a23f1faca8511d5618fcb421')]:
            self.assertEqual(sha256(Path('data', path).read_bytes()).hexdigest(), digest)
        for name, (x, y), shape, counts, duplicates in [
                ('bank', self.bank, (4521, 16), [4000, 521], 0),
                ('ctg', self.ctg, (2126, 21), [1655, 295, 176], 12)]:
            info = d.inspect_data(x, y, name)
            self.assertEqual(x.shape, shape)
            np.testing.assert_array_equal(info['classes'], counts)
            self.assertEqual(info['variables'][['invalid', 'missing']].sum().sum(), 0)
            self.assertEqual(info['duplicate_rows'], duplicates)
        info = d.inspect_data(*self.bank, 'bank')
        self.assertEqual(info['never_contacted'], 3705)
        self.assertEqual(set(self.bank[0].day), set(range(1, 32)))
        self.assertEqual(info['variables'].loc['education', 'unknown'], 187)
        self.assertEqual(info['negative_balance'], 366)

    def test_ctg_columns(self):
        """Compara as 21 variáveis, inclusive as seis taxas por segundo, com Raw Data."""
        sheets = pd.read_excel('data/CTG.xls', sheet_name=None, engine='xlrd')
        self.assertEqual(set(sheets), {'Description', 'Data', 'Raw Data'})
        raw = sheets['Raw Data'].dropna(subset=['NSP'])
        x, y = self.ctg
        self.assertEqual(list(x), d.CTG_FEATURES)
        self.assertNotIn('CLASS', x)
        for col in x:
            expected = raw[col]
            if col in ['AC', 'FM', 'UC', 'DL', 'DS', 'DP']:
                expected = expected / (raw.e - raw.b)
            np.testing.assert_allclose(x[col], expected, atol=1e-14)
        np.testing.assert_array_equal(y, raw.NSP - 1)
        self.assertEqual(self.ids.FileName.nunique(), 352)
        self.assertEqual(self.ids.SegFile.nunique(), len(x))
        self.assertEqual(self.ids.groupby('FileName').Date.nunique().max(), 1)
        overlap = d.recording_overlap(self.ids, d.stratified_split(y))
        self.assertEqual(list(overlap.recordings), [169, 160, 101])
        self.assertEqual(list(overlap.rows_right), [305, 305, 218])
        self.assertEqual(list(overlap.overlap_right), [300, 300, 175])

    def test_partition(self):
        """Confirma disjunção, cobertura, estratificação e repetibilidade."""
        for _, y in [self.bank, self.ctg]:
            p = d.stratified_split(y)
            for name, indices in d.stratified_split(y, 42).items():
                np.testing.assert_array_equal(p[name], indices)
            self.assertFalse(np.array_equal(p['train'], d.stratified_split(y, 43)['train']))
            np.testing.assert_array_equal(np.sort(np.concatenate(list(p.values()))), np.arange(len(y)))
            counts = d.split_counts(y, p).to_numpy()[:, :-1]
            self.assertLessEqual(np.max(abs(counts - np.outer([.70, .15, .15], np.bincount(y)))), 1)
            for k in [3, 5]:
                folds = d.stratified_folds(y, p['train'], k)
                val = np.concatenate([f['validation'] for f in folds])
                np.testing.assert_array_equal(np.sort(val), np.sort(p['train']))
                for fold, other in zip(folds, d.stratified_folds(y, p['train'], k)):
                    np.testing.assert_array_equal(fold['validation'], other['validation'])
                    both = np.r_[fold['validation'], fold['train']]
                    np.testing.assert_array_equal(np.sort(both), np.sort(p['train']))
                    n = np.bincount(y[fold['validation']])
                    self.assertLess(abs(n - np.bincount(y[p['train']]) / k).max(), 1)
        with self.assertRaises(ValueError):
            d.stratified_folds([0, 1], [0, 1])
        with self.assertRaises(ValueError):
            d.prepare_split(*self.bank, {'train': [0, 1], 'validation': [1]}, 'bank')

    def test_preprocessing(self):
        """Verifica cada ajuste, as formas X/y/Y e os pesos em cada fold."""
        for name, (x, y), width in [('bank', self.bank, 51), ('ctg', self.ctg, 21)]:
            p = d.stratified_split(y)
            for part in [p] + d.stratified_folds(y, p['train']):
                prep = d.prepare_split(x, y, part, name)
                self.assertNotIn('test', prep)
                self.assertNotIn('duration', prep['state']['names'])
                for subset in ['train', 'validation']:
                    a = prep[subset]
                    self.assertEqual(a['X'].shape, (len(part[subset]), width))
                    self.assertEqual(a['X'].dtype, np.float64)
                    self.assertTrue(np.isfinite(a['X']).all())
                    self.assertEqual(a['Y'].shape, (len(a['y']), 1 if name == 'bank' else 3))
                    labels = a['Y'].ravel() if name == 'bank' else a['Y'].argmax(axis=1)
                    np.testing.assert_array_equal(labels, a['y'])
                train = prep['train']
                means = train['X'][:, :6 if name == 'bank' else 21].mean(axis=0)
                np.testing.assert_allclose(means, 0, atol=1e-12)
                counts = np.bincount(train['y'])
                np.testing.assert_allclose(prep['weights'] * counts, counts.sum() / len(counts))
                col = 'age' if name == 'bank' else 'LB'
                self.assertAlmostEqual(prep['state']['mean'][col], x.iloc[part['train']][col].mean())

    def test_edge_cases(self):
        """Valida proteção contra categorias novas, outliers, omissões e variância nula."""
        x, y = self.bank
        train = x.head(10).assign(age=30, job='unknown', pdays=-1)
        state = d.fit_preprocessor(train, 'bank')
        val = train.iloc[:3].copy()
        val['job'] = ['unseen', 'unknown', None]
        val['balance'] = [-200, np.nan, 9000000]
        val['day'] = [32, 1, 0]
        self.assertEqual(d.inspect_data(val, y[:3], 'bank')['variables'].loc['day', 'invalid'], 2)
        a = d.transform(val, state)
        self.assertTrue(np.isfinite(a).all())
        np.testing.assert_array_equal(a[:, state['names'].index('job=unknown')], [0, 1, 1])
        np.testing.assert_array_equal(a[:, state['names'].index('never_contacted')], 1)
        self.assertEqual(state['scale']['age'], 1)
        self.assertEqual(state['medians']['pdays'], 0)
        np.testing.assert_array_equal(d.transform(val.drop(columns='duration'), state), a)
        np.testing.assert_array_equal(d.transform(val.iloc[:1], state), a[:1])
        self.assertEqual(state['levels']['job'], ['unknown'])
        ctg, _ = self.ctg
        bad = ctg.head(1).assign(CLASS=7, LB=-1, ASTV=101, Tendency=3, Max=np.inf)
        self.assertTrue(np.isfinite(d.transform(bad, d.fit_preprocessor(ctg.head(10), 'ctg'))).all())
        with self.assertRaises(ValueError):
            d.class_weights([0, 0, 2])
