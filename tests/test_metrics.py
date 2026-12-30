"""Verificação externa das métricas com dados sintéticos e validação real."""

from pathlib import Path
import unittest
import numpy as np
from sklearn import metrics as sk

from src import metrics as m, baselines as b, data as d


def synthetic_samples():
    """Cria casos artificiais de teste determinísticos, incluindo empates e extremos."""
    rng = np.random.default_rng(42)
    binary = rng.integers(0, 2, 300)
    scores = rng.integers(0, 11, 300) / 10
    labels = rng.integers(0, 3, 300)
    p = rng.random((300, 3))
    return [(binary, scores), (labels, p / p.sum(axis=1, keepdims=True))]


class MetricTests(unittest.TestCase):
    """Testa definições, extremos e equivalência com o scikit-learn."""

    def test_synthetic(self):
        """Compara todos os elementos, incluindo médias e matrizes."""
        for y, p in synthetic_samples():
            verification = b.verify_metrics(y, p)
            self.assertTrue((verification.absolute_difference < 1e-12).all())
            result = m.evaluate(y, p)
            self.assertEqual(result['micro_f1'], result['accuracy'])
            self.assertAlmostEqual(result['weighted_recall'], result['accuracy'])
            if p.ndim == 1:
                p = np.clip(p, .001, .999)
                z = np.log(p) - np.log1p(-p)
            else:
                z = np.log(p)
            self.assertAlmostEqual(m.evaluate(y, p)['cross_entropy'],
                                   m.logit_cross_entropy(y, z), delta=1e-12)

    def test_curves(self):
        """Compara todos os pontos das curvas, sem descartar limiares intermédios."""
        y, p = synthetic_samples()[0]
        for own, ref in [(m.roc_curve(y, p), sk.roc_curve(y, p, drop_intermediate=False)),
                         (m.precision_recall_curve(y, p), sk.precision_recall_curve(y, p))]:
            for a, b_ref in zip(own, ref):
                np.testing.assert_allclose(a, b_ref, atol=1e-14)
        self.assertAlmostEqual(m.roc_auc([0, 1], [.2, .2]), .5)
        self.assertAlmostEqual(m.average_precision([0, 1], [.2, .2]), .5)
        # Dois máximos de F1 = 2/3 em 0.9 e 0.1.
        self.assertEqual(m.select_threshold([1, 0, 0, 1], [.9, .8, .7, .1]), .9)
        threshold = m.select_threshold(y, p)
        best = max(sk.f1_score(y, p >= t) for t in np.unique(p))
        self.assertAlmostEqual(best, sk.f1_score(y, p >= threshold))

    def test_boundaries(self):
        """Verifica ausências, divisões por zero, probabilidades e logits extremos."""
        scores = m.classification_metrics([0, 1, 1], [0, 0, 0], 3)
        np.testing.assert_array_equal(scores['support'], [1, 2, 0])
        np.testing.assert_array_equal(scores['recall'], [1, 0, 0])
        self.assertAlmostEqual(scores['balanced_accuracy'], .5)
        self.assertAlmostEqual(scores['macro_recall'], 1/3)
        self.assertTrue(np.isnan(m.roc_auc([0, 0], [.2, .1])))
        self.assertEqual(m.average_precision([0, 0], [.2, .1]), 0)
        self.assertEqual(m.select_threshold([0, 0], [.7, .9]), .5)
        self.assertAlmostEqual(m.binary_cross_entropy([0, 1], [1, 0]), -np.log(np.finfo(float).eps))
        self.assertAlmostEqual(m.logit_cross_entropy([0, 1], [1000, -1000]), 1000)
        self.assertAlmostEqual(m.logit_cross_entropy([1], [[1000, -1000, 0]]), 2000)
        self.assertEqual(m.evaluate([0, 1], [[1, 0], [0, 1]])['accuracy'], 1)
        for bad in [[np.nan], [1.01], [[.2, .3, .4]], [.1, .1]]:
            with self.assertRaises(ValueError):
                m.evaluate([0], bad)
        with self.assertRaises(ValueError):
            m.confusion_matrix([0, 1], [0, 2], 2)

    @unittest.skipUnless(Path('data/bank.csv').is_file() and Path('data/CTG.xls').is_file(),
                         'Requires both UCI datasets in data/')
    def test_reference_models(self):
        """Ajusta os dois modelos em cada dataset e verifica apenas a validação."""
        for name, (x, y) in [('bank', d.load_bank()), ('ctg', d.load_ctg())]:
            prep = d.prepare_split(x, y, d.stratified_split(y), name)
            val = prep['validation']
            models = b.fit_baselines(prep)
            results = b.evaluate_baselines(models, val)
            self.assertEqual(models['majority'], 0)
            self.assertEqual(b.baseline_table(results).shape[0], 3 if name == 'bank' else 2)
            self.assertEqual(results['majority']['metrics']['recall'][1], 0)
            for result in results.values():
                scores = result['metrics']
                verification = b.verify_metrics(val['y'], result['probabilities'], scores.get('threshold', .5))
                self.assertTrue((verification.absolute_difference < 1e-12).all())
            if name == 'bank':
                self.assertGreaterEqual(results['logistic_tuned']['metrics']['f1'][1],
                                        results['logistic']['metrics']['f1'][1])
