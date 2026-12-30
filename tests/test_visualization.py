"""Os históricos deste ficheiro são artificiais e só existem em memória."""

from pathlib import Path
import unittest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src import data as d, visualization as v, metrics as m


def fake_runs(dataset):
    """Simula exclusivamente a interface, sem qualquer treino ou leitura de dados reais."""
    rng = np.random.default_rng(42)
    plan = d.study_plan(dataset)
    k = len(d.CLASS_NAMES[dataset])
    y = np.tile(np.arange(k), 7)
    runs = []
    for job in plan['final'] + plan['imbalance']:
        if job['algorithm'] != 'BFGS':
            job['learning_rate'] = .001
        n = 6 + job['seed'] % 5
        costs = np.arange(n) * (3 if job['algorithm'] == 'BFGS' else 1)
        h = {'epoch_equivalents': costs, 'elapsed_seconds': costs * .1,
             'train_loss': np.linspace(.8, .2, n), 'validation_loss': np.linspace(.8, .3, n),
             'validation_macro_f1': rng.random(n)}
        z = rng.normal(size=(len(y), k))
        p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        if k == 2:
            z, p = z[:, 1] - z[:, 0], p[:, 1]
        run = m.validation_record(job, h, costs[-1] * .1, costs[-1], y, p,
                                  np.ones(k) if job['weighted'] else None)
        m.score_frozen_run(run, y, p, z, decisions_fixed=True)
        runs.append(run)
    return runs, y


class PlotTests(unittest.TestCase):
    """Testa todas as figuras e tabelas de forma não interativa."""

    def draw(self, fig):
        """Força o desenho e liberta a memória."""
        fig.canvas.draw()
        self.assertTrue(fig.axes)
        plt.close(fig)

    @unittest.skipUnless(Path('data/bank.csv').is_file() and Path('data/CTG.xls').is_file(),
                         'Requires both UCI datasets in data/')
    def test_exploratory(self):
        """Desenha histogramas por classe, dispersão, correlação e categorias."""
        for name, (x, y) in [('ctg', d.load_ctg()), ('bank', d.load_bank())]:
            self.draw(v.plot_classes(y, name))
            self.draw(v.plot_distributions(x, name))
            self.draw(v.plot_distributions(x, name, y))
            self.draw(v.plot_correlation(x))
            if name == 'bank':
                self.draw(v.plot_categories(x))
                self.draw(v.plot_categories(x, y))
                self.draw(v.plot_bank_checks(x))
                self.assertEqual(v.outlier_table(x).loc['balance', 'count'], 506)
            else:
                self.draw(v.plot_ctg_scatter(x, y))
                self.assertEqual(len(v.correlated_pairs(x)), 4)

    def test_artificial_results(self):
        """Exercita as nove combinações e os pares de 30 sementes com dados artificiais."""
        for name in ['bank', 'ctg']:
            runs, y = fake_runs(name)
            grid, details = v.summary_tables(runs)
            self.assertEqual(grid.shape, (3, 3))
            self.assertTrue((details.n == 30).all())
            self.assertEqual(v.imbalance_table(runs).shape[0], 12 if name == 'bank' else 6)
            np.testing.assert_allclose(v.mean_confusion(runs[:30]).sum(axis=1), 1)
            for arch in 'ABC':
                self.draw(v.plot_training(runs, arch))
            self.draw(v.plot_training(runs, 'A', 'elapsed_seconds'))
            self.draw(v.plot_confusions(runs))
            self.draw(v.plot_boxes(runs))
            self.draw(v.plot_imbalance(runs))
            self.draw(v.plot_class_metrics(runs))
            if name == 'bank':
                self.assertEqual(v.summary_tables(runs, 'tuned')[0].shape, (3, 3))
                chosen = v.representative_runs(runs)
                self.assertEqual(len(chosen), 3)
                self.draw(v.plot_curves(y, {r['architecture']: r['scores'] for r in chosen}))
            runs[0]['failed'] = True
            self.assertEqual(v.summary_tables(runs)[1].failed.sum(), 1)
            self.assertEqual(d.decode_runs(d.encode_runs(runs[:1]))[0]['history']['train_loss'][0], .8)

    def test_manual_statistics(self):
        """Confere quartis, whiskers, alinhamento causal e média após normalização."""
        s = v.box_statistics([0, 1, 2, 3, 99])
        self.assertEqual([s[k] for k in ['q1', 'median', 'q3', 'iqr', 'low', 'high']], [1, 2, 3, 2, 0, 3])
        np.testing.assert_array_equal(s['outliers'], [99])
        sample = [{'failed': False, 'history': {'epoch_equivalents': t, 'train_loss': loss}}
                  for t, loss in [([0, 3], [1, .2]), ([0, 1, 2], [.8, .6, .4])]]
        q = v.history_quantiles(sample, 'train_loss')
        np.testing.assert_allclose(q['median'], [.9, .8, .7, .2])
        np.testing.assert_array_equal(q['n'], [2, 2, 2, 1])
        matrices = [{'failed': False, 'metrics': {'default': {'confusion_matrix': matrix}}}
                    for matrix in [[[3, 0], [1, 1]], [[0, 1], [1, 3]]]]
        np.testing.assert_allclose(v.mean_confusion(matrices), [[.5, .5], [.375, .625]])

    def test_protocol(self):
        """Confere emparelhamento, seleção, falhas e proteção da avaliação final."""
        for name in ['bank', 'ctg']:
            plan = d.study_plan(name)
            self.assertEqual([len(group) for group in plan.values()], [900, 270, 90])
            jobs = [{**job, 'validation_ce': job['learning_rate'], 'failed': False}
                    for job in plan['tuning']]
            chosen, summary = d.select_learning_rates(jobs)
            self.assertEqual(len(summary), 36)
            self.assertEqual(len(chosen), 6)
            self.assertAlmostEqual(chosen['A', 'GD'], .0001)
            self.assertAlmostEqual(chosen['B', 'Adam'], .00001)
            with self.assertRaises(ValueError):
                d.select_learning_rates(jobs[:-1])
            plan = d.study_plan(name, selected=chosen)
            for group in ['final', 'imbalance']:
                self.assertEqual({job['seed'] for job in plan[group]}, set(range(1, 31)))
                self.assertEqual({job['budget'] for job in plan[group]}, {500})
                self.assertTrue(all(job['weighted'] == (group == 'imbalance') for job in plan[group]))
            failed = m.validation_record(plan['final'][0], {}, .1, 1, failure='synthetic', diverged=True)
            self.assertIsNone(d.decode_runs(d.encode_runs([failed]))[0]['validation_ce'])
            with self.assertRaises(ValueError):
                m.score_frozen_run(failed, None, None, None, decisions_fixed=True)
            with self.assertRaises(ValueError):
                m.score_frozen_run({}, None, None, None)
