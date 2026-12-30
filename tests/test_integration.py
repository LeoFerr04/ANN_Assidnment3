"""Integração da preparação dos dados, rede, otimizadores e métricas."""

import ast
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from src import data as d, metrics as m, baselines as b, network, optimizers


class IntegrationTests(unittest.TestCase):
    """Exercita a fusão futura e a abertura deliberada de um teste artificial."""

    def test_library_structure(self):
        """Verifica docstrings, imports, ausência de efeitos no topo e fusão em memória."""
        namespace = {}
        names = set()
        for module in ['data', 'metrics', 'baselines', 'visualization']:
            source = Path('src', module + '.py').read_text(encoding='utf-8')
            tree = ast.parse(source)
            for node in tree.body[1:]:
                self.assertIsInstance(node, (ast.Import, ast.ImportFrom, ast.Assign, ast.FunctionDef))
                if isinstance(node, ast.FunctionDef):
                    self.assertTrue(ast.get_docstring(node))
                    self.assertNotIn(node.name, names)
                    names.add(node.name)
            for prohibited in ['.boxplot(', '.bxp(', 'import scipy', 'import torch', 'import tensorflow']:
                self.assertNotIn(prohibited, source)
            if module != 'baselines':
                self.assertNotIn('sklearn', source)
            tree.body = [node for node in tree.body if not (isinstance(node, ast.ImportFrom) and node.level)]
            exec(compile(tree, module, 'exec'), namespace)
        self.assertEqual(namespace['evaluate']([0, 1], [.25, .75])['macro_f1'], 1)
        self.assertEqual(len(namespace['study_plan']('bank')['final']), 270)

    def test_optimizer_histories(self):
        """Exercita os três otimizadores com dados artificiais e um orçamento curto."""
        rng = np.random.default_rng(42)
        x = rng.normal(size=(60, 4))
        for dataset, task, k in [('bank', 'binary', 2), ('ctg', 'multiclass', 3)]:
            y = np.arange(len(x)) % k
            layers = network.architecture_layers(4, 'A', task)
            rates = {(arch, alg): lr for arch in 'ABC' for alg, lr in [('GD', 1e-4), ('Adam', 1e-5)]}
            plan = d.study_plan(dataset, budget=3, selected=rates)
            trainers = {'GD': optimizers.train_gradient_descent, 'Adam': optimizers.train_adam,
                        'BFGS': optimizers.train_bfgs}
            for job in plan['final'] + plan['imbalance']:
                if job['architecture'] != 'A' or job['seed'] != 1:
                    continue
                weights = d.class_weights(y[:42]) if job['weighted'] else None
                theta0 = network.init_params(layers, job['seed'])
                theta, h = trainers[job['algorithm']](
                    theta0, layers, x[:42], y[:42], x[42:], y[42:], task,
                    {**job, 'class_weights': weights})
                probs = network.predict_proba(theta, layers, x[42:], task)
                record = m.validation_record(job, h, h['elapsed_time'], h['n_evals'],
                                             y[42:], probs, weights)
                self.assertFalse(record['failed'])
                self.assertEqual(record['validation_ce'], h['best_val_loss'])
                self.assertEqual(record['best_cost'], h['best_epoch_equivalent'])
                self.assertLessEqual(h['n_evals'], job['budget'])
                self.assertAlmostEqual(record['validation_ce'], network.loss(
                    theta, layers, x[42:], y[42:], task))
                self.assertAlmostEqual(record['validation_macro_f1'], m.evaluate(y[42:], probs)['macro_f1'])

    def test_saved_notebook(self):
        """Confirma a presença dos outputs de validação e das figuras da exploração."""
        path = Path('notebooks/bank_marketing.ipynb')
        cells = json.loads(path.read_text(encoding='utf-8'))['cells']
        code = [cell for cell in cells if cell['cell_type'] == 'code']
        self.assertTrue(all(cell['execution_count'] is not None for cell in code))
        outputs = [out for cell in code for out in cell['outputs']]
        self.assertFalse(any(out['output_type'] == 'error' for out in outputs))
        self.assertGreaterEqual(sum('image/png' in out.get('data', {}) for out in outputs), 8)

    def test_artificial_holdout(self):
        """O teste artificial não faz uso de nenhuma das observações UCI."""
        rng = np.random.default_rng(42)
        y = np.tile([0, 1, 2], 20)
        frame = pd.DataFrame(rng.random((len(y), 21)), columns=d.CTG_FEATURES)
        frame['Tendency'] = 0
        parts = d.stratified_split(y)
        prep = d.prepare_split(frame, y, parts, 'ctg')
        models = b.fit_baselines(prep)
        with self.assertRaises(ValueError):
            d.prepare_test(frame, y, parts, prep['state'])
        artificial = d.prepare_test(frame, y, parts, prep['state'], decisions_fixed=True)
        results = b.evaluate_baselines(models, artificial)
        self.assertEqual(results['logistic']['metrics']['support'].sum(), len(parts['test']))

    def test_record_and_cost(self):
        """Conta trabalho extra, valida a melhor época e rejeita reavaliações."""
        cost = m.epoch_equivalents([0, 100, 100], 100, [0, 2, 1])
        np.testing.assert_array_equal(cost, [0, 3, 5])
        np.testing.assert_allclose(m.epoch_equivalents([32, 32, 6], 70)[-1], 1)
        job = d.study_plan('bank')['final'][60]
        self.assertEqual(job['algorithm'], 'BFGS')
        h = {'epoch_equivalents': cost, 'validation_loss': [.9, .4, .6],
             'train_loss': [.9, .3, .2], 'validation_macro_f1': [.4, .8, .7]}
        record = m.validation_record(job, h, 1., 5, [0, 1], [.1, .4])
        self.assertEqual(record['best_epoch'], 1)
        self.assertEqual(record['threshold'], .4)
        scores = [0.2, 0.4]
        z = np.log(scores) - np.log1p(-np.array(scores))
        m.score_frozen_run(record, [0, 1], scores, z, decisions_fixed=True)
        self.assertEqual(record['metrics']['tuned']['accuracy'], 1)
        self.assertEqual(record['metrics']['default']['accuracy'], .5)
        with self.assertRaises(ValueError):
            m.score_frozen_run(record, [0, 1], scores, z, decisions_fixed=True)
        recovered = d.decode_runs(d.encode_runs([record]))[0]
        self.assertEqual(recovered['history']['epoch_equivalents'], [0, 3, 5])
        self.assertEqual(recovered['metrics']['tuned']['confusion_matrix'], [[1, 0], [0, 1]])

    def test_weighted_fold_selection(self):
        """A média ponderada por tamanho distingue duas taxas quase empatadas."""
        jobs = d.study_plan('ctg')['tuning']
        for job in jobs:
            first = job['fold'] == 0
            job.update(failed=False, n_validation=11 if first else 10, validation_ce=.205)
            if np.isclose(job['learning_rate'], .0001):
                job['validation_ce'] = float(first)
        selected, _ = d.select_learning_rates(jobs)
        self.assertGreater(selected['A', 'GD'], .0001)

    def test_failure_policy(self):
        """Uma taxa com a maioria das repetições falhadas não deve vencer."""
        jobs = d.study_plan('bank')['tuning']
        for job in jobs:
            job['failed'] = job['learning_rate'] < .00011 and job['seed'] < 34
            job['validation_ce'] = np.inf if job['failed'] else job['learning_rate']
            if not job['failed']:
                job['n_validation'] = 100
        selected, _ = d.select_learning_rates(d.decode_runs(d.encode_runs(jobs)))
        self.assertGreater(selected['A', 'GD'], .00011)
        self.assertGreater(selected['A', 'Adam'], .00011)
