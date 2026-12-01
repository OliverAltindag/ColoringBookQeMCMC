import contextlib
import io
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from qemcmc_annealing import anneal, cli, coloring, geometry, model, proposals


def config(sweeps=1):
    return {'seed': 1234, 'quantum_schedule': dict(gamma_min=.25, gamma_max=.6,
            gamma_grid_size=2, r_min=2, r_max=2, delta_t=.8), 'beta_max': 5.,
            'temperatures': 2, 'sweeps_per_temperature': sweeps}


def fake_round(problem, groups, state, schedule, rng, best, best_state):
    blocks = [block for group in groups for block in group]
    assert sorted(np.concatenate(blocks).tolist()) == list(range(problem.n))
    return state, dict(proposed=len(blocks), self_proposals=len(blocks), accepted=0,
                       rejected=0, accepted_spin_changes=0), best, best_state


class GeometryTests(unittest.TestCase):
    def test_all_shapes_cover_and_color_periodic_lattice(self):
        for L in (4, 6, 8):
            edges = geometry.physical_edges(L)
            self.assertEqual(len({tuple(edge) for edge in edges}), 3 * L**3)
            for shape in geometry.shapes_for(L, 18):
                for offset in ((0, 0, 0), (1, 2, 3), (L-1, L-1, L-1)):
                    groups = geometry.make_partition(L, shape, offset, edges)
                    self.assertEqual(sum(map(len, groups)), L**3 // math.prod(shape))

    def test_effective_energy_matches_global_energy_difference(self):
        edges, _, J = geometry.disorder(4, 23, 0)
        problem = model.IsingProblem(J, np.zeros(64), .7)
        state = np.random.default_rng(5).choice([-1, 1], 64)
        block = geometry.make_partition(4, (1, 2, 2), (3, 1, 0), edges)[0][0]
        effective = model.effective_block_problem(problem, block, state)
        changed = state.copy()
        changed[block] *= -1
        local = lambda s: s @ effective.J_eff @ s + s @ effective.h_eff
        self.assertAlmostEqual(problem.energy(changed) - problem.energy(state),
                               local(changed[block]) - local(state[block]), places=11)

    def test_every_partition_uses_dsatur_including_single_block(self):
        edges = geometry.physical_edges(4)
        with patch.object(geometry, 'dsatur_color', wraps=coloring.dsatur_color) as solver:
            groups = geometry.make_partition(4, (4, 4, 4), (0, 0, 0), edges)
            self.assertEqual(solver.call_count, 1)
            self.assertEqual(solver.call_args.args[0], [set()])
            self.assertEqual(len(groups), 1)
            geometry.make_partition(4, (2, 2, 2), (1, 2, 3), edges)
            self.assertEqual(solver.call_count, 2)


class ColoringTests(unittest.TestCase):
    def test_matches_independent_dsatur_selection_on_varied_graphs(self):
        rng = np.random.default_rng(923)
        for size in (0, 1, 2, 8, 25, 64):
            for _ in range(8):
                adjacency = [set() for _ in range(size)]
                for a in range(size):
                    for b in range(a + 1, size):
                        if rng.random() < .2:
                            adjacency[a].add(b)
                            adjacency[b].add(a)
                expected = [-1] * size
                for _ in range(size):
                    candidates = [v for v in range(size) if expected[v] < 0]
                    def priority(v):
                        used = {expected[n] for n in adjacency[v] if expected[n] >= 0}
                        return len(used), len(adjacency[v]), -v
                    v = max(candidates, key=priority)
                    used = {expected[n] for n in adjacency[v] if expected[n] >= 0}
                    color = 0
                    while color in used:
                        color += 1
                    expected[v] = color
                self.assertEqual(coloring.dsatur_color(adjacency), expected)
                self.assertTrue(all(expected[a] != expected[b]
                                    for a in range(size) for b in adjacency[a]))


class BudgetTests(unittest.TestCase):
    def test_full_rounds_consume_budget_for_fixed_shapes(self):
        for L in (4, 6, 8):
            edges, couplings, J = geometry.disorder(L, 1234, 0)
            for shape in geometry.shapes_for(L, 18):
                with patch.object(anneal, 'update_round', side_effect=fake_round), contextlib.redirect_stdout(io.StringIO()):
                    result = anneal.attempt(L, 0, 0, config(), edges, couplings, J, (shape,))
                for sweep in result['sweep_work']:
                    self.assertEqual(sweep['full_rounds'], math.prod(shape))
                    self.assertEqual(sweep['actual_quantum_proposals'], L**3)
                    self.assertEqual(sweep['unused_proposals'], 0)

    def test_nonfitting_round_stops_without_redraw(self):
        L = 4
        edges, couplings, J = geometry.disorder(L, 1234, 0)

        class ShapeRng:
            def __init__(self):
                self.values = iter([0, 1, 1, 0, 1, 1])
            def integers(self, high):
                return next(self.values)

        shape_rng = ShapeRng()
        real_rng = anneal.rng_for
        def rng_for(seed, *keys):
            return shape_rng if keys[0] == 5000 else real_rng(seed, *keys)

        with patch.object(anneal, 'rng_for', side_effect=rng_for), patch.object(anneal, 'update_round', side_effect=fake_round), contextlib.redirect_stdout(io.StringIO()):
            result = anneal.attempt(L, 0, 0, config(2), edges, couplings, J, ((2, 2, 2), (1, 1, 1)))
        self.assertEqual([s['actual_quantum_proposals'] for s in result['sweep_work']], [8, 64, 8, 64])
        self.assertEqual([s['unused_proposals'] for s in result['sweep_work']], [56, 0, 56, 0])
        self.assertEqual([s['stopped_shape'] for s in result['sweep_work']], [[1, 1, 1], None, [1, 1, 1], None])


class ProposalTests(unittest.TestCase):
    def test_probabilities_are_symmetric_for_fixed_boundary(self):
        J = np.zeros((4, 4)); J[0, 1] = .7; J[1, 2] = -.3; J[0, 3] = 1.1
        problem = model.IsingProblem(J, np.array([.2, -.1, .35, 0.]), .8)
        block = np.array([0, 1, 2])
        states = [np.r_[proposals.basis_index_to_spins_little_endian(i, 3), -1] for i in range(8)]
        for steps in (2, 3, 4):
            spec = proposals.TrotterSpec(.425, .8, steps)
            matrix = np.array([proposals.dense_block_output_probabilities(
                proposals.build_block_plan(problem, block, state, spec, color='0', color_index=0))
                for state in states])
            np.testing.assert_allclose(matrix.sum(axis=1), 1, atol=1e-13)
            np.testing.assert_allclose(matrix, matrix.T, atol=1e-13)

    def test_statevector_against_independent_matrix_and_detailed_balance(self):
        J = np.zeros((4, 4)); J[0, 1] = .7; J[1, 2] = -.3
        J[0, 3] = 1.1; J[2, 3] = -.4
        problem = model.IsingProblem(J, np.array([.2, -.1, .35, 0.]), .8)
        block = np.array([0, 1, 2])
        block_states = [proposals.basis_index_to_spins_little_endian(i, 3) for i in range(8)]
        states = [np.r_[s, -1] for s in block_states]
        energies = np.array([problem.energy(s) for s in states])
        weights = np.exp(-(energies - energies.min()) / problem.T)
        weights /= weights.sum()
        X = np.array([[0., 1.], [1., 0.]])
        Z = np.diag([1., -1.])
        for steps in (2, 3, 4):
            spec = proposals.TrotterSpec(.425, .8, steps)
            matrix = np.zeros((8, 8))
            for i, state in enumerate(states):
                plan = proposals.build_block_plan(problem, block, state, spec, color='0', color_index=0)
                matrix[i] = proposals.dense_block_output_probabilities(plan)
                layer = np.array([[1. + 0j]])
                for term in reversed(plan.one_qubit_terms):
                    values, vectors = np.linalg.eigh(term.a * X + term.b * Z)
                    layer = np.kron(layer, (vectors * np.exp(-1j * values)) @ vectors.conj().T)
                phase = np.array([np.exp(-1j * (1-spec.gamma) * spec.delta_t *
                    (s @ plan.effective_problem.J_quantum @ s)) for s in block_states])
                vector = layer @ np.eye(8, dtype=complex)[:, i]
                for _ in range(steps - 1):
                    vector = layer @ (phase * vector)
                np.testing.assert_allclose(matrix[i], np.abs(vector)**2, atol=1e-13)
            acceptance = np.minimum(1., np.exp(-(energies[None, :] - energies[:, None]) / problem.T))
            kernel = matrix * acceptance
            np.fill_diagonal(kernel, 0.)
            np.fill_diagonal(kernel, 1. - kernel.sum(axis=1))
            np.testing.assert_allclose(weights[:, None] * kernel, (weights[:, None] * kernel).T, atol=1e-13)


class CliTests(unittest.TestCase):
    def test_module_entry_point(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run([sys.executable, '-m', 'qemcmc_annealing', '--sizes', '4',
                                 '--qubit-budget', '1', '--list-decompositions'],
                                cwd=root, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('(1, 1, 1)', result.stdout)

    def test_standalone_package_runs_an_anneal(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp)
            shutil.copytree(root / 'qemcmc_annealing', destination / 'qemcmc_annealing',
                            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
            result = subprocess.run(
                [sys.executable, '-B', '-m', 'qemcmc_annealing', '--sizes', '4',
                 '--temperatures', '2', '--metropolis-sweeps-per-temperature', '1',
                 '--qubit-budget', '1', '--r-min', '2', '--r-max', '2',
                 '--output-dir', str(destination / 'output')],
                cwd=destination, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((destination / 'output/L4/instance_00000/attempt_000000.json').exists())

    def test_multishape_run_is_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            args = ['--sizes', '4', '--temperatures', '2', '--metropolis-sweeps-per-temperature', '2',
                    '--qubit-budget', '4', '--r-min', '2', '--r-max', '2']
            directories = [Path(tmp) / 'first', Path(tmp) / 'second']
            for directory in directories:
                cli.main(args + ['--output-dir', str(directory)])
            relative = Path('L4/instance_00000/attempt_000000.json')
            results = [json.loads((directory / relative).read_text()) for directory in directories]
            self.assertEqual(results[0], results[1])
            self.assertGreater(len({tuple(row['shape']) for row in results[0]['trace']}), 1)
            self.assertTrue(all(row['actual_quantum_proposals'] <= 64 for row in results[0]['sweep_work']))

    def test_run_resume_and_manifest_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            args = ['--sizes', '4', '--temperatures', '2', '--metropolis-sweeps-per-temperature', '1',
                    '--qubit-budget', '1', '--r-min', '2', '--r-max', '2', '--output-dir', tmp]
            cli.main(args)
            path = Path(tmp) / 'L4/instance_00000/attempt_000000.json'
            original = path.read_bytes()
            data = json.loads(original)
            spins = np.array(data['final_spins']); edges = np.array(data['edges']); couplings = np.array(data['couplings'])
            self.assertAlmostEqual(data['final_energy'], -np.sum(couplings * spins[edges[:, 0]] * spins[edges[:, 1]]), places=10)
            cli.main(args + ['--attempts', '2'])
            self.assertEqual(path.read_bytes(), original)
            self.assertTrue((path.parent / 'attempt_000001.json').exists())
            with self.assertRaisesRegex(ValueError, 'manifest'):
                cli.main(args + ['--beta-max', '4'])


if __name__ == '__main__':
    unittest.main()
