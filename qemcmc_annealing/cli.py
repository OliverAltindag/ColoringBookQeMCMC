"""Command-line interface and run manifest validation."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from .anneal import attempt
from .geometry import disorder, shapes_for
from .proposals import ParameterSchedule, validate_parameter_schedule
from .storage import atomic_create_json


def source_fingerprint():
    """Hash every package module, including filenames, in a stable order."""
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob('*.py')):
        digest.update(path.name.encode('utf-8') + b'\0')
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Anneal a periodic 3D Ising spin glass using DSATUR-colored quantum block proposals.")
    parser.add_argument('--sizes', type=int, nargs='+', default=[4, 6, 8])
    parser.add_argument('--instances', type=int, default=1, help='Disorder realizations per L')
    parser.add_argument('--attempts', type=int, default=1, help='Independent anneals per disorder realization')
    parser.add_argument('--instance-index', type=int, default=None,
                        help='Run only this zero-based disorder instance (for job arrays)')
    parser.add_argument('--attempt-index', type=int, default=None,
                        help='Run only this zero-based attempt (for job arrays)')
    parser.add_argument('--attempt-start', type=int, default=0,
                        help='First attempt index when running --attempts consecutive attempts')
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--temperatures', type=int, default=101, help='Number of equally spaced beta values, including endpoints')
    parser.add_argument('--beta-max', type=float, default=5.)
    parser.add_argument('--metropolis-sweeps-per-temperature', type=int, default=10,
                        help='Number of sweeps, each with an N-proposal ceiling (default: 10)')
    parser.add_argument('--qubit-budget', type=int, default=18)
    parser.add_argument('--gamma-min', type=float, default=.25)
    parser.add_argument('--gamma-max', type=float, default=.6)
    parser.add_argument('--gamma-grid-size', type=int, default=20)
    parser.add_argument('--r-min', type=int, default=2)
    parser.add_argument('--r-max', type=int, default=25)
    parser.add_argument('--delta-t', type=float, default=.8)
    parser.add_argument('--output-dir', type=Path, default=Path('annealing_proposal_budget'))
    parser.add_argument('--list-decompositions', action='store_true')
    a = parser.parse_args(argv)
    if not a.sizes or len(set(a.sizes)) != len(a.sizes) or any(L not in (4,6,8) for L in a.sizes):
        parser.error('sizes must be distinct members of 4, 6, 8')
    if a.instances < 1 or a.attempts < 1 or a.seed < 0 or a.temperatures < 2:
        parser.error('instances and attempts must be positive; seed nonnegative; temperatures at least 2')
    if a.metropolis_sweeps_per_temperature < 1:
        parser.error('The number of sweeps per temperature must be positive')
    if ((a.instance_index is not None and a.instance_index < 0) or
            (a.attempt_index is not None and a.attempt_index < 0) or a.attempt_start < 0):
        parser.error('instance-index, attempt-index, and attempt-start must be nonnegative')
    if a.attempt_index is not None and a.attempt_start != 0:
        parser.error('attempt-index and a nonzero attempt-start cannot be combined')
    if not math.isfinite(a.beta_max) or a.beta_max <= 0 or not 1 <= a.qubit_budget <= 18:
        parser.error('beta-max must be finite and positive; qubit budget must be 1 through 18')
    schedule = ParameterSchedule(a.gamma_min, a.gamma_max, a.gamma_grid_size, a.r_min, a.r_max, a.delta_t)
    if not all(map(math.isfinite, (a.gamma_min, a.gamma_max, a.delta_t))):
        parser.error('quantum parameters must be finite')
    try:
        validate_parameter_schedule(schedule)
    except ValueError as exc:
        parser.error(str(exc))
    catalogs = {L: shapes_for(L, a.qubit_budget) for L in a.sizes}
    for L, catalog in catalogs.items():
        print(f'L={L}: {len(catalog)} shapes: {catalog}', flush=True)
    if a.list_decompositions:
        return
    config = dict(schema_version=4, seed=a.seed, temperatures=a.temperatures,
                  beta_max=a.beta_max,
                  sweeps_per_temperature=a.metropolis_sweeps_per_temperature,
                  budget_policy='each sweep permits at most N block proposals; stop if the next uniformly sampled full round does not fit; unused proposals are discarded at the end of each sweep',
                  qubit_budget=a.qubit_budget, quantum_schedule=vars(schedule),
                  model='3D periodic Gaussian EA; H=-sum J_ij s_i s_j',
                  geometry='uniform divisor triples; moving positive offsets; greedy DSATUR block coloring',
                  numpy_version=np.__version__,
                  script_sha256=source_fingerprint())
    a.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = a.output_dir / 'manifest.json'
    if not manifest.exists():
        try:
            atomic_create_json(manifest, config)
        except FileExistsError:
            pass
    if json.loads(manifest.read_text(encoding='utf8')) != config:
        raise ValueError('Existing manifest differs from requested settings; use a different output directory')
    instance_indices = (range(a.instances) if a.instance_index is None else (a.instance_index,))
    attempt_indices = (range(a.attempt_start, a.attempt_start + a.attempts)
                       if a.attempt_index is None else (a.attempt_index,))
    for L in a.sizes:
        for instance in instance_indices:
            edges, couplings, J = disorder(L, a.seed, instance)
            for number in attempt_indices:
                path = a.output_dir / f'L{L}' / f'instance_{instance:05d}' / f'attempt_{number:06d}.json'
                if path.exists():
                    saved = json.loads(path.read_text(encoding='utf8'))
                    expected = hashlib.sha256(np.ascontiguousarray(couplings).tobytes()).hexdigest()
                    if (saved.get('L'), saved.get('instance'), saved.get('attempt'), saved.get('coupling_sha256')) != (L, instance, number, expected):
                        raise ValueError(f'Invalid or incompatible result: {path}')
                    print(f'Skipping completed {path}', flush=True)
                    continue
                print(f'Starting L={L} instance={instance} attempt={number}', flush=True)
                result = attempt(L, instance, number, config, edges, couplings, J, catalogs[L])
                try:
                    atomic_create_json(path, result)
                except FileExistsError:
                    print(f'Another process completed {path}; existing result retained', flush=True)
                else:
                    print(f'Completed {path}; best energy={result["best_energy"]:.12g}', flush=True)
