"""Proposal-budget annealing and color-phase updates."""
from __future__ import annotations
import hashlib
import math
import numpy as np
from .geometry import make_partition, rng_for
from .model import IsingProblem
from .proposals import (ParameterSchedule, sample_trotter_specs, build_phase_plans,
                        sample_block_output_dense_statevector, metropolis_accept)

def update_round(problem, groups, state, schedule, rng, best_energy, best_state):
    state = state.copy()
    stats = dict(proposed=0, self_proposals=0, accepted=0, rejected=0,
                 accepted_spin_changes=0)
    for color, blocks in enumerate(groups):
        snapshot = state.copy()
        phase_energy = problem.energy(snapshot)
        specs = sample_trotter_specs(schedule, len(blocks), rng)
        plans = build_phase_plans(problem, blocks, snapshot, color=str(color),
                                  trotter_specs=specs)
        for plan in plans:
            proposal = sample_block_output_dense_statevector(plan, rng)
            changed = int(np.count_nonzero(proposal != plan.current_spins))
            stats['proposed'] += 1
            if not changed:
                stats['self_proposals'] += 1
                continue
            candidate = snapshot.copy()
            candidate[plan.global_indices] = proposal
            delta = problem.energy(candidate) - phase_energy
            if metropolis_accept(delta, problem.T, rng):
                state[plan.global_indices] = proposal
                stats['accepted'] += 1
                stats['accepted_spin_changes'] += changed
                # Record actual accepted intermediate states, not independent
                # candidates formed from the frozen phase snapshot.
                energy = problem.energy(state)
                if energy < best_energy:
                    best_energy, best_state = energy, state.copy()
            else:
                stats['rejected'] += 1
    return state, stats, best_energy, best_state


def attempt(L, instance, number, config, edges, couplings, J, catalog):
    seed = config['seed']
    dynamics = rng_for(seed, 2000, L, instance, number)
    geometry = rng_for(seed, 4000, L, instance, number)
    shape_rng = rng_for(seed, 5000, L, instance, number)
    state = dynamics.choice(np.array([-1, 1]), size=L**3)
    initial = state.copy()
    offset = [0, 0, 0]
    schedule = ParameterSchedule(**config['quantum_schedule'])
    best_energy = float(state @ J @ state)
    best_state = state.copy()
    beta_values = np.linspace(0., config['beta_max'], config['temperatures'])
    trace = []
    temperature_work = []
    sweep_work = []
    step = 0
    cumulative_proposals = cumulative_spin_charge = 0
    for beta in beta_values:
        problem = IsingProblem(J, np.zeros(L**3), math.inf if beta == 0 else 1. / float(beta))
        proposals_at_beta = rounds_at_beta = 0
        for sweep in range(config['sweeps_per_temperature']):
            sweep_budget = L**3
            used = rounds_in_sweep = 0
            stopped_shape = None
            while used < sweep_budget:
                # Select uniformly first. If it does not fit, stop rather
                # than redrawing from a biased subset of shapes.
                shape_index = int(shape_rng.integers(len(catalog)))
                shape = catalog[shape_index]
                block_size = math.prod(shape)
                full_blocks = L**3 // block_size
                if full_blocks > sweep_budget - used:
                    stopped_shape = list(shape)
                    break
                # A shape that did not fit is not a completed round, and does
                # not move the boundary or consume any dynamics RNG draws.
                if step:
                    for axis in range(3):
                        if shape[axis] < L:
                            offset[axis] = (offset[axis] + int(geometry.integers(1, L//2+1))) % L
                used_offset = [offset[k] if shape[k] < L else 0 for k in range(3)]
                groups = make_partition(L, shape, used_offset, edges)
                state, counts, best_energy, best_state = update_round(
                    problem, groups, state, schedule, dynamics, best_energy, best_state)
                if counts['proposed'] != full_blocks:
                    raise RuntimeError('A full round must propose every block once')
                charge = counts['proposed'] * block_size
                if charge != L**3:
                    raise RuntimeError('A complete tiling must cover exactly N spins')
                used += counts['proposed']
                proposals_at_beta += counts['proposed']
                cumulative_proposals += counts['proposed']
                cumulative_spin_charge += charge
                rounds_in_sweep += 1
                rounds_at_beta += 1
                step += 1
                trace.append(dict(beta=float(beta), sweep_at_temperature=sweep+1,
                                  round=step, shape_index=shape_index,
                                  shape=list(shape), offset=used_offset, colors=len(groups),
                                  full_round=True, block_size=block_size,
                                  spin_charge=charge, proposals_at_sweep=used,
                                  proposals_at_temperature=proposals_at_beta,
                                  cumulative_proposals=cumulative_proposals,
                                  cumulative_spin_charge=cumulative_spin_charge,
                                  energy=problem.energy(state), best_energy=best_energy, **counts))
            sweep_work.append(dict(beta=float(beta), sweep_at_temperature=sweep+1,
                proposal_budget=sweep_budget, actual_quantum_proposals=used,
                unused_proposals=sweep_budget-used, full_rounds=rounds_in_sweep,
                stopped_shape=stopped_shape))
        temperature_work.append(dict(beta=float(beta),
            metropolis_proposal_budget=config['sweeps_per_temperature']*L**3,
            actual_quantum_proposals=proposals_at_beta,
            unused_proposals=config['sweeps_per_temperature']*L**3-proposals_at_beta,
            full_rounds=rounds_at_beta))
        print(f'L={L} instance={instance} attempt={number} beta={beta:.6g} '
              f'proposals={proposals_at_beta}/{config["sweeps_per_temperature"]*L**3} '
              f'full_rounds={rounds_at_beta} best={best_energy:.12g}', flush=True)
    fingerprint = hashlib.sha256(np.ascontiguousarray(couplings).tobytes()).hexdigest()
    return dict(schema_version=4, L=L, instance=instance, attempt=number,
                coupling_sha256=fingerprint, edges=edges.tolist(), couplings=couplings.tolist(),
                initial_spins=initial.tolist(), final_spins=state.tolist(),
                final_energy=float(state @ J @ state), best_spins=best_state.tolist(),
                best_energy=best_energy, temperature_work=temperature_work,
                sweep_work=sweep_work, trace=trace)
