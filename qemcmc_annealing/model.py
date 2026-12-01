"""Ising energy and conditional block Hamiltonians."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class IsingProblem:
    """Upper-triangular Ising instance with energy E(s) = s.T J s + s.T h."""

    J: np.ndarray
    h: np.ndarray
    T: float

    @property
    def n(self) -> int:
        return int(self.h.size)

    def energy(self, spin_config: np.ndarray) -> float:
        spin_config = np.asarray(spin_config, dtype=float)
        return float(spin_config @ self.J @ spin_config + spin_config @ self.h)


@dataclass(frozen=True)
class EffectiveBlockProblem:
    """Block Hamiltonian after freezing outside spins into local fields."""

    J_eff: np.ndarray
    h_eff: np.ndarray
    alpha: float
    J_quantum: np.ndarray
    h_quantum: np.ndarray

    @property
    def n(self) -> int:
        return int(self.h_eff.size)


def validate_spin_config(spin_config: np.ndarray, n: int) -> None:
    """Validate a spin vector in the +/-1 convention."""

    spin_config = np.asarray(spin_config)
    if spin_config.shape != (n,):
        raise ValueError(f"Expected spin configuration of shape ({n},).")
    if np.any((spin_config != -1) & (spin_config != 1)):
        raise ValueError("Spin configurations must contain only -1 and +1.")


def effective_block_problem(
    problem: IsingProblem,
    active_indices: np.ndarray,
    full_state_config: np.ndarray,
) -> EffectiveBlockProblem:
    """Build the effective problem seen by one active block.

    Spins outside ``active_indices`` are held fixed.  Their couplings to active
    spins become an induced local field, so energy differences inside the block
    match global energy differences with the boundary frozen.
    """
    active_indices = np.asarray(active_indices, dtype=int)
    if active_indices.size == 0:
        raise ValueError("An active block cannot be empty.")
    if np.any(active_indices < 0) or np.any(active_indices >= problem.n):
        raise ValueError("An active block contains an out-of-range spin.")
    if np.unique(active_indices).size != active_indices.size:
        raise ValueError("An active block contains duplicate spins.")
    validate_spin_config(full_state_config, problem.n)

    active_mask = np.zeros(problem.n, dtype=bool)
    active_mask[active_indices] = True

    inactive_config = np.asarray(full_state_config, dtype=float).copy()
    inactive_config[active_mask] = 0.0

    h_interaction = (problem.J + problem.J.T) @ inactive_config
    h_eff = problem.h[active_indices] + h_interaction[active_indices]
    J_eff = problem.J[np.ix_(active_indices, active_indices)]

    denominator = float(np.sum(J_eff**2) + np.sum(h_eff**2))
    alpha = (
        1.0
        if denominator == 0.0
        else float(np.sqrt(active_indices.size / denominator))
    )

    return EffectiveBlockProblem(
        J_eff=J_eff,
        h_eff=h_eff,
        alpha=alpha,
        J_quantum=alpha * J_eff,
        h_quantum=alpha * h_eff,
    )
