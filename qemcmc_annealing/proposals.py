"""Compile block proposals and simulate their dense statevectors."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable
import math
import numpy as np
from .model import IsingProblem, EffectiveBlockProblem, effective_block_problem

_ZZ_PRODUCT_CACHE = {}

@dataclass(frozen=True)
class TrotterSpec:
    """One fixed Layden-style product-formula setting for a block proposal."""

    gamma: float = 0.425
    delta_t: float = 0.8
    trotter_steps: int = 4

    @property
    def total_time(self) -> float:
        return self.delta_t * self.trotter_steps


@dataclass(frozen=True)
class ParameterSchedule:
    """Randomized grid from which block-level Trotter settings are sampled.

    The dataclass defaults use 10 gamma midpoints on [0.25, 0.6], delta_t = 0.8,
    and integer r in [2, 25]. The command-line default uses 20 gamma midpoints.
    """

    gamma_min: float = 0.25
    gamma_max: float = 0.6
    gamma_grid_size: int = 10
    r_min: int = 2
    r_max: int = 25
    delta_t: float = 0.8


@dataclass(frozen=True)
class OneQubitTerm:
    """Compiled H1 single-qubit gate parameters for one block spin."""

    local_qubit: int
    global_qubit: int
    a: float
    b: float
    theta: float
    phi: float
    lam: float


@dataclass(frozen=True)
class RZZTerm:
    """Compiled H2 ZZ gate parameters for one internal block coupling."""

    local_j: int
    local_k: int
    global_j: int
    global_k: int
    coupling: float
    theta: float


@dataclass(frozen=True)
class BlockPlan:
    """All data needed to build or simulate one effective block proposal."""

    color: str
    color_index: int
    trotter: TrotterSpec
    global_indices: np.ndarray
    current_spins: np.ndarray
    effective_problem: EffectiveBlockProblem
    one_qubit_terms: tuple[OneQubitTerm, ...]
    rzz_layers: tuple[tuple[RZZTerm, ...], ...]


def validate_trotter_spec(trotter: TrotterSpec) -> None:
    """Validate one fixed product-formula setting."""

    if not 0.0 <= trotter.gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1].")
    if trotter.delta_t <= 0.0:
        raise ValueError("delta_t must be positive.")
    if trotter.trotter_steps < 1:
        raise ValueError("trotter_steps must be at least 1.")


def validate_parameter_schedule(schedule: ParameterSchedule) -> None:
    """Validate the randomized product-formula parameter grid."""

    if not 0.0 <= schedule.gamma_min <= schedule.gamma_max <= 1.0:
        raise ValueError("Layden gamma bounds must satisfy 0 <= min <= max <= 1.")
    if schedule.gamma_min == schedule.gamma_max:
        raise ValueError("Layden gamma_min and gamma_max must differ.")
    if schedule.gamma_grid_size < 1:
        raise ValueError("Layden gamma grid size must be at least 1.")
    if schedule.r_min < 1 or schedule.r_max < schedule.r_min:
        raise ValueError("Layden r bounds must satisfy 1 <= r_min <= r_max.")
    if schedule.delta_t <= 0.0:
        raise ValueError("Layden delta_t must be positive.")


def layden_gamma_grid(schedule: ParameterSchedule) -> np.ndarray:
    """Midpoint grid used in Layden's hardware Trotter implementation."""
    step = (schedule.gamma_max - schedule.gamma_min) / schedule.gamma_grid_size
    return np.array(
        [
            schedule.gamma_min + (index + 0.5) * step
            for index in range(schedule.gamma_grid_size)
        ],
        dtype=float,
    )


def sample_trotter_spec(
    schedule: ParameterSchedule,
    rng: np.random.Generator,
) -> TrotterSpec:
    """Draw one Trotter parameter set for one quantum block proposal."""
    validate_parameter_schedule(schedule)

    gamma = float(rng.choice(layden_gamma_grid(schedule)))
    trotter_steps = int(rng.integers(schedule.r_min, schedule.r_max + 1))
    return TrotterSpec(
        gamma=gamma,
        delta_t=schedule.delta_t,
        trotter_steps=trotter_steps,
    )


def sample_trotter_specs(
    schedule: ParameterSchedule,
    count: int,
    rng: np.random.Generator,
) -> list[TrotterSpec]:
    """Draw independent Trotter settings for a list of blocks."""

    return [sample_trotter_spec(schedule, rng) for _ in range(count)]


def normalize_angle(angle: float) -> float:
    """Wrap an angle to [-pi, pi)."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def xz_rotation_to_u_parameters(
    a: float,
    b: float,
    *,
    eps: float = 1e-12,
) -> tuple[float, float, float]:
    r"""Return Qiskit U(theta, phi, lambda) parameters for exp[-i(a X + b Z)].

    Qiskit's U gate matches this single-qubit unitary up to a global phase,
    which has no effect on the measurement statistics used by QeMCMC.
    """
    radius = float(np.hypot(a, b))
    if radius < eps:
        return 0.0, 0.0, 0.0

    c = float(np.cos(radius))
    s_over_r = float(np.sin(radius) / radius)
    A = c - 1j * b * s_over_r
    B = -1j * a * s_over_r
    C = B
    D = c + 1j * b * s_over_r

    if abs(B) < eps and abs(C) < eps:
        theta = 0.0
        phi = 0.0
        lam = np.angle(D / A) if abs(A) >= eps else 0.0
        return theta, normalize_angle(phi), normalize_angle(lam)

    if abs(A) >= eps:
        ratio_b = B / A
        ratio_c = C / A
        theta = 2.0 * np.arctan(abs(ratio_b))
        phi = np.angle(ratio_c)
        lam = np.angle(-ratio_b)
        return float(theta), normalize_angle(phi), normalize_angle(lam)

    theta = np.pi
    phi = np.angle(C)
    lam = np.angle(-B)
    return float(theta), normalize_angle(phi), normalize_angle(lam)


def nonzero_upper_couplings(
    J_matrix: np.ndarray,
    *,
    tol: float = 1e-12,
) -> Iterable[tuple[int, int, float]]:
    """Yield nonzero upper-triangular ZZ couplings."""

    q = J_matrix.shape[0]
    for j in range(q):
        for k in range(j + 1, q):
            coupling = float(J_matrix[j, k])
            if abs(coupling) > tol:
                yield j, k, coupling


def greedy_disjoint_rzz_layers(terms: list[RZZTerm]) -> tuple[tuple[RZZTerm, ...], ...]:
    """Greedily color ZZ edges so each layer has disjoint qubits."""
    layers: list[list[RZZTerm]] = []
    layer_vertices: list[set[int]] = []

    for term in terms:
        placed = False
        for layer, used_vertices in zip(layers, layer_vertices):
            if term.local_j not in used_vertices and term.local_k not in used_vertices:
                layer.append(term)
                used_vertices.update((term.local_j, term.local_k))
                placed = True
                break
        if not placed:
            layers.append([term])
            layer_vertices.append({term.local_j, term.local_k})

    return tuple(tuple(layer) for layer in layers)


def build_block_plan(
    problem: IsingProblem,
    block: np.ndarray,
    full_state_config: np.ndarray,
    trotter: TrotterSpec,
    *,
    color: str,
    color_index: int,
) -> BlockPlan:
    """Compile one effective block problem into Qiskit gate parameters."""

    validate_trotter_spec(trotter)
    eff = effective_block_problem(problem, block, full_state_config)
    current_spins = np.asarray(full_state_config, dtype=int)[block]

    one_qubit_terms = []
    for local_qubit, global_qubit in enumerate(block):
        # The stored effective field includes the sign of the Ising energy term.
        a = trotter.gamma * trotter.delta_t
        b = (1.0 - trotter.gamma) * eff.h_quantum[local_qubit] * trotter.delta_t
        theta, phi, lam = xz_rotation_to_u_parameters(a, b)
        one_qubit_terms.append(
            OneQubitTerm(
                local_qubit=local_qubit,
                global_qubit=int(global_qubit),
                a=float(a),
                b=float(b),
                theta=theta,
                phi=phi,
                lam=lam,
            )
        )

    rzz_terms = []
    for local_j, local_k, coupling in nonzero_upper_couplings(eff.J_quantum):
        # Qiskit's rzz(theta) implements exp[-i theta/2 Z_j Z_k] in the
        # same local convention.
        theta = 2.0 * (1.0 - trotter.gamma) * coupling * trotter.delta_t
        rzz_terms.append(
            RZZTerm(
                local_j=local_j,
                local_k=local_k,
                global_j=int(block[local_j]),
                global_k=int(block[local_k]),
                coupling=float(coupling),
                theta=float(theta),
            )
        )

    return BlockPlan(
        color=color,
        color_index=color_index,
        trotter=trotter,
        global_indices=np.asarray(block, dtype=int),
        current_spins=current_spins,
        effective_problem=eff,
        one_qubit_terms=tuple(one_qubit_terms),
        rzz_layers=greedy_disjoint_rzz_layers(rzz_terms),
    )


def build_phase_plans(
    problem: IsingProblem,
    blocks: list[np.ndarray],
    full_state_config: np.ndarray,
    trotter: TrotterSpec | None = None,
    *,
    color: str,
    trotter_specs: list[TrotterSpec] | None = None,
) -> list[BlockPlan]:
    """Compile all blocks in one color class into block plans."""

    if trotter_specs is None:
        if trotter is None:
            raise ValueError("Provide either trotter or trotter_specs.")
        trotter_specs = [trotter for _ in blocks]
    if len(trotter_specs) != len(blocks):
        raise ValueError("trotter_specs must have one entry per block.")

    return [
        build_block_plan(
            problem,
            block,
            full_state_config,
            block_trotter,
            color=color,
            color_index=index,
        )
        for index, (block, block_trotter) in enumerate(zip(blocks, trotter_specs))
    ]


def metropolis_accept(dE: float, temperature: float, rng: np.random.Generator) -> bool:
    """Metropolis accept/reject rule for a symmetric proposal kernel."""

    if dE <= 0.0:
        return True
    if temperature == 0.0:
        return False
    if math.isinf(temperature):
        return True
    return bool(rng.random() <= np.exp(-dE / temperature))


def spins_to_basis_index_little_endian(spins: np.ndarray) -> int:
    """Map +1/-1 spins to the Qiskit-compatible little-endian basis index."""

    index = 0
    for qubit, spin in enumerate(np.asarray(spins, dtype=int)):
        if spin == -1:
            index |= 1 << qubit
        elif spin != 1:
            raise ValueError("Spin entries must be +1 or -1.")
    return int(index)


def basis_index_to_spins_little_endian(index: int, n: int) -> np.ndarray:
    """Convert a little-endian computational-basis index to +1/-1 spins."""

    return np.asarray(
        [1 if ((int(index) >> qubit) & 1) == 0 else -1 for qubit in range(n)],
        dtype=int,
    )


def xz_one_qubit_unitary(a: float, b: float) -> np.ndarray:
    r"""Return the exact 2x2 matrix for exp[-i(a X + b Z)]."""

    radius = float(np.hypot(a, b))
    if radius == 0.0:
        return np.eye(2, dtype=np.complex128)

    c = float(np.cos(radius))
    s_over_r = float(np.sin(radius) / radius)
    return np.asarray(
        [
            [c - 1j * b * s_over_r, -1j * a * s_over_r],
            [-1j * a * s_over_r, c + 1j * b * s_over_r],
        ],
        dtype=np.complex128,
    )


def apply_one_qubit_unitary_inplace(
    state: np.ndarray,
    qubit: int,
    unitary: np.ndarray,
) -> None:
    """Apply a one-qubit gate to a little-endian dense statevector."""

    step = 1 << int(qubit)
    view = state.reshape((-1, 2, step))
    zero = view[:, 0, :].copy()
    one = view[:, 1, :].copy()
    view[:, 0, :] = unitary[0, 0] * zero + unitary[0, 1] * one
    view[:, 1, :] = unitary[1, 0] * zero + unitary[1, 1] * one


def zz_product_vector(n: int, qubit_j: int, qubit_k: int) -> np.ndarray:
    """Return z_j z_k for every little-endian basis state."""

    key = (int(n), int(qubit_j), int(qubit_k))
    cached = _ZZ_PRODUCT_CACHE.get(key)
    if cached is not None:
        return cached

    indices = np.arange(1 << int(n), dtype=np.uint32)
    z_j = 1 - 2 * ((indices >> int(qubit_j)) & 1).astype(np.int8)
    z_k = 1 - 2 * ((indices >> int(qubit_k)) & 1).astype(np.int8)
    product = (z_j * z_k).astype(np.float64)
    _ZZ_PRODUCT_CACHE[key] = product
    return product


def dense_h2_phase(plan: BlockPlan) -> np.ndarray:
    """Combined diagonal phase for one H2 step of the block product formula."""

    q = plan.effective_problem.n
    phase = np.ones(1 << q, dtype=np.complex128)
    for layer in plan.rzz_layers:
        for term in layer:
            z_product = zz_product_vector(q, term.local_j, term.local_k)
            phase *= np.exp(-0.5j * float(term.theta) * z_product)
    return phase


def apply_h1_layer_dense(state: np.ndarray, plan: BlockPlan) -> None:
    """Apply the commuting single-qubit H1 layer to a dense block state."""

    for term in plan.one_qubit_terms:
        unitary = xz_one_qubit_unitary(term.a, term.b)
        apply_one_qubit_unitary_inplace(state, term.local_qubit, unitary)


def dense_block_output_probabilities(plan: BlockPlan) -> np.ndarray:
    """Compute measurement probabilities by evolving the block statevector."""

    q = plan.effective_problem.n
    if plan.trotter.trotter_steps < 1:
        raise ValueError("trotter_steps must be at least 1.")

    state = np.zeros(1 << q, dtype=np.complex128)
    state[spins_to_basis_index_little_endian(plan.current_spins)] = 1.0

    h2_phase = dense_h2_phase(plan)
    apply_h1_layer_dense(state, plan)
    for _ in range(plan.trotter.trotter_steps - 1):
        state *= h2_phase
        apply_h1_layer_dense(state, plan)

    probabilities = np.abs(state) ** 2
    total = float(np.sum(probabilities))
    if total <= 0.0:
        raise FloatingPointError("Dense statevector produced zero total probability.")
    return probabilities / total


def sample_block_output_dense_statevector(
    plan: BlockPlan,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample one measured block output from the dense-statevector backend."""

    probabilities = dense_block_output_probabilities(plan)
    outcome = int(rng.choice(probabilities.size, p=probabilities))
    return basis_index_to_spins_little_endian(outcome, plan.effective_problem.n)
