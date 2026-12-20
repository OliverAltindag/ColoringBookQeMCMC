# Block-decomposed quantum-enhanced lattice annealing

Companion software for *Spatially Parallelizable Block-Decomposed Quantum-Enhanced Markov Chain Monte Carlo*. The package simulates quantum-enhanced Markov chain Monte Carlo (QeMCMC) proposals on blocks of a periodic three-dimensional Edwards–Anderson spin glass. It uses NumPy to evolve each block's statevector and applies a Metropolis acceptance test during cooling.

## Run a small example

Use Python 3.10 or newer. From the repository root, create a virtual environment with `python -m venv .venv`. Activate it with `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in PowerShell. Then run

```sh
python -m pip install -r requirements.txt
python -m qemcmc_annealing --sizes 4 --qubit-budget 2 --temperatures 2 --metropolis-sweeps-per-temperature 1 --r-min 2 --r-max 2 --output-dir results/demo
```

This example anneals 64 spins using blocks of at most two qubits. The run writes its configuration to `results/demo/manifest.json` and its trajectory to `results/demo/L4/instance_00000/attempt_000000.json`. The field `best_energy` is the lowest total energy encountered, including intermediate states after accepted moves. Divide it by 64 for the best energy per spin.

## Relation to the paper

This package uses deterministic greedy DSATUR on the block conflict graph. The resulting ordered color classes coincide exactly with those used in the reported experiments at all three lattice sizes. The software runs the block annealer. Additionally, the paper also reports a separate single-spin Metropolis and matched uniform-block Metropolis control.

| Block-annealing parameter | Value used in the study |
| --- | --- |
| Linear lattice sizes | 4, 6, 8 (64, 216, 512 spins) |
| Disorder | Independent standard normal nearest-neighbor couplings, zero external field |
| Master seed | 1234 |
| Disorder instance IDs at each size | 1 through 50 inclusive |
| Attempt IDs for each instance | 0 through 29 inclusive |
| Cooling schedule | 101 equally spaced inverse temperatures from 0 to 5 inclusive |
| Work per inverse temperature | 10 sweeps, each allowing up to one block proposal per lattice spin |
| Maximum block size | 18 qubits |
| Quantum evolution | 20 midpoint values of γ on [0.25, 0.6], time step 0.8, step count drawn uniformly from 2 through 25 |

To run the DSATUR schedule for one of those instances with all 30 attempt IDs, use

```sh
python -m qemcmc_annealing --sizes 6 --seed 1234 --instance-index 1 --attempts 30 --output-dir results/study
```

Select each study instance explicitly with `--instance-index`. The bulk option `--instances 50` starts at ID 0 and ends at 49. The master seed, lattice size and instance ID determine the couplings. The attempt ID also enters the independent streams for shape selection, boundary displacement and spin dynamics. The study used NumPy 2.0.2. Dense statevector storage grows as $2^b$ for a block of $b$ spins.

## How a sweep works

1. Draw an ordered block shape uniformly from the catalog. Each side divides the lattice length, and the volume fits the qubit budget. A full tiling of $N$ spins with blocks of $b$ spins costs $N/b$ proposals. If the selected tiling exceeds the remaining proposal allowance, end the sweep and record the unused allowance.
2. Place the first tiling at zero offset. On each subsequent completed round, advance the offset on each split axis independently by a uniform integer from 1 through $\lfloor L/2\rfloor$, wrapping at the lattice boundary.
3. Connect two blocks in the conflict graph when a lattice bond joins them. DSATUR selects the uncolored block with the most distinct neighboring colors, breaking ties by total degree and then lowest block index. It assigns the lowest available color. Every partition passes through the same coloring procedure.
4. Process colors in order. Blocks within a color use the same spin snapshot and receive independent proposal parameters and acceptance decisions. The next color sees the accepted updates. Every block proposal counts once, including rejections and proposals that leave the spins unchanged.

The proposal count measures how many candidate updates the annealer evaluates. A single block proposal can update several spins. The output records how much of each sweep's allowance was used.

## Results and restart

Each attempt file contains the bonds and couplings, initial, final and best spin configurations, and their associated final and best energies. The energy convention is $H(s)=-\sum_{(i,j)}J_{ij}s_i s_j$, with each bond counted once. The `trace` records each completed round's shape, offset, color count, energy and proposal statistics. The `sweep_work` and `temperature_work` records give the actual and unused proposal counts.

Repeat a command to skip completed attempts and restart an interrupted attempt from its initial state. The runner publishes each completed JSON file atomically. Runs sharing an output directory must match its manifest, including the NumPy version and the SHA-256 digest of the package source (`script_sha256`). Use a separate output directory for a different schedule or source revision.

## Inspect and test

```sh
python -m qemcmc_annealing --help
python -m qemcmc_annealing --sizes 4 6 8 --qubit-budget 18 --list-decompositions
python -m unittest discover -s tests -v
```

The [geometry](qemcmc_annealing/geometry.py) and [coloring](qemcmc_annealing/coloring.py) modules construct the partitions and their update phases. The [Ising model](qemcmc_annealing/model.py) and [proposal simulator](qemcmc_annealing/proposals.py) define the conditional block update. The [annealing loop](qemcmc_annealing/anneal.py) applies the schedule and records proposal counts. The [tests](tests/test_annealing.py) cover coloring, conditional energies, proposal symmetry, detailed balance for a small block, proposal accounting and restart behavior.
