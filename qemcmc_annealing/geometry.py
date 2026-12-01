"""Periodic cubic lattice and colored, translated block partitions."""
from __future__ import annotations
import itertools
import math
import numpy as np
from .coloring import dsatur_color

def shapes_for(L, budget):
    factors = [x for x in range(1, L + 1) if L % x == 0]
    return tuple(s for s in itertools.product(factors, repeat=3)
                 if math.prod(s) <= budget)


def physical_edges(L):
    """Enumerate each periodic nearest-neighbor bond once for L >= 3."""
    edges = []
    for x, y, z in itertools.product(range(L), repeat=3):
        i = (x * L + y) * L + z
        for dx, dy, dz in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            j = (((x + dx) % L) * L + (y + dy) % L) * L + (z + dz) % L
            edges.append((min(i, j), max(i, j)))
    return np.asarray(edges, dtype=int)


def make_partition(L, shape, offset, edges):
    """Build a periodic tiling, then DSATUR-color its bond conflict graph."""
    grid = tuple(L // d for d in shape)
    blocks = []
    owners = np.empty(L**3, dtype=int)
    for number, b in enumerate(itertools.product(*(range(g) for g in grid))):
        sites = sorted((((b[0]*shape[0]+i+offset[0]) % L)*L
                        +(b[1]*shape[1]+j+offset[1]) % L)*L
                       +(b[2]*shape[2]+k+offset[2]) % L
                       for i, j, k in itertools.product(*(range(d) for d in shape)))
        block = np.asarray(sites, dtype=int)
        blocks.append(block)
        owners[block] = number
    all_sites = np.concatenate(blocks)
    if not np.array_equal(np.sort(all_sites), np.arange(L**3)):
        raise RuntimeError('Partition does not cover each spin exactly once')

    adjacency = [set() for _ in blocks]
    for left, right in edges:
        a, b = int(owners[left]), int(owners[right])
        if a != b:
            adjacency[a].add(b)
            adjacency[b].add(a)
    colors = dsatur_color(adjacency)
    if any(colors[a] == colors[b] for a, neighbors in enumerate(adjacency) for b in neighbors):
        raise RuntimeError('Interacting blocks share a color')
    groups = [[] for _ in range(max(colors, default=-1) + 1)]
    for block, color in zip(blocks, colors):
        groups[color].append(block)
    return tuple(tuple(group) for group in groups)


def rng_for(seed, *keys):
    return np.random.default_rng(np.random.SeedSequence([seed, *keys]))


def disorder(L, seed, instance):
    edges = physical_edges(L)
    # Store -J_ij once per bond so s.T @ J @ s gives the physical energy.
    couplings = rng_for(seed, 1000, L, instance).normal(size=len(edges))
    J = np.zeros((L**3, L**3), dtype=float)
    J[edges[:, 0], edges[:, 1]] = -couplings
    return edges, couplings, J
