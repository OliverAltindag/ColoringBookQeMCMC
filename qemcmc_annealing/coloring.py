"""Deterministic DSATUR coloring for block-interaction graphs."""
from __future__ import annotations

import heapq


def dsatur_color(adjacency: list[set[int]]) -> list[int]:
    """Color a graph with greedy DSATUR and return a color per vertex.

    Select the uncolored vertex with the most distinct neighboring colors;
    break ties by total degree, then by the lowest vertex index. Assign the
    smallest available nonnegative color. The heap contains stale entries,
    which are ignored when a vertex's saturation changes.

    This is a greedy heuristic and does not guarantee a minimum coloring.
    """
    colors = [-1] * len(adjacency)
    neighbor_colors = [set() for _ in adjacency]
    heap = [(0, -len(neighbors), vertex) for vertex, neighbors in enumerate(adjacency)]
    heapq.heapify(heap)
    while heap:
        negative_saturation, _, vertex = heapq.heappop(heap)
        if colors[vertex] != -1 or -negative_saturation != len(neighbor_colors[vertex]):
            continue
        forbidden = neighbor_colors[vertex]
        color = 0
        while color in forbidden:
            color += 1
        colors[vertex] = color
        for neighbor in adjacency[vertex]:
            if colors[neighbor] == -1 and color not in neighbor_colors[neighbor]:
                neighbor_colors[neighbor].add(color)
                heapq.heappush(heap, (-len(neighbor_colors[neighbor]),
                                      -len(adjacency[neighbor]), neighbor))
    return colors
