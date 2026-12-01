"""Graph statistics on residue contact subgraphs."""

from __future__ import annotations

from collections import deque

import numpy as np


def largest_connected_component_size(adjacency: np.ndarray) -> int:
    """Size of the largest connected component (breadth-first search)."""
    k = len(adjacency)
    if k == 0:
        return 0
    visited = np.zeros(k, dtype=bool)
    largest = 0
    for start in range(k):
        if visited[start]:
            continue
        queue = deque([start])
        visited[start] = True
        size = 0
        while queue:
            node = queue.popleft()
            size += 1
            for neighbour in range(k):
                if adjacency[node, neighbour] and not visited[neighbour]:
                    visited[neighbour] = True
                    queue.append(neighbour)
        largest = max(largest, size)
    return largest


def connected_components(adjacency: np.ndarray) -> list[list[int]]:
    """All connected components, each as a list of node indices."""
    k = len(adjacency)
    visited = np.zeros(k, dtype=bool)
    components = []
    for start in range(k):
        if visited[start]:
            continue
        queue = deque([start])
        visited[start] = True
        component = []
        while queue:
            node = queue.popleft()
            component.append(node)
            for neighbour in range(k):
                if adjacency[node, neighbour] and not visited[neighbour]:
                    visited[neighbour] = True
                    queue.append(neighbour)
        components.append(component)
    return components


def clustering_coefficient(adjacency: np.ndarray) -> float:
    """Mean local clustering coefficient over nodes of degree >= 2 (0 if none)."""
    k = len(adjacency)
    if k < 3:
        return 0.0
    values = []
    for i in range(k):
        neighbours = np.where(adjacency[i] > 0)[0]
        degree = len(neighbours)
        if degree < 2:
            continue
        sub = adjacency[np.ix_(neighbours, neighbours)]
        n_edges = np.sum(sub) / 2
        values.append(2.0 * n_edges / (degree * (degree - 1)))
    return float(np.mean(values)) if values else 0.0


def contact_density(adjacency: np.ndarray) -> float:
    """Fraction of possible pairs that are in contact."""
    k = len(adjacency)
    if k < 2:
        return 0.0
    n_edges = np.sum(adjacency) / 2
    return float(n_edges / (k * (k - 1) / 2))
