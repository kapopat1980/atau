"""
ATAU-SP revision experiment suite.
Implements: 37-cell hex grid + TA partitioning, three mobility models
(Random Waypoint / Gauss-Markov / RPGM) via a calibrated correlated
cell-level random walk, six location-management schemes (Static,
Distance, Movement, Time, ATAU-SP with 1st-order Markov paging,
ATAU-SP-ML with 2nd-order/bigram paging, and a new TAL baseline),
plus the additional analyses requested by the JTIT reviewer:
cost-ratio sensitivity, CMR-EWMA convergence, dwell-time-guard
ablation, D_max delay/entropy-bound analysis, and an energy proxy.
"""
import numpy as np
import json, math
from collections import defaultdict, deque

RNG_SEED_BASE = 1000


def seed_from(*args):
    """Deterministic 32-bit seed from an arbitrary tuple of hashable args.
    Python's built-in hash() is randomized per-process (PYTHONHASHSEED),
    so it must not be used for seeding if runs are meant to be exactly
    reproducible across machines/sessions; this uses a stable CRC32 over
    the string repr instead."""
    import zlib
    return zlib.crc32(str(args).encode("utf-8")) % (2**32)

# ----------------------------------------------------------------------
# 1. Hex grid (axial coordinates), radius 3 -> 37 cells
# ----------------------------------------------------------------------
def build_hex_grid(radius=3):
    cells = []
    for q in range(-radius, radius + 1):
        for r in range(-radius, radius + 1):
            s = -q - r
            if max(abs(q), abs(r), abs(s)) <= radius:
                cells.append((q, r))
    cell_index = {c: i for i, c in enumerate(cells)}
    directions = [(1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)]
    neighbors = []
    for (q, r) in cells:
        nb = []
        for dq, dr in directions:
            nc = (q + dq, r + dr)
            nb.append(cell_index.get(nc, None))
        neighbors.append(nb)  # list of 6 entries (None if off-grid), aligned to `directions`
    return cells, cell_index, neighbors, directions


def partition_tracking_areas(cells, neighbors, target_size):
    """Greedy contiguous region growing to build tracking areas of ~target_size cells."""
    n = len(cells)
    assigned = [-1] * n
    ta_id = 0
    order = list(range(n))
    for start in order:
        if assigned[start] != -1:
            continue
        region = [start]
        assigned[start] = ta_id
        frontier = deque([start])
        while frontier and len(region) < target_size:
            cur = frontier.popleft()
            for nb in neighbors[cur]:
                if nb is not None and assigned[nb] == -1:
                    assigned[nb] = ta_id
                    region.append(nb)
                    frontier.append(nb)
                    if len(region) >= target_size:
                        break
        ta_id += 1
    # merge tiny leftover regions into nearest existing TA
    return assigned


CELLS, CELL_INDEX, NEIGHBORS, DIRECTIONS = build_hex_grid(3)
N_CELLS = len(CELLS)  # 37


def ring_cells(center, k, neighbors=NEIGHBORS, n=N_CELLS):
    """BFS up to k hops from `center`; returns set of cell indices."""
    visited = {center}
    frontier = [center]
    for _ in range(k):
        nxt = []
        for c in frontier:
            for nb in neighbors[c]:
                if nb is not None and nb not in visited:
                    visited.add(nb)
                    nxt.append(nb)
        frontier = nxt
    return visited


# ----------------------------------------------------------------------
# 2. Correlated cell-level mobility generator
# ----------------------------------------------------------------------
MOBILITY_KAPPA = {"RWP": 0.0, "GM": 0.75, "RPGM_GROUP": 0.85, "RPGM_MEMBER": 0.55}

def gen_crossing_walk(rng, n_events, start_cell, kappa, neighbors=NEIGHBORS, ndir=6):
    """Generate a sequence of cell indices of length n_events+1 via a
    direction-persistent random walk (heading persists w.p. kappa)."""
    seq = np.empty(n_events + 1, dtype=np.int64)
    seq[0] = start_cell
    cur = start_cell
    last_dir = rng.integers(0, ndir)
    for i in range(1, n_events + 1):
        nb = neighbors[cur]
        if rng.random() < kappa and nb[last_dir] is not None:
            d = last_dir
        else:
            valid = [j for j, x in enumerate(nb) if x is not None]
            d = valid[rng.integers(0, len(valid))]
        cur = nb[d]
        last_dir = d
        seq[i] = cur
    return seq


def gen_rpgm_walk(rng, n_events, start_cell, n_members=20, neighbors=NEIGHBORS, ndir=6):
    """Group mobility: a shared group-anchor walk (high kappa) plus small
    per-member deviation. Returns per-member crossing sequences (list of arrays)."""
    group_seq = gen_crossing_walk(rng, n_events, start_cell, MOBILITY_KAPPA["RPGM_GROUP"])
    members = []
    for _ in range(n_members):
        cur = start_cell
        seq = np.empty(n_events + 1, dtype=np.int64)
        seq[0] = cur
        last_dir = rng.integers(0, ndir)
        for i in range(1, n_events + 1):
            nb = neighbors[cur]
            # follow group direction w.p. kappa_member, else persist own heading, else random
            r = rng.random()
            if r < MOBILITY_KAPPA["RPGM_MEMBER"]:
                # move toward the group anchor's current cell if possible
                gcell = group_seq[i]
                # pick neighbor minimizing hex distance to gcell
                best_d, best_j = None, None
                for j, x in enumerate(nb):
                    if x is None:
                        continue
                    dist = hex_dist(CELLS[x], CELLS[gcell])
                    if best_d is None or dist < best_d:
                        best_d, best_j = dist, j
                d = best_j if best_j is not None else last_dir
            elif r < MOBILITY_KAPPA["RPGM_MEMBER"] + 0.3 and nb[last_dir] is not None:
                d = last_dir
            else:
                valid = [j for j, x in enumerate(nb) if x is not None]
                d = valid[rng.integers(0, len(valid))]
            cur = nb[d]
            last_dir = d
            seq[i] = cur
        members.append(seq)
    return members


def hex_dist(a, b):
    aq, ar = a; bq, br = b
    return (abs(aq - bq) + abs(ar - br) + abs((aq + ar) - (bq + br))) / 2


# ----------------------------------------------------------------------
# 3. Irregular topology (Poisson-Voronoi cell layout)
# ----------------------------------------------------------------------
def build_irregular_grid(rng, n_cells=37, extent=3300.0, jitter=0.35):
    """Generates an irregular cell layout by jittering a hex lattice's
    cell centers (rather than a full independent Poisson process, which
    can produce pathologically tiny or huge Voronoi cells) and building
    an adjacency graph from Delaunay triangulation of the jittered
    centers. Returns (centers, neighbors) mirroring the interface of
    build_hex_grid()/NEIGHBORS so the rest of the simulator is agnostic
    to which topology is in use.
    """
    from scipy.spatial import Delaunay
    cells, cell_index, hex_neighbors, _ = build_hex_grid(3)
    assert len(cells) == n_cells
    d = extent / 7.0  # inter-site distance matching the regular-grid default
    centers = []
    for (q, r) in cells:
        x = d * (q + r / 2.0)
        y = d * (r * np.sqrt(3) / 2.0)
        dx = rng.uniform(-jitter, jitter) * d
        dy = rng.uniform(-jitter, jitter) * d
        centers.append((x + dx, y + dy))
    centers = np.array(centers)
    tri = Delaunay(centers)
    neighbor_sets = [set() for _ in range(n_cells)]
    for simplex in tri.simplices:
        for i in range(3):
            for j in range(3):
                if i != j:
                    neighbor_sets[simplex[i]].add(simplex[j])
    # cap degree to keep branching comparable to the hex grid (<=6);
    # keep the closest neighbors if Delaunay over-connects a vertex
    neighbors = []
    for i, nbset in enumerate(neighbor_sets):
        nb = sorted(nbset, key=lambda j: np.linalg.norm(centers[i] - centers[j]))[:6]
        neighbors.append(nb + [None] * (6 - len(nb)))
    return centers, neighbors


def irregular_ring_cells(center, k, neighbors, n):
    visited = {center}
    frontier = [center]
    for _ in range(k):
        nxt = []
        for c in frontier:
            for nb in neighbors[c]:
                if nb is not None and nb not in visited:
                    visited.add(nb)
                    nxt.append(nb)
        frontier = nxt
    return visited


# ----------------------------------------------------------------------
# 4. Clustering-based tracking-area partitioning (mobility-flow-aware)
# ----------------------------------------------------------------------
def cluster_tracking_areas(cells, neighbors, flow_matrix, target_size):
    """Builds tracking areas from *learned mobility flow* rather than raw
    geometry: greedily merges adjacent clusters connected by the
    heaviest aggregate inter-cell crossing flow (from a pre-learned,
    network-wide transition-count matrix), subject to a target cluster
    size, in the spirit of the clustering-based TA-planning literature
    (e.g. inter-cell mobility clustering, cited as [10] in the paper).
    This differs from a personalized per-UE TAL (Section IV-D): it is a
    single, network-wide, static partition, like the Static baseline,
    but built from real aggregate mobility structure instead of raw
    hex-cell contiguity.

    Returns an assignment array (cell index -> cluster id), matching the
    interface of partition_tracking_areas().
    """
    n = len(cells)
    symmetric = flow_matrix + flow_matrix.T
    parent = list(range(n))
    size = [1] * n
    members = [[i] for i in range(n)]

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # candidate edges: only between geometrically adjacent cells, weighted
    # by observed flow, so clusters stay spatially contiguous
    edges = []
    for i in range(n):
        for nb in neighbors[i]:
            if nb is not None and nb > i:
                w = symmetric[i, nb]
                edges.append((w, i, nb))
    edges.sort(key=lambda e: -e[0])

    for w, i, j in edges:
        if w <= 0:
            continue
        ri, rj = find(i), find(j)
        if ri == rj:
            continue
        if size[ri] + size[rj] > target_size:
            continue
        parent[ri] = rj
        members[rj].extend(members[ri])
        size[rj] += size[ri]

    # relabel roots to consecutive cluster ids
    roots = {}
    assign = [0] * n
    for i in range(n):
        r = find(i)
        if r not in roots:
            roots[r] = len(roots)
        assign[i] = roots[r]
    return assign


def learn_flow_matrix(cell_sequences, n_cells):
    """Aggregate an empirical cell-to-cell transition COUNT matrix (not
    normalized to probabilities) across a set of UE crossing sequences,
    for use as the clustering weight matrix above."""
    W = np.zeros((n_cells, n_cells))
    for seq in cell_sequences:
        for a, b in zip(seq[:-1], seq[1:]):
            W[a, b] += 1
    return W
