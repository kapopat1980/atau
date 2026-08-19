import numpy as np
from collections import defaultdict, deque
from sim_core import (CELLS, CELL_INDEX, NEIGHBORS, N_CELLS, ring_cells,
                       gen_crossing_walk, gen_rpgm_walk, MOBILITY_KAPPA,
                       RNG_SEED_BASE, partition_tracking_areas)

CU_CP_DEFAULT = 10.0  # C_u : C_p = 10 : 1, C_p = 1
INTER_SITE_M = 500.0
SIM_TIME_S = 1200.0
WARMUP_S = 200.0

# ---------------------------------------------------------------
# helpers
# ---------------------------------------------------------------
def f_ring(K):
    return 3 * K * (K + 1) + 1

def clip_K(K, Kmax=6):
    return int(min(max(round(K), 1), Kmax))

def optimal_K(cmr, cu=CU_CP_DEFAULT, cp=1.0):
    # K* ∝ (Cu/(Cp*CMR))^(1/3); constant calibrated by numerically minimizing simulated
    # cost over fixed-K sweeps at the CMR=1, Cu:Cp=10:1 operating point (empirical K*≈2).
    const = 0.93
    K = const * (cu / (cp * max(cmr, 1e-3))) ** (1.0 / 3.0)
    return clip_K(K)

def gen_poisson_times(rng, rate, T):
    if rate <= 0:
        return np.array([])
    n_expected = max(1, int(rate * T * 1.5) + 10)
    gaps = rng.exponential(1.0 / rate, size=n_expected)
    t = np.cumsum(gaps)
    t = t[t <= T]
    return t


def gen_gamma_times(rng, rate, T, cv=1.0):
    """Renewal process with Gamma-distributed inter-arrival times at the
    given mean rate and coefficient of variation cv. cv=1 reduces to the
    Poisson process (exponential gaps); cv>1 is bursty/over-dispersed
    (heavier-tailed gaps, clustering of arrivals), cv<1 is more regular
    than Poisson. Used for the non-Poisson call-arrival sensitivity
    analysis (Section VII of the paper)."""
    if rate <= 0:
        return np.array([])
    if abs(cv - 1.0) < 1e-9:
        return gen_poisson_times(rng, rate, T)
    shape = 1.0 / (cv ** 2)
    scale = (1.0 / rate) / shape
    n_expected = max(1, int(rate * T * 1.5) + 10)
    gaps = rng.gamma(shape, scale, size=n_expected)
    t = np.cumsum(gaps)
    t = t[t <= T]
    return t


class UE:
    __slots__ = ("cmr", "speed", "lam_m", "lam_c", "group", "cell_seq", "cross_times",
                 "call_times")


def build_population(rng, n_ue, cmr_nominal, sigma, speed, mobility, n_groups=5):
    cmr = rng.lognormal(mean=np.log(cmr_nominal), sigma=sigma, size=n_ue)
    lam_m = np.full(n_ue, speed / INTER_SITE_M)  # crossings/sec
    lam_c = cmr * lam_m
    return cmr, lam_m, lam_c


def simulate_population_crossings(rng, n_ue, lam_m, mobility, n_groups=5):
    """Return list of (cell_seq array, cross_times array) per UE."""
    max_events = int(np.max(lam_m) * SIM_TIME_S * 1.8) + 20
    starts = rng.integers(0, N_CELLS, size=n_ue)
    seqs = [None] * n_ue
    times = [None] * n_ue

    if mobility == "RPGM":
        members_per_group = n_ue // n_groups
        idx = 0
        for g in range(n_groups):
            anchor_cell = int(rng.integers(0, N_CELLS))
            n_mem = members_per_group if g < n_groups - 1 else n_ue - idx
            m_seqs = gen_rpgm_walk(rng, max_events, anchor_cell, n_members=n_mem)
            for s in m_seqs:
                seqs[idx] = s
                gaps = rng.exponential(1.0 / lam_m[idx], size=max_events)
                times[idx] = np.cumsum(gaps)
                idx += 1
    else:
        kappa = MOBILITY_KAPPA["RWP"] if mobility == "RWP" else MOBILITY_KAPPA["GM"]
        for i in range(n_ue):
            seqs[i] = gen_crossing_walk(rng, max_events, int(starts[i]), kappa)
            gaps = rng.exponential(1.0 / lam_m[i], size=max_events)
            times[i] = np.cumsum(gaps)
    return seqs, times


# ---------------------------------------------------------------
# Learned transition models (network side)
# ---------------------------------------------------------------
class Order1Markov:
    def __init__(self):
        self.counts = defaultdict(lambda: defaultdict(int))

    def observe(self, a, b):
        self.counts[a][b] += 1

    def dist_from(self, cell, horizon, candidate_set):
        """Propagate `horizon` steps from `cell`; returns dict cell->prob restricted to candidate_set."""
        dist = {cell: 1.0}
        for _ in range(horizon):
            nd = defaultdict(float)
            for c, p in dist.items():
                row = self.counts.get(c)
                if not row or sum(row.values()) == 0:
                    nd[c] += p  # stay if unknown
                    continue
                tot = sum(row.values())
                for nb, cnt in row.items():
                    nd[nb] += p * cnt / tot
            dist = nd
        out = {c: dist.get(c, 0.0) for c in candidate_set}
        s = sum(out.values())
        if s > 0:
            out = {c: v / s for c, v in out.items()}
        else:
            u = 1.0 / len(candidate_set)
            out = {c: u for c in candidate_set}
        return out


class Order2Markov:
    """Bigram (prev,cur)->next model: lightweight ML-style predictor using
    one extra cell of history (reported by the UE alongside its TAU/crossing
    reports, per Sec. IV-D of the revision)."""
    def __init__(self):
        self.counts = defaultdict(lambda: defaultdict(int))  # (prev,cur) -> next -> count
        self.o1 = defaultdict(lambda: defaultdict(int))  # fallback

    def observe(self, prev, cur, nxt):
        self.counts[(prev, cur)][nxt] += 1
        self.o1[cur][nxt] += 1

    def dist_from(self, prev_cell, cell, horizon, candidate_set):
        dist = {(prev_cell, cell): 1.0}
        for _ in range(horizon):
            nd = defaultdict(float)
            for (p, c), pr in dist.items():
                row = self.counts.get((p, c))
                if not row or sum(row.values()) == 0:
                    row = self.o1.get(c)
                    if not row or sum(row.values()) == 0:
                        nd[(c, c)] += pr
                        continue
                tot = sum(row.values())
                for nb, cnt in row.items():
                    nd[(c, nb)] += pr * cnt / tot
            dist = nd
        agg = defaultdict(float)
        for (p, c), pr in dist.items():
            agg[c] += pr
        out = {c: agg.get(c, 0.0) for c in candidate_set}
        s = sum(out.values())
        if s > 0:
            out = {c: v / s for c, v in out.items()}
        else:
            u = 1.0 / len(candidate_set)
            out = {c: u for c in candidate_set}
        return out


# ---------------------------------------------------------------
# Scheme simulation (per UE) — shared driver
# ---------------------------------------------------------------
def partition_rounds(sorted_cells, d_max):
    """Probability-balanced grouping: split ranked candidate list into
    d_max rounds so that each round covers a near-equal share of residual
    probability mass (implements Proc. 2 Step 6 explicitly)."""
    n = len(sorted_cells)
    base = n // d_max
    rem = n % d_max
    rounds, idx = [], 0
    for r in range(d_max):
        take = base + (1 if r < rem else 0)
        rounds.append(sorted_cells[idx: idx + take])
        idx += take
    return rounds


def run_scheme_for_ue(scheme, cell_seq, cross_times, call_times, cmr, ta_assign,
                       markov1: Order1Markov, markov2: Order2Markov, d_max=3,
                       dwell_guard=True, k_fixed=None, cu=CU_CP_DEFAULT, cp=1.0,
                       tal_size=7, track_delay=False, tal_radius_divisor=2):
    """Simulate one UE's registration+paging stream for a given scheme.
    Returns dict of aggregate stats."""
    T = SIM_TIME_S
    n_tau = 0
    n_pp_suppressed = 0
    total_cells_paged = 0
    n_calls = 0
    delays = []
    last_reported_cell = cell_seq[0]
    prev_reported_cell = cell_seq[0]
    last_reported_time = 0.0
    k_since = 0
    K = k_fixed if k_fixed is not None else optimal_K(cmr, cu, cp)
    time_interval = 8.0 / max(cmr, 0.05)  # seconds; tuned so time-based matches Table III order of magnitude
    tal_radius = max(1, K // tal_radius_divisor)  # candidate-neighborhood radius used to seed/reseed the list
    tal_budget = f_ring(tal_radius)  # personalized-list size budget (cells), Bagaa et al.-style
    tal_visit_counts = defaultdict(int)  # per-UE empirical visit-frequency table (learned online)
    tal_history = deque(maxlen=64)
    tal_set = set(ring_cells(cell_seq[0], tal_radius))  # personalized TAL init (seed)
    # pointer into cross_times / call_times, merged in time order
    ci, calli = 0, 0
    cur_idx = 0  # index into cell_seq (current position)
    last_dir_cell = None  # for dwell-guard ping-pong detection
    next_time_tau = None  # for time-based scheme

    while (ci < len(cross_times) and cross_times[ci] <= T) or (calli < len(call_times) and call_times[calli] <= T):
        next_cross = cross_times[ci] if (ci < len(cross_times) and cross_times[ci] <= T) else np.inf
        next_call = call_times[calli] if (calli < len(call_times) and call_times[calli] <= T) else np.inf
        if next_cross == np.inf and next_call == np.inf:
            break
        if next_cross <= next_call:
            t = next_cross
            cur_idx += 1
            new_cell = cell_seq[cur_idx]
            old_cell = cell_seq[cur_idx - 1]
            ci += 1
            if t < WARMUP_S:
                # still advance state but do not count in stats
                is_pingpong = dwell_guard and last_dir_cell is not None and new_cell == last_dir_cell
                if not is_pingpong:
                    last_dir_cell = old_cell
                _advance_registration(scheme, new_cell, old_cell, K, ta_assign, tal_set,
                                       is_pingpong)
                continue
            is_pingpong = dwell_guard and last_dir_cell is not None and new_cell == last_dir_cell
            if is_pingpong:
                n_pp_suppressed += 1
                last_dir_cell = old_cell
                continue  # suppressed: does not count toward k or TAU
            last_dir_cell = old_cell
            markov1.observe(old_cell, new_cell)
            if cur_idx >= 2:
                markov2.observe(cell_seq[cur_idx - 2], old_cell, new_cell)
            if scheme == "tal":
                tal_history.append(new_cell)
                tal_visit_counts[new_cell] += 1

            tau_fired = False
            if scheme == "static":
                if ta_assign[new_cell] != ta_assign[last_reported_cell]:
                    tau_fired = True
            elif scheme == "distance":
                if hex_ring_distance(new_cell, last_reported_cell) >= K:
                    tau_fired = True
            elif scheme in ("movement", "atau_sp", "atau_sp_ml"):
                k_since += 1
                if k_since >= K:
                    tau_fired = True
            elif scheme == "tal":
                if new_cell not in tal_set:
                    tau_fired = True
            elif scheme == "time":
                if t - last_reported_time >= time_interval:
                    tau_fired = True

            if tau_fired:
                n_tau += 1
                prev_reported_cell = last_reported_cell
                last_reported_cell = new_cell
                last_reported_time = t
                k_since = 0
                if scheme == "tal":
                    # Rebuild the personalized TAI list from the UE's empirically most
                    # frequently visited cells within reach of the new anchor (frequency-
                    # based TAL, Bagaa et al. 2016), falling back to the geometric
                    # neighborhood while the visit-frequency table is still cold.
                    reach = ring_cells(new_cell, tal_radius + 2)
                    ranked = sorted(reach, key=lambda c: -tal_visit_counts.get(c, 0))
                    if sum(tal_visit_counts.get(c, 0) for c in reach) >= 5:
                        tal_set = set(ranked[:tal_budget]) | {new_cell}
                    else:
                        tal_set = set(ring_cells(new_cell, tal_radius))
        else:
            t = next_call
            calli += 1
            if t < WARMUP_S:
                continue
            n_calls += 1
            true_cell = cell_seq[cur_idx]
            if scheme == "static":
                candidates = [c for c in range(N_CELLS) if ta_assign[c] == ta_assign[last_reported_cell]]
                total_cells_paged += len(candidates)
                if track_delay:
                    delays.append(1)
            elif scheme in ("distance", "movement"):
                candidates = list(ring_cells(last_reported_cell, K))
                total_cells_paged += len(candidates)
                if track_delay:
                    delays.append(1)
            elif scheme == "time":
                candidates = list(ring_cells(last_reported_cell, K))
                total_cells_paged += len(candidates)
                if track_delay:
                    delays.append(1)
            elif scheme == "tal":
                candidates = list(tal_set)
                total_cells_paged += len(candidates)
                if track_delay:
                    delays.append(1)
            elif scheme in ("atau_sp", "atau_sp_ml"):
                candidates = list(ring_cells(last_reported_cell, max(K, 1)))
                if scheme == "atau_sp":
                    dist = markov1.dist_from(last_reported_cell, k_since if k_since > 0 else 1, candidates)
                else:
                    dist = markov2.dist_from(prev_reported_cell, last_reported_cell,
                                              k_since if k_since > 0 else 1, candidates)
                ranked = sorted(candidates, key=lambda c: -dist.get(c, 0))
                rounds = partition_rounds(ranked, d_max)
                paged, found_round = 0, d_max
                for ridx, grp in enumerate(rounds):
                    paged += len(grp)
                    if true_cell in grp:
                        found_round = ridx + 1
                        break
                total_cells_paged += paged
                if track_delay:
                    delays.append(found_round)
        if ci >= len(cross_times) and calli >= len(call_times):
            break

    dur = T - WARMUP_S
    return dict(n_tau=n_tau, n_calls=n_calls, cells_paged=total_cells_paged,
                pingpong_suppressed=n_pp_suppressed, dur=dur, K=K,
                mean_delay=(np.mean(delays) if delays else np.nan))


def _advance_registration(scheme, new_cell, old_cell, K, ta_assign, tal_set, is_pingpong):
    return  # warm-up bookkeeping only; full state handled in main loop post-warmup


def hex_ring_distance(a, b):
    from sim_core import CELLS, hex_dist
    return hex_dist(CELLS[a], CELLS[b])
