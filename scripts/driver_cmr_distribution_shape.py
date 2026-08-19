"""
Sensitivity of total signaling cost to the shape of the per-UE CMR
heterogeneity distribution. The main paper fixes the log-normal shape
parameter sigma=0.6 throughout, chosen for comparability with the
original submission's baselines but not independently justified from
data. This driver sweeps sigma in {0.3, 0.6, 0.9, 1.2} (narrow to wide
heterogeneity) at fixed mean CMR=1, and additionally substitutes a
non-log-normal (uniform-in-log) distribution at matched spread as a
distribution-family check, not just a parameter check.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, json, time
from sim_core import CELLS, N_CELLS, NEIGHBORS, partition_tracking_areas, seed_from
from sim_schemes import (simulate_population_crossings, Order1Markov,
                          Order2Markov, run_scheme_for_ue, CU_CP_DEFAULT)

INTER_SITE_M = 500.0


def build_population_uniform_log(rng, n_ue, cmr_nominal, half_width_decades, speed, mobility):
    """Alternative distribution family: CMR drawn uniformly in log-space
    over [cmr_nominal * 10^-h, cmr_nominal * 10^h], matched in spread to
    a log-normal with a comparable sigma, rather than the log-normal
    family used elsewhere. Everything else mirrors build_population()."""
    log_cmr = rng.uniform(np.log10(cmr_nominal) - half_width_decades,
                           np.log10(cmr_nominal) + half_width_decades, size=n_ue)
    cmr = 10 ** log_cmr
    lam_m = np.full(n_ue, speed / INTER_SITE_M)
    lam_c = cmr * lam_m
    return cmr, lam_m, lam_c


def run_comparison(cmr_gen_fn, tag, n_ue=100, n_reps=15, ta_size=18, mobility="RWP", d_max=3):
    ta_assign = partition_tracking_areas(CELLS, NEIGHBORS, ta_size)
    schemes = ["static", "distance", "movement", "time", "atau_sp", "atau_sp_ml", "tal"]
    out = {s: {"tau": [], "paged": []} for s in schemes}
    for rep in range(n_reps):
        rng = np.random.default_rng(seed_from("cmr_shape", tag, rep))
        cmr, lam_m, lam_c = cmr_gen_fn(rng)
        cell_seqs, cross_times = simulate_population_crossings(rng, n_ue, lam_m, mobility)
        call_times = [np.cumsum(rng.exponential(1.0 / max(lc, 1e-6), size=max(20, int(lc * 1200 * 1.5) + 10)))
                      for lc in lam_c]
        call_times = [ct[ct <= 1200.0] for ct in call_times]
        for scheme in schemes:
            m1 = Order1Markov(); m2 = Order2Markov()
            tau_t = paged_t = 0
            for i in range(n_ue):
                res = run_scheme_for_ue(scheme, cell_seqs[i], cross_times[i], call_times[i],
                                         cmr[i], ta_assign, m1, m2, d_max=d_max, dwell_guard=True,
                                         cu=CU_CP_DEFAULT, cp=1.0)
                tau_t += res["n_tau"]; paged_t += res["cells_paged"]
            out[scheme]["tau"].append(tau_t)
            out[scheme]["paged"].append(paged_t)
    return out


if __name__ == "__main__":
    t0 = time.time()
    n_ue = 100
    results = {}

    for sigma in (0.3, 0.6, 0.9, 1.2):
        def gen(rng, sigma=sigma):
            cmr = rng.lognormal(mean=np.log(1.0), sigma=sigma, size=n_ue)
            lam_m = np.full(n_ue, 10.0 / INTER_SITE_M)
            lam_c = cmr * lam_m
            return cmr, lam_m, lam_c
        print(f"lognormal sigma={sigma}", flush=True)
        results[f"lognormal_sigma_{sigma}"] = run_comparison(gen, f"lognorm_{sigma}")
        print(f"  done t={time.time()-t0:.1f}s", flush=True)

    for hw in (0.3, 0.6):  # half-width in decades, roughly matched spread to sigma~0.6/1.2
        def gen(rng, hw=hw):
            return build_population_uniform_log(rng, n_ue, 1.0, hw, 10.0, "RWP")
        print(f"uniform-log half_width={hw}", flush=True)
        results[f"uniformlog_hw_{hw}"] = run_comparison(gen, f"uniflog_{hw}")
        print(f"  done t={time.time()-t0:.1f}s", flush=True)

    with open(os.path.join(os.path.dirname(__file__), "..", "results", "results_cmr_distribution_shape.json"), "w") as f:
        json.dump(results, f)
    print("saved results_cmr_distribution_shape.json")
