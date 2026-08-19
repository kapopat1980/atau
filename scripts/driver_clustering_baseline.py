"""
Clustering-based tracking-area baseline (Priority-1 / Section 2.3 item
requested in review: "clustering-based methods... potential competitor").

This is a network-wide *static* partition, like the Static baseline, but
built from real aggregate mobility flow (a learned, network-wide
cell-to-cell crossing-count matrix) rather than raw hex-cell contiguity,
in the spirit of the inter-cell-mobility-clustering literature cited as
[10] in the paper. It differs from TAL (Section IV-D), which is a
per-UE personalized list; this is a single partition shared by all UEs,
directly comparable to Static.

We learn the flow matrix from a bootstrap run of the simulator itself
(a network operator would learn it from real handover statistics), then
cluster, then re-run the comparison using the *same* "static"
registration/paging code path with the clustered partition substituted
for the geometric one.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, json, time
from sim_core import (CELLS, N_CELLS, NEIGHBORS, partition_tracking_areas,
                       cluster_tracking_areas, learn_flow_matrix, seed_from)
from sim_schemes import (build_population, simulate_population_crossings, Order1Markov,
                          Order2Markov, run_scheme_for_ue, CU_CP_DEFAULT)


def bootstrap_flow_matrix(n_ue=200, cmr_nominal=1.0, sigma=0.6, speed=10.0, mobility="RWP"):
    """A larger, independent bootstrap population used only to learn the
    flow matrix, kept separate from the evaluation population/seeds below
    so the clustering isn't fit and evaluated on the same random draw."""
    rng = np.random.default_rng(seed_from("cluster_bootstrap"))
    cmr, lam_m, lam_c = build_population(rng, n_ue, cmr_nominal, sigma, speed, mobility)
    cell_seqs, _ = simulate_population_crossings(rng, n_ue, lam_m, mobility)
    return learn_flow_matrix(cell_seqs, N_CELLS)


def run_comparison(ta_assign_geo, ta_assign_cluster, n_ue=100, n_reps=15, cmr_nominal=1.0,
                    sigma=0.6, speed=10.0, mobility="RWP", d_max=3):
    schemes = {"static": ta_assign_geo, "cluster_static": ta_assign_cluster,
               "atau_sp": None, "atau_sp_ml": None, "tal": None}
    out = {s: {"tau": [], "paged": []} for s in schemes}
    for rep in range(n_reps):
        rng = np.random.default_rng(seed_from("cluster_eval", rep))
        cmr, lam_m, lam_c = build_population(rng, n_ue, cmr_nominal, sigma, speed, mobility)
        cell_seqs, cross_times = simulate_population_crossings(rng, n_ue, lam_m, mobility)
        call_times = [np.cumsum(rng.exponential(1.0 / max(lc, 1e-6), size=max(20, int(lc * 1200 * 1.5) + 10)))
                      for lc in lam_c]
        call_times = [ct[ct <= 1200.0] for ct in call_times]
        for label, ta_assign in schemes.items():
            run_scheme = "static" if label == "cluster_static" else label
            m1 = Order1Markov(); m2 = Order2Markov()
            tau_t = paged_t = 0
            for i in range(n_ue):
                res = run_scheme_for_ue(run_scheme, cell_seqs[i], cross_times[i], call_times[i],
                                         cmr[i], ta_assign if ta_assign is not None else ta_assign_geo,
                                         m1, m2, d_max=d_max, dwell_guard=True, cu=CU_CP_DEFAULT, cp=1.0)
                tau_t += res["n_tau"]; paged_t += res["cells_paged"]
            out[label]["tau"].append(tau_t)
            out[label]["paged"].append(paged_t)
    return out


if __name__ == "__main__":
    t0 = time.time()
    print("bootstrapping flow matrix...")
    W = bootstrap_flow_matrix()

    results = {}
    for ta_size in (5, 12, 18, 37):
        ta_geo = partition_tracking_areas(CELLS, NEIGHBORS, ta_size)
        ta_cluster = cluster_tracking_areas(CELLS, NEIGHBORS, W, ta_size)
        n_geo = len(set(ta_geo)); n_cluster = len(set(ta_cluster))
        print(f"ta_size={ta_size}: geo areas={n_geo}, cluster areas={n_cluster}")
        results[ta_size] = run_comparison(ta_geo, ta_cluster)
        print(f"  done t={time.time()-t0:.1f}s")

    with open(os.path.join(os.path.dirname(__file__), "..", "results", "results_clustering_baseline.json"), "w") as f:
        json.dump(results, f)
    print("saved results_clustering_baseline.json")
