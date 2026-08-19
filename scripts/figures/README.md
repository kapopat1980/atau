# Figure generation

The figures in `figures/` were produced from the JSON files in `results/`
using short matplotlib scripts run interactively during the revision.
`make_all_figures.py` in this directory reconstructs all of them from the
result files in one pass; run it after regenerating `results/` with the
scripts in `scripts/`.
