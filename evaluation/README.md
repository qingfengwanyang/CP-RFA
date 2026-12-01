# Evaluation and reproducibility

This directory collects the committed experiment results and their table-to-script
mapping. The heavy evaluation scripts and the frozen server-side runs are not
re-executed for this release; the committed files are the already-verified
outputs.

## Result files

- `data/cp_rfa/` — CP-RFA paper results (Table 2–7 raw CSVs/JSON).
- `data/external/` — external-baseline results (success / common-subset metrics,
  failures, run status).
- `tables/` — LaTeX tables referenced by the paper.

## Table → script → result mapping

| Paper | Metric | Evaluation entry (server) | Result |
|---|---|---|---|
| Table 1 | anonymization on common subsets | `scripts/k1v3_supp_gpu.py`, `scripts/build_table1_csrf.py` | `data/external/common_subset_metrics.csv` |
| Table 2 | cross-recognizer identity | `scripts/k1v3_p1_final.py`, `scripts/recompute_official_metrics.py` | `data/cp_rfa/P1_LINKABILITY.csv` + P1 main metrics |
| Table 3 | recovery quality | `scripts/k1v3_p1_final.py`, `scripts/k1v3_supp_gpu.py` | `data/external/common_subset_metrics.csv` |
| Table 4 | credential verification | `scripts/eval_security_suite.py`, `scripts/security_protocol_checks.py` | `data/cp_rfa/N10_SECURITY_EVIDENCE_MATRIX.csv` |
| Table 5 | component ablation | `scripts/component_ablation.py`, `scripts/sidecar_ablation.py` | `data/cp_rfa/N11_SIGNIFICANCE_TESTS.csv` |
| Table 6 | storage | `scripts/equal_byte_fair.py` | `data/cp_rfa/N03_*.csv` |
| Table 7 | latency | `scripts/eval_system_benchmark.py` | `data/cp_rfa/N08_*.csv` |
| Sidecar grid (Fig. 5) | grid ablation | `scripts/eval_sidecar_grid_ablation.py` | `data/cp_rfa/N04_GRID_SUMMARY.csv` |

The full evaluation entry scripts live in the frozen server project
`chaos-simswap-v4/scripts/` and depend on the server environment; they are not
bundled here. See `docs/REPRODUCIBILITY.md` for the environment and the exact
frozen-server paths.

## Completeness rules

- Completion counts (996 / 400 / 916 / 852) keep failed inputs in the planned
  denominator; failures are not scored as zero similarity.
- Paired comparisons use the all-method common subsets (921 / 390 / 896 / 838).
- LFW main results use identity-level means; the other datasets and the external
  comparison tables use image-level means.
- No experiment result in this directory was re-generated for this release; all
  files are copies of the previously verified outputs.
