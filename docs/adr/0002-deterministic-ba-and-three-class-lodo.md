# ADR-0002: Deterministic Canonical BA, 3-Class LODO Labels & Split Reporting Tables

- **Status**: Accepted (v3.8.1)
- **Date**: 2026-12-20

## Context

Two statistical-rigor flaws surfaced during code-level review:
1. **Multithreaded BA variance**: Running COLMAP BA with `num_threads=8` produced two valid scores for `ETs` (`57.53` vs `64.94` — a `7.41`-point swing), exceeding the entire 4-scene macro gain (`43.80 -> 47.48`, `+3.68`).
2. **2-class LODO label coercion**: `gt_map.get(name, "outliers")` coerced both missing-GT edges and `outlier <-> outlier` edges into class `0` (`cross_scene`). That artificially inflated negative counts with non-doppelganger pairs and depressed `dioscuri`/`lizard_pond` ROC-AUC below random.
3. **Conflated metrics**: Path A reuses BA poses verbatim, so IMC25 pose accuracy is identical between `clean_ba` and `v38_routed` on 3 of 4 scenes.

## Decision

1. **Deterministic canonical default**: `run_pruned_sfm_from_db` defaults to `num_threads=1` with fixed seed (`42`); higher thread counts are opt-in for throughput (`--fast-threads`). `scripts/measure_ba_variance.py` explicitly quantifies `n=5` variance (`mean ± std`, min/max range) in `benchmarks/foundation_4gen/ba_variance_audit.json`.
2. **3-class LODO labeling**: `scripts/run_13scene_monotone_lodo.py` labels `same_scene=1` when both images share a known non-outlier scene, `cross_scene=0` when both belong to distinct known non-outlier scenes, and **drops `unknown` / outlier / missing-GT edges** while reporting `n_unknown_edges_dropped` and `unknown_edge_rate`.
3. **Honest headline metrics**: Report `macro_ds_roc_auc`, **`macro_ds_roc_auc_min30neg`** (datasets with ≥30 true cross-scene negatives), and 1,000-resample bootstrap 95% CIs alongside pooled ROC.
4. **Split reporting**: Separate **Table A (pose accuracy — IMC25)** from **Table B (dense geometry, normals, VRAM, wall time)** so Path A densification value is never conflated with pose deltas.

## Consequences

- **Positive**: Headline numbers become auditable against measured noise floors; label hygiene exposed that 285 unknown/outlier edges (`1.43%`) were distorting prior pruner diagnostics (`dioscuri 0.49 -> 0.98`, `lizard_pond 0.44 -> 0.93`).
- **Honest limit**: On hard datasets with ≥30 true cross-scene negatives (`fbk_vineyard`, `haiper`, `stairs`), pure 5-D geometry+topology ROC averages `0.6073`, proving visual/confidence features must be persisted from the matcher DB before further accuracy claims.
