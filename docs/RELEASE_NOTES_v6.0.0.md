# Spatial-IMC v6.0.0

CVPR-ready release addressing three view-graph topology failures in multi-scene 3D reconstruction across **28 multi-scene collections (3,339 images)** plus **5 blind VisymScenes test sites**, backed by **43/43 SHA-256 & JSON-pointer Spec Gate ledgers** (`E01`–`E32b`) and **155 unit tests**.

## Highlights

1. **Drop-Set Clique-Contamination Guard (`E31` / `E31b`, `accepted` 5/5 gates)**
   - Production `--prune-mode clique_guard` (`spatial_imc/graph_ml/edge_pruner.py`, wired through CLI, FastAPI, and `OrchestratorConfig`) measures the fraction `f_clq` of proposed dropped edges embedded inside dense triangles (`Jaccard >= 0.25`, `common_neighbors >= 3`) in **`1.125 ms`** median CPU time (`max 6.75 ms`).
   - Lifts **IMC25 strict 13-fold LODO BA** from `59.41 → 61.68` (`+2.27` vs V2, `+3.75` vs V1; 12/13 folds pick `tau_clq=0.45`; flat plateau `[0.40, 0.55]`), retrospective **Ext-12** by `+4.41` (`72.36 → 76.77`, `10/0/2`, exact sign test `p=0.00195`; pure hardware-GT E29 `69.03 → 75.73`, `+6.70`), and **All-25** by `+3.34` (`65.63 → 68.97`, `p=0.00052`).

2. **Strictly Blind Zero-Overlap 6-Scene Tanks & Temples Benchmark (`E32` / `e32-prereg`, laser-aligned SfM poses from TnT official `COLMAP_SfM.log`, `rejected` 3/5 gates)**
   - Downloaded and executed strictly after immutable pre-registration tag [`e32-prereg`](https://github.com/Fanwu-long/spatial-imc/releases/tag/e32-prereg) across 6 previously untouched Tanks & Temples scenes (`Church`, `Courthouse`, `Meeting Room`, `Barn`, `Caterpillar`, `Ignatius`; 3 collections, 252 images, 36 disjoint non-TnT singleton OOD distractors, 0 EXIF bytes; reference poses are laser-aligned SfM poses from TnT official `COLMAP_SfM.log`, distinct from E29's pure hardware MoCap/KinectFusion GT). Coordinate-frame audits confirm GT-vs-GT `= 100.00` (3/3) and non-folded V1 BA median rotation error `0.16°–1.00°`.
   - **Partitioning passes 3/3 solver gates by `2.5×–4.5×` margin**: GLOMAP 1.2.0 `32.79 → 70.53 (+37.74)`, DA3 `12.08 → 80.05 (+67.97)`, $\pi^3$ `39.81 → 94.16 (+54.36)`, VGGT-1B `30.76 → 70.27 (+39.52)` (**15/15** external partitioning wins across all 4 external suites).
   - **Blind fold catch & repair**: Both symmetric architectural scenes folded under BA (`Church` `10/34`, `Meeting Room` `16/36` @ `179.36°`). Stage-1+Surgical DPP `@0.5` caught 2/2 zero-shot and eliminated both to `n_bad=0`, reaching **`94.22`** vs. Naive Exhaustive DPP `@0.5` **`94.57`** (`church+courthouse 78.34 → 82.67`, `meetingrm+barn 84.46 → 100.00`; reproducing `@0.5 > @0.8` sensitivity: `94.22` vs `92.59`).
   - **Transparent gate failures (`rejected`)**: (a) Clique-Guard skipped 3/3 sets (`f_clq = 0.85–0.93`) and trailed V2 by `-0.61` (`87.60` vs `88.21`) due to `meetingrm+barn` prior to Stage-2 Surgical DPP (`100.00`); (b) Stage-1 false-triggered on `3/4` clean $360^\circ$ TnT orbit sub-models (`Courthouse`, `Barn`, $0.17^\circ$-clean `Caterpillar`) because unpruned opposite-side aliases remained in `database.db`, reducing real blind Surgical DPP speedup to **`1.21×`** (`1,967/2,358 = 83.4%` edges scored, `758.1 s vs. 914.5 s` Naive GPU), with `0.00` accuracy drop (`caterpillar+ignatius 100.00 → 100.00`).

3. **Observability Boundary Analysis & CVPR Manuscript (`v6.0.0`)**
   - Formal 2-way vs $k$-way ($k \in \{3,4,5\}$) BA-vs-$E$ spectral audit (`benchmarks/routing_study/nway_observability_audit.json`) proving collapsed $N$-way VisymScenes manifolds (`siteSTR0010/26/28`, gaps `0.8°–10.9°`) are spectrally indistinguishable from clean controls (`fbk_vineyard 10.5°`) without pre-BA visual/3D cues.
   - Downstream 3DGS ablations moved out of the CVPR PDF to `docs/RESULTS.md`; PDF compiles cleanly with 0 warnings and 0 overfull boxes.

## Verification
- `ruff check spatial_imc research tests scripts`: **0 warnings** (23 rules)
- Web-only `python scripts/run_ci.py`: **exit 0** (`155` test functions, `43/43` Spec Gate PASS, `[AUDIT_CLAIMS] OK`, README link check OK)
- `python scripts/run_smoke.py`: `{"ok": true}`
- `python -m build` + `twine check dist/*`: clean sdist + wheel (excludes `research/`)
