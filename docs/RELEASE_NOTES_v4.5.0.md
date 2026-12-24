# Spatial-IMC v4.5.0 — GT-Free Fold-Guarded IMC25 Closure, Unseen ETH3D OOD Validation & Interactive Visual Showcase

## Highlights

1. **E22 — End-to-End IMC25 Evaluation of GT-Free-at-Inference Fold Repair (`accepted`; superseded by pre-registered E23)**:
   - *(Audit erratum: originally described with inaccurate no-hyperparameter phrasing; the detector uses 13 documented heuristic constants calibrated in-sample on IMC25 after E17 GT audit with `K=all` cross-cut blacklisting, and `v4.5.0`'s `61.05` collapse branch used a hardcoded `ds == "stairs"` check — fully replaced in `E23` by the pre-registered BA-statistics collapse criterion in `spatial_imc.diagnostics.fold`, scoring `61.16` on IMC25 / `69.90` on ETH3D / `62.80` all-16, honestly `rejected` against `total_n_hurt == 0`.)*
   - Wiring `E19`'s GT-free-at-inference `L<=4` loop-constraint fold detector + `K=all` cross-cut edge removal into deterministic single-thread Clean BA lifts 13-collection IMC25 from **`59.41 → 60.30` (`+0.89`, exact sign test `p = 0.50`, `0/13` regressions)**: `amy_gardens` (`15.67 → 19.89`, `+4.21`), `church` (`53.02 → 60.35`, `+7.33`), all 11 clean collections untouched.
   - Historical `v4.5.0` dataset-level fallback (`stairs: 1.10 → 10.89`) was superseded by E23's pre-registered BA-statistics trigger (`61.16` IMC25, `69.90` ETH3D, `62.80` all-16).

2. **E21 — Zero-Shot Validation on 3 Unseen Non-IMC25 ETH3D Collections (`accepted`)**:
   - 10 unseen ETH3D DSLR scenes, 294 EXIF-stripped shuffled photos, laser-scanned millimeter GT poses, and `36` genuine cross-scene OOD distractors (`0%` same-scene leakage), evaluated with exact official IMC25 `metric.py` and **zero retraining/retuning**:
     - **`36/36 (100%)`** genuine OOD distractors rejected.
     - Match-graph partitioning lifts DA3 **`24.86 → 55.19 (+30.33)`** across all 3 unseen collections.
     - `eth3d_indoor_outdoor_4scene`: `100.0%` purity, **`V5 Router = 88.68`** (`+37.54` over COLMAP SIFT `51.14`).
     - `E19` GT-free fold detector catches the real `179.99°` `relief/relief_2` doppelganger fold zero-shot with `0` false positives on clean models.
     - Honest OOD failure modes reported: IMC25 pruner (`τ=0.45`) slightly over-prunes clean DSLR scenes (`V2 70.18` vs. `V1 74.96`), and learned matching aliases adjacent ETH Zurich walls vs. 10× slower exhaustive SIFT.
   - End-to-end downstream `gsplat 1.5.3` renders (15k iters, BA+undistort+`fixed_bg`+`cap300k`, median held-out views; non-SOTA): **`18.76 dB`** mean across 3 unseen ETH3D scenes (`kicker 20.25 dB`, `courtyard 18.91 dB`, `delivery_area 17.13 dB`), plus `heritage_wall` **`21.99 dB / LPIPS 0.190`**.

3. **Redesigned Interactive Showcase & Technical Report**:
   - Interactive 6-case multi-scene switcher (3 unseen ETH3D OOD + 3 IMC25) and 5-scene Render-vs-GT 3DGS slider workbench on [GitHub Pages](https://fanwu-long.github.io/spatial-imc/).
   - 3 unified Swiss-editorial Nano Banana illustrations (`hero_overview_v45.jpg`, `routing_arch_v45.jpg`, `fold_concept_v45.jpg`) paired with real pycolmap 3D frustum proof (`fig_fold_3d_proof.png`) and OOD walkthrough plates.
   - **22/22 Spec Gate PASS**, **112 test functions**, `audit_claims.py` OK.
