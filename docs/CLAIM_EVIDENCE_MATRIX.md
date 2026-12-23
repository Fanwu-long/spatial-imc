# Claim–Evidence Matrix (`v4.3.1`)

Every headline claim in the title, abstract, technical report, project page, and README maps directly to an immutable benchmark JSON pointer verified automatically by [`tests/test_claim_evidence_matrix.py`](../tests/test_claim_evidence_matrix.py) and [`scripts/audit_claims.py`](../scripts/audit_claims.py).

| Claim | JSON File | JSON Pointer | Value | 95% CI | Generator Script | LODO |
|---|---|---|---:|---|---|---|
| Clean BA macro IMC25 (strongest deployable baseline) | `benchmarks/routing_study/e09_routing_study.json` | `/macro_imc25/V2_clean_ba` | `59.4082` | — | `scripts/run_routing_study.py` | No |
| Unpruned ALIKED+LG BA macro IMC25 (V1) | `benchmarks/routing_study/e09_routing_study.json` | `/macro_imc25/V1_unpruned_ba` | `57.9359` | — | `scripts/run_routing_study.py` | No |
| Legacy COLMAP SIFT macro IMC25 (V0) | `benchmarks/routing_study/e09_routing_study.json` | `/macro_imc25/V0_colmap_sift` | `51.5452` | — | `scripts/run_routing_study.py` | No |
| Naive unpartitioned DA3 macro IMC25 (V3, 7 zeros) | `benchmarks/routing_study/e09_routing_study.json` | `/macro_imc25/V3_naive_da3` | `4.7755` | — | `scripts/run_routing_study.py` | No |
| Partition + DA3 macro IMC25 (V4) | `benchmarks/routing_study/e09_routing_study.json` | `/macro_imc25/V4_always_fm` | `23.0609` | — | `scripts/run_routing_study.py` | No |
| Router macro IMC25 (V5, in-sample) | `benchmarks/routing_study/e09_routing_study.json` | `/macro_imc25/V5_router` | `58.4675` | — | `scripts/run_routing_study.py` | No |
| Router vs. Clean BA delta & 95% CI (spans zero) | `benchmarks/routing_study/e09_routing_study.json` | `/router_vs_clean_ba_delta_mean` | `-0.9408` | `[-3.50, +1.48]` | `scripts/run_routing_study.py` | No |
| Router-LODO macro IMC25 (smallest tie-break) | `benchmarks/routing_study/e09_routing_study.json` | `/router_lodo/macro_imc25` | `57.6997` | — | `scripts/run_routing_study.py --threshold-lodo` | Yes |
| Oracle macro IMC25 (V6, same partition) | `benchmarks/routing_study/e09_routing_study.json` | `/macro_imc25/V6_oracle` | `58.8405` | — | `scripts/run_routing_study.py` | No |
| Sole rule != oracle disagreement (`church` regret) | `benchmarks/routing_study/e09_routing_study.json` | `/routing/max_regret_imc25` | `4.8496` | — | `scripts/case_study_church.py` | No |
| Ex-post 2-backend joint ceiling `max(V2, V6)` (E12) | `benchmarks/routing_study/e12_joint_candidate.json` | `/joint_oracle_macro_imc25` | `60.5345` | `[0.00, +3.00]` | `scripts/run_joint_oracle.py --gate` | No |
| Dataset-level gate LODO decision stump (E12) | `benchmarks/routing_study/e12_joint_candidate.json` | `/gate_lodo/decision_stump/macro_imc25` | `59.4082` | — | `scripts/run_joint_oracle.py --gate` | Yes |
| DA3 chunked unpartitioned macro (E10, 13/13 ok) | `benchmarks/routing_study/e10_external_baselines.json` | `/macros/da3_chunked_unpartitioned/macro_all_with_null_as_zero` | `15.7552` | — | `scripts/run_external_baselines.py` | No |
| GLOMAP 1.2.0 E09-partitioned macro (E10, 13/13 ok) | `benchmarks/routing_study/e10_external_baselines.json` | `/macros/glomap_partitioned_clean/macro_all_with_null_as_zero` | `44.1822` | — | `scripts/run_external_baselines.py` | No |
| DA3-LARGE 5-set V4 macro (E10 extension) | `benchmarks/routing_study/e10_external_baselines.json` | `/da3_large_dual_candidate_5sets/macros/V4_da3_large` | `36.8834` | — | `scripts/run_da3_large_dual.py` | No |
| Monotone GBDT 14-D pooled ROC-AUC (E11, rejected) | `benchmarks/cluster_13scenes/monotone_gbdt_vs_logreg.json` | `/gbdt_14d_monotone/pooled_roc_auc` | `0.9364` | `[0.9296, 0.9425]` | `scripts/run_13scene_monotone_lodo.py --compare-gbdt` | Yes |
| Shipped 5-D monotone logreg pooled ROC-AUC (E11) | `benchmarks/cluster_13scenes/monotone_gbdt_vs_logreg.json` | `/logreg_5d/pooled_roc_auc` | `0.9447` | `[0.9405, 0.9490]` | `scripts/run_13scene_monotone_lodo.py --compare-gbdt` | Yes |
| 3DGS v2 equal-budget mean PSNR delta (E08b, pilot) | `benchmarks/routing_study/e08b_gsplat_showcase.json` | `/v2_protocol/mean_psnr_delta_db` | `1.85` | — | `scripts/train_gsplat_compare.py` | No |
| 3DGS v2 equal-budget Clean LPIPS (E08b, alex) | `benchmarks/routing_study/e08b_gsplat_showcase.json` | `/v2_protocol/mean_clean_lpips` | `0.6284` | — | `scripts/train_gsplat_compare.py` | No |
| Partition unlocks DA3 delta `V4 - V3` (E13, feasibility incl. 7 zeros) | `benchmarks/routing_study/e13_three_backend_and_wins.json` | `/positive_contributions/partition_unlocks_da3/delta_mean` | `18.2854` | `[+11.11, +25.20]` | `scripts/run_three_backend_study.py` | No |
| Partition unlocks DA3, resource-matched `V4 - da3_chunked` (E13) | `benchmarks/routing_study/e13_three_backend_and_wins.json` | `/positive_contributions/partition_unlocks_da3_resource_matched/delta_mean` | `7.3057` | `[+2.00, +13.35]` | `scripts/run_three_backend_study.py` | No |
| DA3-LARGE 13-set V4 macro (E10 extension) | `benchmarks/routing_study/e10_external_baselines.json` | `/da3_large_all13_partitioned/macros/V4_da3_large` | `34.2364` | — | `scripts/run_da3_large_all13.py` | No |
| DA3-LARGE 13-set V5 Router macro (E10 extension) | `benchmarks/routing_study/e10_external_baselines.json` | `/da3_large_all13_partitioned/macros/V5_router_da3_large` | `58.8518` | `[-3.41, +2.78]` | `scripts/run_da3_large_all13.py` | No |
| Partition unlocks GLOMAP 1.2.0 delta (E13) | `benchmarks/routing_study/e13_three_backend_and_wins.json` | `/positive_contributions/partition_unlocks_glomap/delta_mean` | `15.3026` | `[+4.59, +26.16]` | `scripts/run_three_backend_study.py` | No |
| Ex-post 3-backend oracle macro (E13) | `benchmarks/routing_study/e13_three_backend_and_wins.json` | `/three_backend_oracle/macro_imc25` | `60.7521` | `[0.00, +3.28]` | `scripts/run_three_backend_study.py` | No |
| Threshold `tau=0.30` 3-set recovery mean (E13) | `benchmarks/routing_study/e13_three_backend_and_wins.json` | `/threshold_ablation/tradeoff_summary/0.30/overpruned_3set_mean_delta_vs_t045` | `5.1497` | — | `scripts/run_three_backend_study.py --ablate-threshold` | No |
| Non-IMC25 ETH3D sanity check weighted purity (E14, n=79) | `benchmarks/routing_study/e14_external_validity.json` | `/partition_and_routing/weighted_purity` | `0.8947` | — | `scripts/run_external_validity.py` | No |
| Verified Sim(3) re-merging LODO macro (E15) | `benchmarks/routing_study/e15_cluster_merge.json` | `/macros/V_merge_lodo` | `58.8311` | — | `scripts/run_cluster_merge_study.py` | Yes |
| Verified Sim(3) re-merging delta vs. V4b (E15) | `benchmarks/routing_study/e15_cluster_merge.json` | `/lodo_vs_v4b_delta_mean` | `1.1169` | `[0.00, +2.46]` | `scripts/run_cluster_merge_study.py` | Yes |
| Rescued Clean BA 5-set mean delta vs. V2 (E15) | `benchmarks/routing_study/e15_cluster_merge.json` | `/fragmented_5_mean_delta_vs_v2_clean_ba` | `0.8075` | — | `scripts/run_cluster_merge_study.py` | Yes |
| Cross-BA-model Sim(3) in-sample macro (E16, ablation) | `benchmarks/routing_study/e16_cross_model_merge.json` | `/macros/E16_track_a_in_sample_sim3` | `59.4869` | — | `scripts/run_e16_cross_model_merge.py` | No |
| Cross-BA-model Sim(3) no-transform ablation (E16) | `benchmarks/routing_study/e16_cross_model_merge.json` | `/macros/E16_track_a_in_sample_nosim3` | `58.8311` | — | `scripts/run_e16_cross_model_merge.py` | No |
| Cross-BA-model Sim(3) strict LODO macro (E16, rejected) | `benchmarks/routing_study/e16_cross_model_merge.json` | `/macros/E16_track_a_lodo_sim3` | `58.8311` | `[0.00, 0.00]` | `scripts/run_e16_cross_model_merge.py` | Yes |
| E18 3DGS A0 da3_unposed 2-scene mean PSNR (3 seeds) | `benchmarks/routing_study/e17_gsplat_ablation.json` | `/macros/mean_A0_psnr_db` | `11.9377` | — | `scripts/run_e17_gsplat_ablation.py` | No |
| E18 3DGS A4 full stack 2-scene mean PSNR (rejected) | `benchmarks/routing_study/e17_gsplat_ablation.json` | `/macros/mean_A4_psnr_db` | `13.3712` | — | `scripts/run_e17_gsplat_ablation.py` | No |
| E18 3DGS A4 minus A0 delta PSNR (20 paired views) | `benchmarks/routing_study/e17_gsplat_ablation.json` | `/paired_bootstrap/A4_minus_A0_fountain_baalshamin/delta_mean_db` | `1.4335` | `[+0.43, +2.64]` | `scripts/run_e17_gsplat_ablation.py` | No |
| E18 3DGS A4 minus no-depth delta PSNR (ablation) | `benchmarks/routing_study/e17_gsplat_ablation.json` | `/paired_bootstrap/A4_minus_A4_no_depth_all3/delta_mean_db` | `0.1681` | `[-0.39, +0.69]` | `scripts/run_e17_gsplat_ablation.py` | No |
| E19 GT-free fold detector: folded datasets flagged (2/13, 0 FP) | `benchmarks/routing_study/fold_audit.json` | `/n_folded_datasets_detected` | `2` | — | `scripts/detect_pose_fold.py` | No |
| E19 `amy_gardens` predicted folded views (19/19 TP, 0 FP) | `benchmarks/routing_study/fold_audit.json` | `/per_dataset/amy_gardens/n_folded_pred` | `19` | — | `scripts/detect_pose_fold.py` | No |
| E19 `church` predicted folded views (20/20 TP, 2 FP) | `benchmarks/routing_study/fold_audit.json` | `/per_dataset/imc2023_theather_imc2024_church/n_folded_pred` | `22` | — | `scripts/detect_pose_fold.py` | No |
| E19 `amy_gardens` split repair max `n_bad` (PASS <= 2) | `benchmarks/routing_study/fold_repair.json` | `/per_dataset/amy_gardens/repairs/split/max_n_bad_after` | `0` | — | `scripts/repair_fold.py` | No |
| E19 `amy_gardens` blacklist K=1 `n_bad` (PASS <= 2) | `benchmarks/routing_study/fold_repair.json` | `/per_dataset/amy_gardens/repairs/blacklist_k_sweep/0/top_gt_audit/n_bad_images` | `0` | — | `scripts/repair_fold.py` | No |
| E19 `church` split repair max `n_bad` (PASS <= 2) | `benchmarks/routing_study/fold_repair.json` | `/per_dataset/imc2023_theather_imc2024_church/repairs/split/max_n_bad_after` | `2` | — | `scripts/repair_fold.py` | No |
| E19 `church` blacklist K=261 `n_bad` (2-hop bridges) | `benchmarks/routing_study/fold_repair.json` | `/per_dataset/imc2023_theather_imc2024_church/repairs/blacklist_k_sweep/6/top_gt_audit/n_bad_images` | `21` | — | `scripts/repair_fold.py` | No |
| E19 `church` m0-only blacklist largest-model `n_bad` (3 bridge views removed) | `benchmarks/routing_study/fold_repair.json` | `/per_dataset/imc2023_theather_imc2024_church/repairs/blacklist_m0_only_2hop_removed/top_n_bad_images` | `0` | — | `scripts/repair_fold.py` | No |
