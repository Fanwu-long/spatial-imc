"""Automated claims-to-JSON audit gate (pure stdlib; runs in web-only CI).

Verifies that headline numbers cited in public docs match the authoritative benchmark
JSON files via JSON pointers, that banned stale strings do not reappear, that the
two READMEs and CHANGELOG agree on the latest release tag, and that summary citations
of Router (58.47) co-occur with Clean BA (59.41) and its paired 95% CI.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
from typing import Any

REPO = Path(__file__).resolve().parents[2]


def _ptr(doc: Any, pointer: str) -> Any:
    if not pointer or pointer == "/":
        return doc
    if not pointer.startswith("/"):
        raise ValueError(f"Invalid JSON pointer: {pointer!r}")
    cur = doc
    for raw in pointer[1:].split("/"):
        tok = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, list):
            cur = cur[int(tok)]
        elif isinstance(cur, dict):
            if tok not in cur:
                raise KeyError(f"Pointer {pointer!r} missing key {tok!r}")
            cur = cur[tok]
        else:
            raise TypeError(f"Cannot descend into {type(cur).__name__} at {pointer!r}")
    return cur


def _load_json(rel: str) -> dict[str, Any]:
    return json.loads((REPO / rel).read_text(encoding="utf-8"))


def _fmt2(val: Any) -> str:
    return f"{float(val):.2f}"


def _fmt4(val: Any) -> str:
    return f"{float(val):.4f}"


def check_claims(root: Path = REPO) -> list[str]:
    errors: list[str] = []

    e09 = json.loads((root / "benchmarks/routing_study/e09_routing_study.json").read_text(encoding="utf-8"))
    e10 = json.loads((root / "benchmarks/routing_study/e10_external_baselines.json").read_text(encoding="utf-8"))
    e12 = json.loads((root / "benchmarks/routing_study/e12_joint_candidate.json").read_text(encoding="utf-8"))
    e08b = json.loads((root / "benchmarks/routing_study/e08b_gsplat_showcase.json").read_text(encoding="utf-8"))
    e13_path = root / "benchmarks/routing_study/e13_three_backend_and_wins.json"
    e13 = json.loads(e13_path.read_text(encoding="utf-8")) if e13_path.is_file() else None
    e14_path = root / "benchmarks/routing_study/e14_external_validity.json"
    e14 = json.loads(e14_path.read_text(encoding="utf-8")) if e14_path.is_file() else None
    e15_path = root / "benchmarks/routing_study/e15_cluster_merge.json"
    e15 = json.loads(e15_path.read_text(encoding="utf-8")) if e15_path.is_file() else None
    e23_path = root / "benchmarks/routing_study/e23_collapse_and_fold_guard.json"
    e23 = json.loads(e23_path.read_text(encoding="utf-8")) if e23_path.is_file() else None
    e24_path = root / "benchmarks/routing_study/e24_external_validation.json"
    e24 = json.loads(e24_path.read_text(encoding="utf-8")) if e24_path.is_file() else None
    e25_path = root / "benchmarks/routing_study/e25_fold_bridge.json"
    e25 = json.loads(e25_path.read_text(encoding="utf-8")) if e25_path.is_file() else None
    e26_path = root / "benchmarks/routing_study/e26_selective_blacklist.json"
    e26 = json.loads(e26_path.read_text(encoding="utf-8")) if e26_path.is_file() else None
    e29_path = root / "benchmarks/routing_study/e29_hardware_gt.json"
    e29 = json.loads(e29_path.read_text(encoding="utf-8")) if e29_path.is_file() else None
    e30_path = root / "benchmarks/routing_study/e30_loop_triggered_dpp.json"
    e30 = json.loads(e30_path.read_text(encoding="utf-8")) if e30_path.is_file() else None
    e31_path = root / "benchmarks/routing_study/e31_clique_ood_pruner.json"
    e31 = json.loads(e31_path.read_text(encoding="utf-8")) if e31_path.is_file() else None
    e32_path = root / "benchmarks/routing_study/e32_blind_tnt_symmetric.json"
    e32 = json.loads(e32_path.read_text(encoding="utf-8")) if e32_path.is_file() else None
    e33_path = root / "benchmarks/routing_study/e33_covis_gated_stage1.json"
    e33 = json.loads(e33_path.read_text(encoding="utf-8")) if e33_path.is_file() else None
    e34_path = root / "benchmarks/routing_study/e34_edge_vs_collection_clique_guard.json"
    e34 = json.loads(e34_path.read_text(encoding="utf-8")) if e34_path.is_file() else None

    # 1. Expected headline strings derived directly from JSON pointers
    # Slim <=2-screen READMEs carry the 3-row core macro table; full detailed tables live in docs/RESULTS.md.
    core_readme_checks = [
        ("E09 V0 SIFT", _fmt2(_ptr(e09, "/macro_imc25/V0_colmap_sift"))),
        ("E09 V1 unpruned BA", _fmt2(_ptr(e09, "/macro_imc25/V1_unpruned_ba"))),
        ("E09 V2 Clean BA", _fmt2(_ptr(e09, "/macro_imc25/V2_clean_ba"))),
        ("E09 V5 Router", _fmt2(_ptr(e09, "/macro_imc25/V5_router"))),
        ("E10 GLOMAP partitioned", _fmt2(_ptr(e10, "/macros/glomap_partitioned_clean/macro_all_with_null_as_zero"))),
    ]
    if e24 is not None:
        core_readme_checks.extend([
            ("E24 V0 SIFT", _fmt2(_ptr(e24, "/macro_imc25/V0_colmap_sift"))),
            ("E24 V1 unpruned BA", _fmt2(_ptr(e24, "/macro_imc25/V1_unpruned_ba"))),
            ("E24 V2/FG Clean BA", _fmt2(_ptr(e24, "/macro_imc25/V2_clean_ba"))),
            ("E24 Pi3 partitioned", _fmt2(_ptr(e24, "/macro_imc25/Pi3_partitioned"))),
        ])

    required_by_doc: dict[str, list[tuple[str, str]]] = {
        "README.md": list(core_readme_checks),
        "README_zh.md": list(core_readme_checks),
        "docs/RESULTS.md": [
            ("E09 V0 SIFT", _fmt2(_ptr(e09, "/macro_imc25/V0_colmap_sift"))),
            ("E09 V1 unpruned BA", _fmt2(_ptr(e09, "/macro_imc25/V1_unpruned_ba"))),
            ("E09 V2 Clean BA", _fmt2(_ptr(e09, "/macro_imc25/V2_clean_ba"))),
            ("E09 V3 Naive DA3", _fmt2(_ptr(e09, "/macro_imc25/V3_naive_da3"))),
            ("E09 V4 Partition+DA3", _fmt2(_ptr(e09, "/macro_imc25/V4_always_fm"))),
            ("E09 V5 Router", _fmt2(_ptr(e09, "/macro_imc25/V5_router"))),
            ("E09 V6 Oracle", _fmt2(_ptr(e09, "/macro_imc25/V6_oracle"))),
            ("E09 V4b", _fmt2(_ptr(e09, "/macro_imc25/V4b_always_ba_partitioned"))),
            ("E10 DA3 chunked", _fmt2(_ptr(e10, "/macros/da3_chunked_unpartitioned/macro_all_with_null_as_zero"))),
            ("E10 GLOMAP unpruned", _fmt2(_ptr(e10, "/macros/glomap_unpruned/macro_all_with_null_as_zero"))),
            ("E10 GLOMAP clean", _fmt2(_ptr(e10, "/macros/glomap_clean/macro_all_with_null_as_zero"))),
            ("E10 GLOMAP partitioned", _fmt2(_ptr(e10, "/macros/glomap_partitioned_clean/macro_all_with_null_as_zero"))),
            ("E12 joint oracle", _fmt2(_ptr(e12, "/joint_oracle_macro_imc25"))),
            ("E08b v2 delta PSNR", f"{float(_ptr(e08b, '/v2_protocol/mean_psnr_delta_db')):+.2f}"),
        ],
        "docs/index.html": [
            ("E10 DA3 chunked", _fmt2(_ptr(e10, "/macros/da3_chunked_unpartitioned/macro_all_with_null_as_zero"))),
            ("E10 GLOMAP partitioned", _fmt2(_ptr(e10, "/macros/glomap_partitioned_clean/macro_all_with_null_as_zero"))),
            ("E12 joint oracle", _fmt2(_ptr(e12, "/joint_oracle_macro_imc25"))),
        ],
        "docs/report/tables/macros.tex": [
            ("MacroCleanBA", _fmt2(_ptr(e09, "/macro_imc25/V2_clean_ba"))),
            ("MacroRouter", _fmt2(_ptr(e09, "/macro_imc25/V5_router"))),
            ("MacroNaive", _fmt2(_ptr(e09, "/macro_imc25/V3_naive_da3"))),
            ("MacroChunkedDA", _fmt2(_ptr(e10, "/macros/da3_chunked_unpartitioned/macro_all_with_null_as_zero"))),
            ("MacroRouterLodo", _fmt2(_ptr(e09, "/router_lodo/macro_imc25"))),
        ],
    }

    if e13 is not None:
        o3 = _fmt2(_ptr(e13, "/three_backend_oracle/macro_imc25"))
        rm = f"{float(_ptr(e13, '/positive_contributions/partition_unlocks_da3_resource_matched/delta_mean')):+.2f}"
        for doc in ("docs/RESULTS.md", "docs/index.html"):
            required_by_doc[doc].append(("E13 3-backend oracle", o3))
            required_by_doc[doc].append(("E13 resource-matched V4-da3_chunked", rm))
    if e14 is not None:
        wp = _fmt4(_ptr(e14, "/partition_and_routing/weighted_purity"))
        required_by_doc["docs/RESULTS.md"].append(("E14 ETH3D weighted purity", wp))
    if e15 is not None:
        ml = _fmt2(_ptr(e15, "/macros/V_merge_lodo"))
        for doc in ("docs/RESULTS.md", "docs/index.html"):
            required_by_doc[doc].append(("E15 LODO merge macro", ml))
    if e23 is not None:
        e23_imc_fg = _fmt2(_ptr(e23, "/summary_imc25_13/macros/V2_fold_guarded_clean_ba"))
        e23_imc = _fmt2(_ptr(e23, "/summary_imc25_13/macros/V5_fold_guarded_collapse_router"))
        e23_eth = _fmt2(_ptr(e23, "/summary_eth3d_3/macros/V5_fold_guarded_collapse_router"))
        e23_all = _fmt2(_ptr(e23, "/summary_all_16/macros/V5_fold_guarded_collapse_router"))
        for doc in ("README.md", "README_zh.md", "docs/RESULTS.md", "docs/index.html"):
            required_by_doc[doc].append(("E23 IMC25 fold-guarded macro", e23_imc_fg))
            required_by_doc[doc].append(("E23 ETH3D fold+collapse macro", e23_eth))
        for doc in ("docs/RESULTS.md", "docs/index.html"):
            required_by_doc[doc].append(("E23 IMC25 fold+collapse macro", e23_imc))
            required_by_doc[doc].append(("E23 All-16 fold+collapse macro", e23_all))
    if e24 is not None:
        required_by_doc["docs/index.html"].extend([
            ("E24 V2/FG Clean BA", _fmt2(_ptr(e24, "/macro_imc25/V2_clean_ba"))),
            ("E24 Pi3 partitioned", _fmt2(_ptr(e24, "/macro_imc25/Pi3_partitioned"))),
        ])
    if e25 is not None:
        p90_rel = _fmt2(_ptr(e25, "/per_collection_eth3d/eth3d_doppelganger_relief/bridge_diagnostics/anchor_rigidity/p90_rot_err_deg"))
        for doc in ("docs/RESULTS.md", "docs/index.html"):
            required_by_doc[doc].append(("E25 Pi3 relief p90 rot err", p90_rel))
    if e26 is not None:
        sel_rel = _fmt2(_ptr(e26, "/per_collection_eth3d/eth3d_doppelganger_relief/v2_selective_imc25"))
        for doc in ("docs/RESULTS.md", "docs/index.html"):
            required_by_doc[doc].append(("E26 selective relief IMC25", sel_rel))
    if e29 is not None:
        vg12_p = _fmt2(_ptr(e29, "/vggt_external_summary/external_12_part_macro"))
        hw_pi = _fmt2(_ptr(e29, "/hwgt_macros/Pi3_partitioned"))
        for doc in ("README.md", "README_zh.md", "docs/RESULTS.md", "docs/index.html"):
            required_by_doc[doc].append(("E29 VGGT-1B 12-set external macro", vg12_p))
            required_by_doc[doc].append(("E29 HW-GT Pi3 partitioned macro", hw_pi))
    if e30 is not None:
        s30_imc = _fmt2(_ptr(e30, "/gate_metrics/imc25_13_loop_triggered_dpp_th05_macro"))
        for doc in ("README.md", "README_zh.md", "docs/RESULTS.md", "docs/index.html"):
            required_by_doc[doc].append(("E30 IMC25 Loop-Triggered Surgical DPP @0.5", s30_imc))
    if e31 is not None:
        s31_lodo = _fmt2(_ptr(e31, "/gate_metrics/imc25_13_lodo_macro"))
        for doc in ("README.md", "README_zh.md", "docs/RESULTS.md", "docs/index.html"):
            required_by_doc[doc].append(("E31 Clique-Guard IMC25 strict LODO macro", s31_lodo))
    if e32 is not None:
        s32_surg = _fmt2(_ptr(e32, "/macros/Loop_Triggered_Surgical_DPP_th05"))
        s32_pi = _fmt2(_ptr(e32, "/macros/Pi3_partitioned"))
        for doc in ("README.md", "README_zh.md", "docs/RESULTS.md", "docs/index.html"):
            required_by_doc[doc].append(("E32 Blind TnT Surgical DPP @0.5 macro", s32_surg))
            required_by_doc[doc].append(("E32 Blind TnT Pi3 partitioned macro", s32_pi))
    if e33 is not None:
        s33_sp = _fmt2(_ptr(e33, "/gate_metrics/e33_primary_e32_gpu_speedup"))
        for doc in ("README.md", "README_zh.md", "docs/RESULTS.md", "docs/index.html"):
            required_by_doc[doc].append(("E33 primary E32 GPU speedup", s33_sp))
    if e34 is not None:
        s34_edge = _fmt2(_ptr(e34, "/gate_metrics/e34_edge_all28_macro"))
        s34_rule = _fmt2(_ptr(e34, "/gate_metrics/e34_rule_all28_macro"))
        for doc in ("README.md", "README_zh.md", "docs/RESULTS.md", "docs/index.html"):
            required_by_doc[doc].append(("E34 Edge-Level Clique-Guard All-28 macro", s34_edge))
            required_by_doc[doc].append(("E34 Rule-Only CN/Jaccard All-28 macro", s34_rule))

    for rel, checks in required_by_doc.items():
        p = root / rel
        if not p.is_file():
            errors.append(f"Missing expected doc: {rel}")
            continue
        txt = p.read_text(encoding="utf-8")
        for label, needle in checks:
            if needle not in txt:
                errors.append(f"{rel}: missing {label} value {needle!r}")

    # 2. Check macros.tex numeric exactness for key macros
    macros_p = root / "docs/report/tables/macros.tex"
    if macros_p.is_file():
        mtxt = macros_p.read_text(encoding="utf-8")
        m_expected = {
            "MacroCleanBA": _fmt2(e09["macro_imc25"]["V2_clean_ba"]),
            "MacroRouter": _fmt2(e09["macro_imc25"]["V5_router"]),
            "MacroOracle": _fmt2(e09["macro_imc25"]["V6_oracle"]),
            "MacroNaive": _fmt2(e09["macro_imc25"]["V3_naive_da3"]),
            "MacroFM": _fmt2(e09["macro_imc25"]["V4_always_fm"]),
            "MacroChunkedDA": _fmt2(e10["macros"]["da3_chunked_unpartitioned"]["macro_all_with_null_as_zero"]),
        }
        for name, val in m_expected.items():
            m = re.search(rf"\\newcommand{{\\{name}}}{{([^}}]+)}}", mtxt)
            if not m or m.group(1) != val:
                got = m.group(1) if m else "<missing>"
                errors.append(f"macros.tex: \\{name} is {got!r}, expected {val!r}")

    # 3. Banned stale strings (zero tolerance in live public docs & configs)
    banned = [
        ("7.76", "stale miscounted E09 V3 in-budget mean (correct is 6/13 ok = 10.35)"),
        ("did not benchmark global", "stale GLOMAP limitation (E10 benchmarks GLOMAP 1.2.0)"),
        ("D:" + "\\spatial_imc_tools", "hardcoded local Windows GLOMAP path"),
        ("httpx2", "removed unused Python 3.11+ dependency"),
        ("3,500 iters", "stale v1 3DGS iteration count (canonical v2 is 20,000 iters)"),
    ]
    scan_files = [
        "README.md",
        "README_zh.md",
        "docs/RESULTS.md",
        "REPRODUCIBILITY.md",
        "docs/index.html",
        "docs/report/spatial_imc_report.tex",
        "docs/report/sections/limitations.tex",
        "docs/report/sections/conclusion.tex",
        "docs/report/sections/results_discussion.tex",
        "spatial_imc/web/static/index.html",
        "pyproject.toml",
        "benchmarks/routing_study/e10_external_baselines.json",
    ]
    for rel in scan_files:
        p = root / rel
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8")
        for needle, reason in banned:
            if needle in txt:
                errors.append(f"{rel}: contains banned string {needle!r} ({reason})")

    # 3b. Banned stale version / spec-gate / test-count regexes in public docs & report
    banned_regexes = [
        (r"\bv3\.9\.[0-5]\b", "stale release version tag (v3.9.0-v3.9.5)"),
        (r"\b14/14\b", "stale spec-gate count (expected 16/16)"),
        (r"\b12/12\b", "stale spec-gate count (expected 16/16)"),
        (r"\b93 test functions\b", "stale test count"),
        (r"\b83 tests\b", "stale test count"),
        (r"\b451\.24\b", "excluded dioscuri BA stall speedup anomaly"),
        (r"\bmethod win\b", "overstated qualitative phrasing for E15"),
        (r"\bclean routed\b", "deprecated 3DGS arm phrasing (use da3_unposed)"),
        (r"\bclean arm\b", "deprecated 3DGS arm phrasing (use da3_unposed)"),
        (r"zero-hyperparameter", "inaccurate zero-hyperparameter phrasing (detector uses 13 documented heuristic constants)"),
        (r"CGRSB \(2026 Default\)", "stale v3.7 CGRSB default label in Studio UI"),
        (r"primary overlooked failure mode", "overstated claim (use 'a recurring failure mode in multi-scene IMC-style pipelines')"),
        (r"\\bibitem\{xiao2012\}", "wrong author key for CVPR 2012 Seeing Double Without Confusion (use jiang2012)"),
        (r"Standard IMC25 scoring \(", "misattributes harness ranking to official IMC25 (use 'our evaluation harness')"),
    ]
    doc_regex_files = [
        "README.md",
        "README_zh.md",
        "docs/RESULTS.md",
        "REPRODUCIBILITY.md",
        "docs/index.html",
        "spatial_imc/web/static/index.html",
        "docs/report/spatial_imc_report.tex",
        "docs/report/sections/limitations.tex",
        "docs/report/sections/conclusion.tex",
        "docs/report/sections/results_discussion.tex",
    ]
    for rel in doc_regex_files:
        p = root / rel
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8")
        for pat, reason in banned_regexes:
            m = re.search(pat, txt, re.IGNORECASE)
            if m:
                ln = txt[: m.start()].count("\n") + 1
                errors.append(f"{rel}:{ln}: contains banned pattern {m.group(0)!r} ({reason})")

    # 3c. Rejected E23 collapse number (61.16) must not appear in READMEs or paper abstract
    for rel in ("README.md", "README_zh.md"):
        p = root / rel
        if p.is_file() and "61.16" in p.read_text(encoding="utf-8"):
            errors.append(f"{rel}: contains rejected E23 collapse headline 61.16 (belongs in Appendix/RESULTS only)")
    rpt_p = root / "docs/report/spatial_imc_report.tex"
    if rpt_p.is_file():
        rtxt = rpt_p.read_text(encoding="utf-8")
        abs_m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", rtxt, re.S)
        if abs_m and ("61.16" in abs_m.group(1) or "EtwThreeImcColl" in abs_m.group(1)):
            errors.append("docs/report/spatial_imc_report.tex: abstract cites rejected E23 collapse macro 61.16")

    # 4. Honesty co-occurrence: Router (58.47) in README/index summary must appear with Clean BA (59.41) & CI
    v5_s = _fmt2(e09["macro_imc25"]["V5_router"])
    v2_s = _fmt2(e09["macro_imc25"]["V2_clean_ba"])
    clo, chi = e09["router_vs_clean_ba_delta_ci95"]
    ci_s = f"[{clo:+.2f}, {chi:+.2f}]"
    for rel in ("README.md", "README_zh.md", "docs/RESULTS.md", "docs/index.html"):
        p = root / rel
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8")
        # Check every paragraph mentioning 58.47 has 59.41 (except raw HTML table rows)
        lines = txt.splitlines()
        for i, line in enumerate(lines, 1):
            if v5_s not in line:
                continue
            if line.lstrip().startswith(("|", "<tr>")):
                continue
            window = "\n".join(lines[max(0, i - 2) : min(len(lines), i + 2)])
            if v2_s not in window:
                errors.append(f"{rel}:{i}: cites Router {v5_s} without Clean BA {v2_s} nearby")
        if ci_s not in txt:
            errors.append(f"{rel}: missing paired 95% CI {ci_s} for Router vs Clean BA")

    # 5. Version parity across badges, CHANGELOG, pyproject, .zenodo.json, BibTeX CITATION, and report title
    readme_en = (root / "README.md").read_text(encoding="utf-8")
    readme_zh = (root / "README_zh.md").read_text(encoding="utf-8")
    changelog = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    zenodo = json.loads((root / ".zenodo.json").read_text(encoding="utf-8"))
    citation_cff_p = root / "CITATION.cff"
    citation_cff = citation_cff_p.read_text(encoding="utf-8") if citation_cff_p.is_file() else ""
    report_tex = (root / "docs/report/spatial_imc_report.tex").read_text(encoding="utf-8")
    index_html_p = root / "docs/index.html"
    results_md_p = root / "docs/RESULTS.md"
    pkg_init_p = root / "spatial_imc/__init__.py"
    ver_en = re.search(r"release-v([0-9]+\.[0-9]+\.[0-9]+)-", readme_en)
    ver_zh = re.search(r"release-v([0-9]+\.[0-9]+\.[0-9]+)-", readme_zh)
    ver_cl = re.search(r"^##\s+\[?v?([0-9]+\.[0-9]+\.[0-9]+)\]?", changelog, re.M)
    ver_py = re.search(r'^version\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)"', pyproject, re.M)
    ver_cit_en = re.search(r"version\s*=\s*\{([0-9]+\.[0-9]+\.[0-9]+)\}", readme_en)
    ver_cit_zh = re.search(r"version\s*=\s*\{([0-9]+\.[0-9]+\.[0-9]+)\}", readme_zh)
    ver_cff = re.search(r'^version:\s*"?([0-9]+\.[0-9]+\.[0-9]+)"?', citation_cff, re.M)
    ver_rpt = re.search(r"Technical Report,\s*v([0-9]+\.[0-9]+\.[0-9]+)", report_tex)
    versions = {
        "README.md badge": ver_en.group(1) if ver_en else None,
        "README_zh.md badge": ver_zh.group(1) if ver_zh else None,
        "CHANGELOG.md": ver_cl.group(1) if ver_cl else None,
        "pyproject.toml": ver_py.group(1) if ver_py else None,
        ".zenodo.json": str(zenodo.get("version")) if zenodo.get("version") else None,
        "CITATION.cff": ver_cff.group(1) if ver_cff else None,
        "README.md CITATION": ver_cit_en.group(1) if ver_cit_en else None,
        "README_zh.md CITATION": ver_cit_zh.group(1) if ver_cit_zh else None,
        "report title": ver_rpt.group(1) if ver_rpt else None,
    }
    if pkg_init_p.is_file():
        ver_init = re.search(r'^__version__\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)"', pkg_init_p.read_text(encoding="utf-8"), re.M)
        versions["spatial_imc.__version__"] = ver_init.group(1) if ver_init else None
    if index_html_p.is_file():
        ver_cit_html = re.search(r"version\s*=\s*\{([0-9]+\.[0-9]+\.[0-9]+)\}", index_html_p.read_text(encoding="utf-8"))
        versions["docs/index.html CITATION"] = ver_cit_html.group(1) if ver_cit_html else None
    if results_md_p.is_file():
        ver_results = re.search(r"Results\s*\(`v([0-9]+\.[0-9]+\.[0-9]+)`\)", results_md_p.read_text(encoding="utf-8"))
        versions["docs/RESULTS.md"] = ver_results.group(1) if ver_results else None
    if len(set(versions.values())) != 1 or None in versions.values():
        errors.append(f"Release version mismatch across docs: {versions}")

    # 5b. Web Studio static header major.minor parity
    web_idx_p = root / "spatial_imc/web/static/index.html"
    if web_idx_p.is_file() and ver_py:
        expected_mm = ".".join(ver_py.group(1).split(".")[:2])
        web_mm = re.search(r"Spatial-IMC Studio.*?v([0-9]+\.[0-9]+)", web_idx_p.read_text(encoding="utf-8"))
        if not web_mm or web_mm.group(1) != expected_mm:
            errors.append(
                f"spatial_imc/web/static/index.html: Studio version is v{web_mm.group(1) if web_mm else '<missing>'}, expected v{expected_mm}"
            )

    # 6. Spec-gate badge parity with actual experiments/*.json count
    n_specs = len(list((root / "experiments").glob("*.json")))
    for rel in ("README.md", "README_zh.md"):
        txt = (root / rel).read_text(encoding="utf-8")
        badge = re.search(r"spec--gate-(\d+)%2F(\d+)", txt)
        if not badge or int(badge.group(1)) != n_specs or int(badge.group(2)) != n_specs:
            got = f"{badge.group(1)}/{badge.group(2)}" if badge else "<missing>"
            errors.append(f"{rel}: spec-gate badge is {got}, expected {n_specs}/{n_specs}")

    # 7. Test-function count parity with actual tests/test_*.py definitions
    actual_test_fns = sum(
        len(re.findall(r"^\s+def test_", tp.read_text(encoding="utf-8"), re.M))
        for tp in (root / "tests").glob("test_*.py")
    )
    for rel in ("README.md", "README_zh.md", "REPRODUCIBILITY.md"):
        p = root / rel
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8")
        for m in re.finditer(r"\b(\d+)\s+(?:test functions|个测试函数)", txt):
            if int(m.group(1)) != actual_test_fns:
                errors.append(f"{rel}: states {m.group(0)!r}, expected {actual_test_fns} test functions")
        for m in re.finditer(r"Ran\s+(\d+)\s+tests", txt):
            if int(m.group(1)) > actual_test_fns:
                errors.append(f"{rel}: states {m.group(0)!r}, exceeds {actual_test_fns} total test functions")

    return errors


def main() -> int:
    errs = check_claims(REPO)
    if errs:
        print("[AUDIT_CLAIMS] FAILED:", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print("[AUDIT_CLAIMS] OK — all headline claims, macros, honesty CIs, version & spec badges match JSON.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
