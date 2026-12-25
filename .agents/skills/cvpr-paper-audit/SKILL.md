---
name: cvpr-paper-audit
description: >-
  Audits and compiles the 8-page CVPR-style technical report (docs/report/spatial_imc_report.tex)
  for Spatial-IMC: enforces JSON-generated LaTeX macros (zero hand-typed metrics), exact 8-page
  budget, chktex typography lint, neutral academic phrasing (no hype words), Clopper-Pearson/paired
  CI disclosure, and bibliography verification via citation-checker. Use before any paper update,
  release, or submission.
---

# CVPR-Style Technical Report Audit (`spatial-imc`)

## Hard Rules (Zero Exceptions)

1. **JSON-First Metrics**: Every numeric result in `docs/report/` MUST flow from `benchmarks/**/*.json` through `scripts/make_report_figures.py` into `docs/report/tables/*.tex` and `docs/report/tables/macros.tex`. Never hand-edit numbers in `.tex`.
2. **Exact Page Budget**: `docs/report/spatial_imc_report.pdf` must compile cleanly in two `pdflatex` passes to **exactly 8 pages** (6 pages main paper + references, 2 pages Appendices A–D), with **0 undefined references** (`??`) and **0 fatal errors**.
3. **Academic Honesty & Neutral Voice**:
   - Ban hype/marketing phrasing (`breakthrough`, `SOTA`, `usable`, `honest`, `method win`, `zero-hyperparameter`, `primary overlooked failure mode`).
   - Whenever citing a negative or rejected experiment (e.g., E16, E18, E20, E23, E24, E25, E26, E28), state the exact pre-registered verdict (`rejected`) and which gate(s) failed.
   - Whenever reporting small-sample recall or prevalence (e.g., 3/21 folds), include denominators and Clopper–Pearson 95% CIs.
   - Never cite Router v1 (`58.47`) without Clean BA (`59.41`) and its paired 95% CI `[-3.50, +1.48]` nearby.
4. **Bibliography Integrity**: Every `\bibitem` must match published author order, venue, and year (verified via `citation-checker` / CrossRef / OpenAlex or official proceedings).

## Mandatory Verification Sequence

Run from repository root:

```powershell
# 1. Regenerate all JSON-backed figures, tables, and macros.tex
python scripts/make_report_figures.py

# 2. Static LaTeX lint & 2-pass compile inside docs/report
cd docs/report
chktex -q -n1 -n3 -n8 -n12 -n13 -n18 -n24 -n25 -n35 -n36 -n44 spatial_imc_report.tex
pdflatex -interaction=nonstopmode spatial_imc_report.tex
pdflatex -interaction=nonstopmode spatial_imc_report.tex
Select-String -Path spatial_imc_report.log -Pattern "Output written|Warning.*undefined|Error"
cd ../..

# 4. Run repository claim-evidence and Spec Gate audit
python scripts/audit_claims.py
python -m spatial_imc.cli check-specs
```

## Periodic Bibliography Audit

Before tagging any minor/major release (e.g. `v4.9.0`, `v5.0.0`), run the installed `citation-checker` skill against `docs/report/spatial_imc_report.pdf` to verify all references against CrossRef/OpenAlex and inspect any flagged metadata discrepancies.
