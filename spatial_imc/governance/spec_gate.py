"""Lightweight zero-dependency spec-driven experiment registry & gate validator.

Enforces the 6-step spec-driven workflow:
1. Falsifiable hypothesis & single-variable intervention
2. Explicit frozen split, noise floor, and acceptance gate
3. Artifact/code path existence verification
4. Preservation of rejected/negative experiments alongside accepted anchors
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

REQUIRED_FIELDS = {
    "id",
    "date",
    "status",
    "decision",
    "hypothesis",
    "single_change",
    "invariants",
    "split",
    "acceptance_gate",
    "metrics",
    "artifacts",
}
VALID_STATUS = {"draft", "frozen", "completed"}
VALID_DECISIONS = {"pending", "accepted", "rejected", "hold"}
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
_OPS = {
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    "==": lambda a, b: abs(a - b) <= 1e-6,
    "!=": lambda a, b: abs(a - b) > 1e-6,
}


def _resolve_json_pointer(doc: Any, pointer: str) -> Any:
    """Resolve RFC-6901-style JSON pointer (e.g. ``/metrics/macro_v38_routed_imc25``)."""
    cur = doc
    parts = [p for p in pointer.lstrip("#/").split("/") if p]
    for tok in parts:
        tok = tok.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, dict):
            if tok not in cur:
                raise KeyError(f"Missing key {tok!r} in pointer {pointer!r}")
            cur = cur[tok]
        elif isinstance(cur, list):
            cur = cur[int(tok)]
        else:
            raise KeyError(f"Cannot traverse {tok!r} on {type(cur).__name__}")
    return cur


def _eval_acceptance_rule(rule: dict[str, Any], metrics: dict[str, Any]) -> tuple[bool, str]:
    metric_name = rule.get("metric")
    op = rule.get("op")
    target = rule.get("value")
    if metric_name not in metrics:
        return False, f"acceptance_gate metric {metric_name!r} missing from metrics"
    if op not in _OPS:
        return False, f"unsupported acceptance_gate operator {op!r}"
    actual = metrics[metric_name]
    if not isinstance(actual, (int, float)) or not isinstance(target, (int, float)):
        return False, f"non-numeric acceptance_gate comparison: {actual!r} {op} {target!r}"
    passed = bool(_OPS[op](float(actual), float(target)))
    return passed, f"{metric_name}={actual} {op} {target}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_spec(spec: dict[str, Any], repo_root: Path) -> list[str]:
    errors: list[str] = []
    missing = sorted(REQUIRED_FIELDS - set(spec.keys()))
    if missing:
        errors.append(f"missing required fields: {missing}")
        return errors

    if not isinstance(spec["id"], str) or not spec["id"].strip():
        errors.append("id must be a non-empty string")
    if spec["status"] not in VALID_STATUS:
        errors.append(f"invalid status: {spec['status']!r}")
    if spec["decision"] not in VALID_DECISIONS:
        errors.append(f"invalid decision: {spec['decision']!r}")
    if not isinstance(spec["hypothesis"], str) or len(spec["hypothesis"].strip()) < 10:
        errors.append("hypothesis must be a clear falsifiable statement (>=10 chars)")
    if not isinstance(spec["single_change"], str) or not spec["single_change"].strip():
        errors.append("single_change must specify the single isolated variable")
    if not isinstance(spec["invariants"], list) or not spec["invariants"]:
        errors.append("invariants must be a non-empty list")
    if not isinstance(spec["metrics"], dict):
        errors.append("metrics must be an object")
    if not isinstance(spec["artifacts"], list):
        errors.append("artifacts must be a list of relative repo paths")
    else:
        for rel in spec["artifacts"]:
            p = repo_root / rel
            if not p.exists():
                errors.append(f"missing declared artifact: {rel}")

    # Content-level verification (when declared):
    # 1. Exact SHA-256 pinning of artifacts (detects silent tampering/drift)
    pinned_hashes = spec.get("artifact_sha256")
    if isinstance(pinned_hashes, dict):
        for rel, expected_hex in pinned_hashes.items():
            p = repo_root / rel
            if not p.is_file():
                errors.append(f"artifact_sha256 target missing: {rel}")
                continue
            actual_hex = sha256_file(p)
            exp = str(expected_hex).lower().strip()
            if not actual_hex.lower().startswith(exp) or len(exp) < 12:
                errors.append(f"artifact_sha256 mismatch for {rel}: expected prefix {exp!r}, got {actual_hex[:16]}...")

    # 2. Cross-check declared metrics against source benchmark JSON files
    metric_sources = spec.get("metric_sources")
    if isinstance(metric_sources, dict):
        for m_key, src_spec in metric_sources.items():
            if not isinstance(src_spec, str) or "#" not in src_spec:
                errors.append(f"invalid metric_sources entry for {m_key!r}: expected '<path>#/<pointer>'")
                continue
            rel_file, pointer = src_spec.split("#", 1)
            src_path = repo_root / rel_file
            if not src_path.is_file():
                errors.append(f"metric_sources file missing for {m_key!r}: {rel_file}")
                continue
            try:
                src_doc = json.loads(src_path.read_text(encoding="utf-8"))
                src_val = _resolve_json_pointer(src_doc, pointer)
            except Exception as exc:
                errors.append(f"metric_sources lookup failed for {m_key!r} ({src_spec}): {exc}")
                continue
            if m_key not in spec["metrics"]:
                errors.append(f"metric_sources key {m_key!r} missing in spec.metrics")
                continue
            declared = spec["metrics"][m_key]
            if isinstance(src_val, (int, float)) and isinstance(declared, (int, float)):
                if abs(float(src_val) - float(declared)) > 1e-3:
                    errors.append(f"metric mismatch for {m_key!r}: spec={declared} vs source={src_val} ({src_spec})")
            elif src_val != declared:
                errors.append(f"metric mismatch for {m_key!r}: spec={declared!r} vs source={src_val!r} ({src_spec})")

    # 3. Structured acceptance_gate rule evaluation
    gate = spec.get("acceptance_gate")
    if isinstance(gate, dict):
        ok_rule, desc = _eval_acceptance_rule(gate, spec["metrics"])
        if spec["decision"] == "accepted" and not ok_rule:
            errors.append(f"decision=accepted violates structured acceptance_gate: {desc}")
    elif isinstance(gate, list):
        for rule in gate:
            if not isinstance(rule, dict):
                errors.append(f"invalid structured acceptance_gate rule: {rule!r}")
                continue
            ok_rule, desc = _eval_acceptance_rule(rule, spec["metrics"])
            if spec["decision"] == "accepted" and not ok_rule:
                errors.append(f"decision=accepted violates structured acceptance_gate: {desc}")

    if spec["status"] == "completed" and spec["decision"] == "pending":
        errors.append("completed experiment must record an explicit decision (accepted/rejected/hold)")
    return errors


def check_directory(specs_dir: Path, repo_root: Path) -> tuple[bool, list[dict[str, Any]]]:
    results = []
    all_ok = True
    seen_ids: set[str] = set()
    for path in sorted(specs_dir.glob("*.json")):
        try:
            spec = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            all_ok = False
            results.append({"file": path.name, "ok": False, "errors": [f"invalid json: {exc}"]})
            continue
        errs = validate_spec(spec, repo_root)
        sid = spec.get("id")
        if isinstance(sid, str):
            if sid in seen_ids:
                errs.append(f"duplicate experiment id: {sid}")
            seen_ids.add(sid)
        ok = len(errs) == 0
        if not ok:
            all_ok = False
        content_verified = bool(
            isinstance(spec.get("artifact_sha256"), dict)
            and spec.get("artifact_sha256")
            and (isinstance(spec.get("metric_sources"), dict) or isinstance(spec.get("acceptance_gate"), (dict, list)))
        )
        results.append(
            {
                "file": path.name,
                "id": sid,
                "status": spec.get("status"),
                "decision": spec.get("decision"),
                "ok": ok,
                "content_verified": content_verified,
                "sha256": sha256_file(path)[:12],
                "errors": errs,
            }
        )
    return all_ok, results


def add_check_specs_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--specs-dir", type=Path, default=Path("experiments"))
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--json", action="store_true", dest="as_json")
    return parser


def run_from_namespace(args: argparse.Namespace) -> int:
    specs_dir = args.specs_dir if args.specs_dir.is_absolute() else args.repo_root / args.specs_dir
    ok, results = check_directory(specs_dir, args.repo_root)
    if args.as_json:
        print(json.dumps({"ok": ok, "specs": results}, indent=2, ensure_ascii=False))
    else:
        for r in results:
            tag = "PASS" if r["ok"] else "FAIL"
            print(
                f"[{tag}] {r.get('id', r['file']):<32} status={r.get('status')} "
                f"decision={r.get('decision')} sha={r.get('sha256', '-')}"
            )
            for err in r["errors"]:
                print(f"       -> {err}")
    return 0 if ok else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate spec-driven experiment records.")
    add_check_specs_arguments(parser)
    args = parser.parse_args(argv)
    return run_from_namespace(args)


if __name__ == "__main__":
    raise SystemExit(main())
