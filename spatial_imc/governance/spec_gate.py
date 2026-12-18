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
        results.append(
            {
                "file": path.name,
                "id": sid,
                "status": spec.get("status"),
                "decision": spec.get("decision"),
                "ok": ok,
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
