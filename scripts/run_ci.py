"""Local CI runner executing unit tests, Spec Gate checks, and relative link validation."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_CI_MODULES = ("pydantic", "pydantic_settings", "numpy", "fastapi")


def check_dependencies() -> None:
    missing = [m for m in REQUIRED_CI_MODULES if importlib.util.find_spec(m) is None]
    if missing:
        print(
            f"[CI] Missing required package(s): {', '.join(missing)}.\n"
            'Install them first with: pip install -e ".[web]"',
            file=sys.stderr,
        )
        raise SystemExit(2)
    print("[CI] Dependency preflight: OK")


def check_readme_links() -> None:
    broken = []
    for fname in ("README.md", "README_zh.md"):
        p = ROOT / fname
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8")
        targets = re.findall(r"\]\(([^)]+)\)", text) + re.findall(r'src="([^"]+)"', text)
        for t in targets:
            if t.startswith(("http://", "https://", "#", "mailto:")):
                continue
            if not (ROOT / t).exists():
                broken.append((fname, t))
    if broken:
        raise SystemExit(f"Broken relative links found: {broken}")
    print("[CI] Relative README links: OK")


def main() -> int:
    check_dependencies()
    env_cmd = [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]
    r1 = subprocess.run(env_cmd, cwd=ROOT)
    if r1.returncode != 0:
        return r1.returncode
    r2 = subprocess.run([sys.executable, "-m", "spatial_imc.cli", "check-specs"], cwd=ROOT)
    if r2.returncode != 0:
        return r2.returncode
    r3 = subprocess.run([sys.executable, "scripts/audit_claims.py"], cwd=ROOT)
    if r3.returncode != 0:
        return r3.returncode
    check_readme_links()
    if importlib.util.find_spec("ruff") is not None:
        r4 = subprocess.run(
            [sys.executable, "-m", "ruff", "check", "spatial_imc", "research", "scripts", "tests"],
            cwd=ROOT,
        )
        if r4.returncode != 0:
            return r4.returncode
        print("[CI] ruff check: OK")
    print("[CI] All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
