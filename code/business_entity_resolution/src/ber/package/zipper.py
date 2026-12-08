"""zipper (M13): <team>_submission.zip in the layout of README.md's "Final Submission Package".

    python -m ber.package.zipper --team <team_name> [--root .]

Contents: output/{matching_results,candidate_pairs}.tsv, code/business_entity_resolution/ (source, configs,
tests, README, requirements; no caches, no work/ and no data) and the filled Documentation_template.md.
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

SKIP_PARTS = {"__pycache__", ".pytest_cache", "work"}


def members(root: Path) -> list[Path]:
    code = root / "code" / "business_entity_resolution"
    files = [root / "output" / "matching_results.tsv", root / "output" / "candidate_pairs.tsv", root / "Documentation_template.md"]
    for f in files:
        if not f.is_file():
            raise FileNotFoundError(f)
    return files + sorted(p for p in code.rglob("*") if p.is_file() and p.suffix != ".pyc"
                          and not any(q in SKIP_PARTS or q.endswith(".egg-info") for q in p.relative_to(code).parts))


def build(root: Path, team: str) -> Path:
    out = root / f"{team}_submission.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in members(root):
            z.write(f, f.relative_to(root).as_posix())
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", required=True)
    ap.add_argument("--root", default=".")
    a = ap.parse_args()
    out = build(Path(a.root), a.team)
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
    print(f"{out}: {len(names)} files, {out.stat().st_size / 1e6:.1f} MB")
