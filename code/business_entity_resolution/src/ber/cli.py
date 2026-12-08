"""python -m ber <command> --config <yaml> [--split train|test] [--force] [--data-dir DIR]

Every command is a module in ber.pipeline with run(cfg, split) -> {"rows_in": .., "rows_out": ..}.
run-all launches each command in its own subprocess so memory is returned between steps.
"""
from __future__ import annotations

import argparse
import importlib
import os
import subprocess
import sys
import time

from . import config
from . import log as L

COMMANDS = {"ingest": "ingest", "audit": "audit", "learn-maps": "maps", "slice": "slice",
            "normalize": "normalize", "folds": "folds", "retrieve": "retrieve", "prune": "prune",
            "features": "features", "train3": "stage3", "predict3": "stage3", "ablate3": "ablate3",
            "graph": "graph", "train4": "stage4", "predict4": "stage4", "decide": "decide", "evaluate": "evaluate",
            "simulate": "simulate", "simloco": "simloco", "france": "france", "variants": "variants",
            "selftrain": "selftrain", "train3cb": "stage3cb"}
FIXED_SPLIT = {"train3": "train", "train3cb": "train", "predict3": "test", "train4": "train", "predict4": "test", "ablate3": "train", "selftrain": "test",
               "evaluate": "train", "simloco": "train", "france": "test", "variants": "test"}
BOTH_SPLITS = {"ingest", "audit", "learn-maps", "folds"}      # these ignore --split
RUN_ALL = [("ingest", "train"), ("audit", "train"), ("learn-maps", "train"),
           ("slice", "train"), ("slice", "test"), ("normalize", "train"), ("normalize", "test"),
           ("folds", "train"), ("retrieve", "train"), ("retrieve", "test"), ("prune", "train"), ("prune", "test"),
           ("features", "train"), ("features", "test"), ("train3", "train"), ("train3cb", "train"), ("predict3", "test"),
           ("graph", "train"), ("graph", "test"), ("train4", "train"), ("predict4", "test"),
           ("selftrain", "test"), ("predict3", "test"), ("graph", "test"), ("predict4", "test"),   # France: model F with
           ("selftrain", "test"), ("predict3", "test"), ("graph", "test"), ("predict4", "test"),   # pseudo-labelled word tables, 2 rounds
           ("decide", "train"), ("decide", "test"), ("evaluate", "train"), ("france", "test")]


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows consoles default to cp1252
    if os.environ.get("PYTHONHASHSEED") != "0":               # retrieval hashes tokens with hash()
        env = dict(os.environ, PYTHONHASHSEED="0")
        sys.exit(subprocess.run([sys.executable, "-m", "ber", *argv], env=env).returncode)
    ap = argparse.ArgumentParser(prog="ber")
    ap.add_argument("command", choices=[*COMMANDS, "run-all"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="train", help="train, test, or sim_<Country> (synthetic, M9)")
    ap.add_argument("--force", action="store_true", help="redo even when outputs are newer than inputs")
    ap.add_argument("--data-dir", help="override data_dir")
    ap.add_argument("--frac", type=float, default=1.0, help="retrieve: time a fraction of the data only")
    a = ap.parse_args(argv)
    if a.split not in ("train", "test") and not a.split.startswith("sim_"):
        ap.error("--split must be train, test or sim_<Country>")

    if a.command == "run-all":
        extra = (["--force"] if a.force else []) + (["--data-dir", a.data_dir] if a.data_dir else [])
        for cmd, split in RUN_ALL:
            subprocess.run([sys.executable, "-m", "ber", cmd, "--config", a.config, "--split", split, *extra],
                           check=True)
        return

    cfg = config.load(a.config, a.data_dir)
    cfg["force"], cfg["frac"] = a.force, a.frac
    a.split = FIXED_SPLIT.get(a.command, a.split)
    L.STEP = a.command if a.command in BOTH_SPLITS | set(FIXED_SPLIT) else f"{a.command}:{a.split}"
    t = time.time()
    stats = importlib.import_module(f"ber.pipeline.{COMMANDS[a.command]}").run(cfg, a.split) or {}
    L.log(f"done in {time.time() - t:.1f}s; rows in {stats.get('rows_in', '-')}, "
          f"rows out {stats.get('rows_out', '-')}; peak RSS {L.peak_mb():.0f} MB")
