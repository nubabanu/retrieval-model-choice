# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""One command line for every step.

python -m ragbench prepare      build data/germandpr-test from GermanDPR and write its manifest
python -m ragbench embed [keys] run the embedding models, each in its own process
python -m ragbench rerank       rerank the best embedding model with a clear licence
python -m ragbench quantize     float32, int8 and binary versions of the stored vectors
python -m ragbench guard        the prompt-injection classifier
python -m ragbench compare      paired statistics -> results/comparisons.json
python -m ragbench report       print the README tables
python -m ragbench licences     check the licence fields of all cards again
python -m ragbench all          embed, rerank, quantize, guard, compare, report
python -m ragbench smoke        a tiny run of every step into output-smoke/ (for CI)
"""

import argparse
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ragbench import settings


def step(module: str, *args: str) -> None:
    """Run one step in a fresh Python process, so that its peak memory is its own."""
    command = [sys.executable, "-m", f"ragbench.{module}", *args]
    print("+", " ".join(command[2:]), flush=True)
    subprocess.run(command, check=True)


def embed(keys: list[str], out: str = "results", smoke: bool = False) -> None:
    for key in keys or [e.key for e in settings.EMBEDDERS]:
        step("run_embed", key, "--out", f"{out}/retrieval", *(["--smoke"] if smoke else []))


def _run_smoke() -> None:
    from ragbench import data

    out = "output-smoke"
    data.verify(Path(settings.DATA_DIR))
    embed([settings.SMOKE_EMBEDDER], out, smoke=True)
    step(
        "run_rerank",
        settings.SMOKE_RERANKER,
        "--first-stage",
        settings.SMOKE_EMBEDDER,
        "--out",
        f"{out}/rerank",
        "--smoke",
    )
    step("run_quant", settings.SMOKE_EMBEDDER, "--out", f"{out}/quantization", "--smoke")
    for guard in settings.GUARDS:
        step("run_guard", guard.key, "--out", f"{out}/guard", "--smoke")
    check_smoke(Path(out))


def _dispatch(command: str, keys: list[str]) -> bool:
    from ragbench import compare, data, licences, report

    simple: dict[str, Callable[[], Any]] = {
        "prepare": lambda: print(json.dumps(data.prepare(), indent=2)),
        "compare": compare.run,
        "report": report.main,
        "licences": lambda: [print(row) for row in licences.check()],
    }
    if command in simple:
        simple[command]()
    elif command == "embed":
        embed(keys)
    elif command == "rerank":
        first = compare.first_stage()
        for key in keys or [r.key for r in settings.RERANKERS]:
            step("run_rerank", key, "--first-stage", first)
    elif command == "quantize":
        stored = [e.key for e in settings.EMBEDDERS if (Path("cache") / f"{e.key}.corpus.npy").exists()]
        for key in keys or stored:
            step("run_quant", key)
    elif command == "guard":
        for key in keys or [g.key for g in settings.GUARDS]:
            step("run_guard", key)
    else:
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m ragbench")
    parser.add_argument("command")
    parser.add_argument("keys", nargs="*")
    args = parser.parse_args()

    if _dispatch(args.command, args.keys):
        return
    if args.command == "all":
        embed([])
        for command in ("rerank", "quantize", "guard", "compare", "report"):
            subprocess.run([sys.executable, "-m", "ragbench", command], check=True)
    elif args.command == "smoke":
        _run_smoke()
    else:
        parser.error(f"unknown command {args.command}")


def check_smoke(out: Path) -> None:
    """Every metric of the smoke run must be a share between 0 and 1."""
    files = list(out.rglob("*.json"))
    if not files:
        raise SystemExit("the smoke run wrote no result files")
    for path in files:
        result = json.loads(path.read_text(encoding="utf-8"))
        for name in ("means", "means_after"):
            for metric, value in result.get(name, {}).items():
                if not 0 <= value <= 1:
                    raise SystemExit(f"{path}: {metric} = {value}")
    print(f"smoke run: {len(files)} result files, all metrics between 0 and 1")


if __name__ == "__main__":
    main()
