#!/usr/bin/env python3
"""Replayable grounded-RAG pipeline.

    python main.py                 # run all stages
    python main.py retrieve        # or: generate | validate | summary
    python main.py --kb other_kb.json --queries other_q.json --out-dir out/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rag.pipeline import STAGES, Paths, run
from rag.retrieval import MODES

ROOT = Path(__file__).resolve().parent


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", nargs="?", default="all", choices=("all", *STAGES))
    p.add_argument("--kb", type=Path, default=ROOT / "kb_documents.json")
    p.add_argument("--queries", type=Path, default=ROOT / "queries.json")
    p.add_argument("--out-dir", type=Path, default=ROOT)
    p.add_argument("--mode", choices=MODES, default="hybrid", help="retrieval mode (default: hybrid)")
    p.add_argument("--top-k", type=int, default=3)
    args = p.parse_args(argv)
    if args.top_k < 1:
        p.error("--top-k must be >= 1")

    paths = Paths(args.kb, args.queries, args.out_dir)
    try:
        run(paths, args.stage, args.mode, args.top_k)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if args.stage in ("all", "validate"):
        final = json.loads((args.out_dir / "answers.json").read_text(encoding="utf-8"))
        report = {r["query_id"]: r for r in json.loads((args.out_dir / "validation_report.json").read_text(encoding="utf-8"))}
        for r in final:
            tag = "FALLBACK" if r["used_fallback"] else "ANSWER  "
            gate = "pass" if report[r["query_id"]]["passed"] else "FAIL"
            print(f"[{tag}] {r['query_id']} gate={gate} cites={r['citations']}  {r['answer'][:110]}")
    print(f"stage '{args.stage}' done -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
