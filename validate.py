#!/usr/bin/env python3
"""Artifact checker. Run after `python main.py`:

    python validate.py [--dir DIR] [--kb FILE] [--queries FILE]

Exits non-zero if any check fails.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

FALLBACK = "INSUFFICIENT_EVIDENCE"
ROOT = Path(__file__).resolve().parent
JSON_ARTIFACTS = ("retrieval_results.json", "answers.json", "validation_report.json", "final_responses.json")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", type=Path, default=ROOT, help="directory holding generated artifacts")
    p.add_argument("--kb", type=Path, default=ROOT / "kb_documents.json")
    p.add_argument("--queries", type=Path, default=ROOT / "queries.json")
    a = p.parse_args(argv)

    errors: list[str] = []
    data: dict[str, object] = {}

    # 1. artifacts exist and JSON parses
    for path in (a.kb, a.queries, *(a.dir / n for n in JSON_ARTIFACTS)):
        if not path.exists():
            errors.append(f"missing artifact: {path}")
            continue
        try:
            data[path.name if path.parent == a.dir else str(path)] = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            errors.append(f"invalid JSON in {path}: {e}")
    if not (a.dir / "run_summary.md").exists():
        errors.append(f"missing artifact: {a.dir / 'run_summary.md'}")
    if errors:
        return report(errors)

    kb = json.loads(a.kb.read_text(encoding="utf-8"))
    queries = json.loads(a.queries.read_text(encoding="utf-8"))
    kb_ids = {d["doc_id"] for d in kb}
    expected_k = min(3, len(kb))  # chunks >= docs, so >= 3 docs means exactly 3 results
    retrieval = {r["query_id"]: r for r in data["retrieval_results.json"]}
    answers = {r["query_id"]: r for r in data["answers.json"]}
    vreport = {r["query_id"]: r for r in data["validation_report.json"]}
    final = {r["query_id"]: r for r in data["final_responses.json"]}

    for q in queries:
        qid = q["query_id"]
        # 2. retrieval results
        r = retrieval.get(qid)
        if not r or not r.get("results"):
            errors.append(f"{qid}: no retrieval results")
            continue
        if len(r["results"]) < expected_k or len(r["results"]) > 3:
            errors.append(f"{qid}: expected top {expected_k} results, got {len(r['results'])}")
        for res in r["results"]:
            for f in ("doc_id", "title", "text", "score", "rank"):
                if f not in res:
                    errors.append(f"{qid}: retrieval result missing {f!r}")
            if res.get("doc_id") not in kb_ids:
                errors.append(f"{qid}: retrieved unknown doc {res.get('doc_id')}")
        retrieved = list(dict.fromkeys(x["doc_id"] for x in r["results"]))

        # 3. answers
        ans = answers.get(qid)
        if not ans:
            errors.append(f"{qid}: no answer record")
            continue
        for f in ("query_id", "question", "retrieved_doc_ids", "answer", "citations", "used_fallback"):
            if f not in ans:
                errors.append(f"{qid}: answer missing {f!r}")
        if not isinstance(ans.get("used_fallback"), bool):
            errors.append(f"{qid}: used_fallback must be boolean")
        if ans.get("retrieved_doc_ids") != retrieved:
            errors.append(f"{qid}: retrieved_doc_ids disagrees with retrieval_results.json")
        if ans.get("used_fallback"):
            if ans.get("answer") != FALLBACK or ans.get("citations"):
                errors.append(f"{qid}: fallback must be {FALLBACK} with no citations")
        else:
            if not ans.get("citations"):
                errors.append(f"{qid}: non-fallback answer has no citations")
            for c in ans.get("citations", []):
                if c not in retrieved:
                    errors.append(f"{qid}: cites {c}, which was not retrieved {retrieved}")
                if f"[{c}" not in ans.get("answer", "") and f", {c}" not in ans.get("answer", ""):
                    errors.append(f"{qid}: citation {c} not referenced inline")

        # 4. validation report + gate enforcement
        v = vreport.get(qid)
        if not v or not isinstance(v.get("passed"), bool) or not isinstance(v.get("issues"), list):
            errors.append(f"{qid}: validation record missing or malformed")
        elif not v["passed"] and not ans.get("used_fallback"):
            errors.append(f"{qid}: failed validation but final answer is not a fallback")

        # 5. final responses consistent with answers
        fr = final.get(qid)
        if not fr or fr.get("answer") != ans.get("answer") or fr.get("citations") != ans.get("citations"):
            errors.append(f"{qid}: final_responses.json disagrees with answers.json")

    extra = set(answers) - {q["query_id"] for q in queries}
    if extra:
        errors.append(f"answers for unknown queries (stale outputs?): {sorted(extra)}")
    return report(errors, len(queries))


def report(errors: list[str], n: int = 0) -> int:
    if errors:
        print(f"FAIL ({len(errors)} problem(s))")
        for e in errors:
            print(f"  - {e}")
        return 1
    print(f"OK: all checks passed for {n} queries")
    return 0


if __name__ == "__main__":
    sys.exit(main())
