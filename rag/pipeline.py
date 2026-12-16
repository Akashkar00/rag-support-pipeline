"""Stage orchestration, file I/O and schema checks.

Each stage reads its inputs from disk and writes its artifact, so stages can be
run and inspected independently:

  retrieve  : kb_documents.json + queries.json        -> retrieval_results.json
  generate  : + retrieval_results.json                -> answers_draft.json
  validate  : answers_draft.json + retrieval_results  -> validation_report.json,
                                                         answers.json (gated),
                                                         final_responses.json
  summary   : all of the above                        -> run_summary.md
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .generation import FALLBACK, GenerationConfig, generate_answer
from .retrieval import Retriever, chunk_documents
from .validation import GateConfig, finalize, validate_answer

STAGES = ("retrieve", "generate", "validate", "summary")


@dataclass(frozen=True)
class Paths:
    kb: Path
    queries: Path
    out_dir: Path

    def out(self, name: str) -> Path:
        return self.out_dir / name


# ---------------------------------------------------------------- I/O + schema
def read_json(path: Path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path} is not valid JSON: {e}") from e


def write_json(path: Path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _check_records(data, path: Path, fields: tuple[str, ...], id_field: str) -> list[dict]:
    if not isinstance(data, list) or not data:
        raise ValueError(f"{path}: expected a non-empty JSON array")
    seen = set()
    for n, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"{path}[{n}]: expected an object")
        for f in fields:
            if not isinstance(item.get(f), str):
                raise ValueError(f"{path}[{n}]: field {f!r} must be a string")
        if item[id_field] in seen:
            raise ValueError(f"{path}: duplicate {id_field} {item[id_field]!r}")
        seen.add(item[id_field])
    return data


def load_kb(path: Path) -> list[dict]:
    return _check_records(read_json(path), path, ("doc_id", "title", "text"), "doc_id")


def load_queries(path: Path) -> list[dict]:
    return _check_records(read_json(path), path, ("query_id", "question"), "query_id")


def build_retriever(kb_path: Path, mode: str) -> Retriever:
    return Retriever(chunk_documents(load_kb(kb_path)), mode=mode)


def _by_query(records: list[dict], path: Path, queries: list[dict]) -> dict[str, dict]:
    index = {r["query_id"]: r for r in records}
    missing = [q["query_id"] for q in queries if q["query_id"] not in index]
    if missing:
        raise ValueError(f"{path} has no record for {missing}; re-run the earlier stage(s)")
    return index


# ---------------------------------------------------------------- stages
def stage_retrieve(paths: Paths, mode: str = "hybrid", top_k: int = 3) -> list[dict]:
    retriever = build_retriever(paths.kb, mode)
    out = [{"query_id": q["query_id"], "question": q["question"], "retrieval_mode": mode,
            "results": retriever.search(q["question"], top_k=top_k)}
           for q in load_queries(paths.queries)]
    write_json(paths.out("retrieval_results.json"), out)
    return out


def stage_generate(paths: Paths, mode: str = "hybrid",
                   cfg: GenerationConfig = GenerationConfig()) -> list[dict]:
    retriever = build_retriever(paths.kb, mode)
    queries = load_queries(paths.queries)
    rpath = paths.out("retrieval_results.json")
    retrieval = _by_query(read_json(rpath), rpath, queries)
    drafts = [generate_answer(q, retrieval[q["query_id"]], retriever, cfg) for q in queries]
    write_json(paths.out("answers_draft.json"), drafts)
    return drafts


def stage_validate(paths: Paths, cfg: GateConfig = GateConfig()) -> list[dict]:
    queries = load_queries(paths.queries)
    rpath, dpath = paths.out("retrieval_results.json"), paths.out("answers_draft.json")
    retrieval = _by_query(read_json(rpath), rpath, queries)
    drafts = _by_query(read_json(dpath), dpath, queries)

    report, final = [], []
    for q in queries:
        qid = q["query_id"]
        draft, rrec = drafts[qid], retrieval[qid]
        issues = validate_answer(draft, rrec, cfg)
        rec = finalize(draft, issues, [r for r in dict.fromkeys(x["doc_id"] for x in rrec["results"])])
        final.append(rec)
        entry = {"query_id": qid, "passed": not issues, "issues": issues}
        if issues and not draft.get("used_fallback"):
            entry.update(action="converted_to_fallback", draft_answer=draft.get("answer"))
        elif issues:
            entry["action"] = "malformed_fallback_normalized"
        else:
            entry["action"] = "fallback_confirmed" if draft.get("used_fallback") else "answer_kept"
        report.append(entry)

    write_json(paths.out("validation_report.json"), report)
    write_json(paths.out("answers.json"), final)
    write_json(paths.out("final_responses.json"), [
        {"query_id": r["query_id"],
         "status": "insufficient_evidence" if r["used_fallback"] else "answered",
         "answer": r["answer"],
         "citations": r["citations"]}
        for r in final])
    return report


# ---------------------------------------------------------------- summary
def _hardest(drafts: list[dict], retrieval: dict[str, dict]) -> tuple[str, str]:
    """Hardest = lowest share of query terms found in the evidence; ties -> smallest
    rank-1 vs rank-2 retrieval margin."""
    def key(d):
        ev = d.get("evidence", {})
        terms = ev.get("query_terms") or []
        covered = set(ev.get("covered_terms") or ev.get("primary_matched_terms") or [])
        share = len([t for t in terms if t in covered]) / len(terms) if terms else 0.0
        res = retrieval[d["query_id"]]["results"]
        margin = res[0]["score"] - res[1]["score"] if len(res) > 1 else 1.0
        return (share, margin, d["query_id"])
    d = min(drafts, key=key)
    ev = d.get("evidence", {})
    terms = ev.get("query_terms") or []
    covered = ev.get("covered_terms") or ev.get("primary_matched_terms") or []
    not_kb = ev.get("terms_not_in_kb") or []
    why = (f"only {len([t for t in terms if t in covered])} of its {len(terms)} content terms "
           f"({', '.join(covered) or 'none'}) appear in the evidence; "
           f"{', '.join(not_kb) or 'no terms'} never occur in the knowledge base, so a lexical "
           f"retriever has no signal for them and the answer can only be as specific as the KB. ")
    why += (f"Outcome: fallback ({d['fallback_reason']})." if d["used_fallback"]
            else f"Outcome: answered from {', '.join(d['citations'])} without adding facts the KB lacks.")
    return d["query_id"], why


def stage_summary(paths: Paths, mode: str = "hybrid",
                  gcfg: GenerationConfig = GenerationConfig(), vcfg: GateConfig = GateConfig()) -> str:
    queries = load_queries(paths.queries)
    rpath, dpath = paths.out("retrieval_results.json"), paths.out("answers_draft.json")
    retrieval = _by_query(read_json(rpath), rpath, queries)
    drafts = list(_by_query(read_json(dpath), dpath, queries).values())
    report = {r["query_id"]: r for r in read_json(paths.out("validation_report.json"))}
    final = {r["query_id"]: r for r in read_json(paths.out("answers.json"))}

    n_fb = sum(final[q["query_id"]]["used_fallback"] for q in queries)
    n_conv = sum(r.get("action") == "converted_to_fallback" for r in report.values())
    hq, why = _hardest(drafts, retrieval)

    L = ["# Run summary", "",
         f"Queries: {len(queries)} | answered: {len(queries) - n_fb} | fallback "
         f"(`{FALLBACK}`): {n_fb} | converted to fallback by validation gate: {n_conv}", "",
         "## Retrieval method", "",
         f"Mode used: **{mode}**. Documents are split into sentence-aligned chunks (at most 80 words, "
         "1-sentence overlap). Hybrid score = 0.6 x BM25 (normalised by the query's best BM25 score) "
         "+ 0.4 x cosine over word-bounded character 3-5-gram TF-IDF. BM25 rewards exact, rare "
         "terms (`withdrawal`, `screenshot`); the char n-grams recover morphology and typos "
         "(`withdraw` vs `withdrawals`, `verfication`) that stemming misses. Both are local, "
         "deterministic and need no model download. Switch with `--mode bm25|tfidf|hybrid`.", "",
         "## Speed vs quality tradeoff", "",
         "I used lexical/char-gram retrieval plus extractive answers instead of embeddings plus an "
         "LLM. It runs in milliseconds, replays identically, and cannot hallucinate because every "
         "answer sentence is copied from a cited chunk. The cost is semantic recall: paraphrases with "
         "no shared vocabulary (\"approve it manually\" vs \"bypass a manual review\") are matched "
         "only through incidental overlap, and answers quote policy text rather than tailoring it "
         "to the user's wording. The validation gate is model-agnostic, so an LLM generator can be "
         "added later without weakening the guarantees.", "",
         "## Fallback thresholds (retrieval debugging aid)", "",
         f"* Evidence specificity: the best chunk's IDF mass of matched query terms must be "
         f">= {gcfg.min_specificity} x idf(term unique to one chunk); otherwise `{FALLBACK}`.",
         f"* Coverage: the evidence must cover >= {gcfg.min_coverage:.0%} of the IDF-weighted query "
         f"terms that exist in the KB.",
         "* Ambiguity: two different documents matching exactly the same query terms with "
         "near-equal strength -> fallback.",
         f"* Gate: each cited claim needs >= {vcfg.min_claim_support:.0%} term support in its cited "
         "chunk(s), no unseen numbers, and matching negation polarity.", "",
         "## Hardest query", "", f"**{hq}**: {why}", "",
         "## Per-query outcome", "",
         "| Query | Status | Citations | Gate | Reason / evidence |",
         "|---|---|---|---|---|"]
    for q in queries:
        qid = q["query_id"]
        f, d, r = final[qid], next(x for x in drafts if x["query_id"] == qid), report[qid]
        status = "fallback" if f["used_fallback"] else "answered"
        reason = (f["fallback_reason"] or
                  f"covered terms: {', '.join(d['evidence'].get('covered_terms', []))}")
        L.append(f"| {qid} | {status} | {', '.join(f['citations']) or '-'} | "
                 f"{'pass' if r['passed'] else 'FAIL'} | {reason.replace('|', '/')} |")

    L += ["", "## Top-3 retrieval side by side", ""]
    for q in queries:
        res = retrieval[q["query_id"]]["results"]
        L += [f"**{q['query_id']}**: {q['question']}", "",
              "| Rank | Doc | Score | BM25 | Char TF-IDF | Matched terms |",
              "|---|---|---|---|---|---|"]
        for x in res:
            L.append(f"| {x['rank']} | {x['doc_id']} ({x['title']}) | {x['score']:.3f} | "
                     f"{x['bm25_score']:.3f} | {x['char_tfidf_score']:.3f} | "
                     f"{', '.join(x['matched_terms']) or '-'} |")
        L.append("")
    text = "\n".join(L)
    paths.out("run_summary.md").write_text(text, encoding="utf-8")
    return text


def run(paths: Paths, stage: str = "all", mode: str = "hybrid", top_k: int = 3) -> None:
    paths.out_dir.mkdir(parents=True, exist_ok=True)
    stages = STAGES if stage == "all" else (stage,)
    for s in stages:
        if s == "retrieve":
            stage_retrieve(paths, mode, top_k)
        elif s == "generate":
            stage_generate(paths, mode)
        elif s == "validate":
            stage_validate(paths)
        elif s == "summary":
            stage_summary(paths, mode)
        else:
            raise ValueError(f"unknown stage {s!r}")
