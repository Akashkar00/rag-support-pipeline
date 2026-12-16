"""Stage 2: grounded (extractive) answer generation with an evidence-strength fallback.

The answer is composed only of sentences copied from retrieved chunks, each
followed by an inline [doc_id] citation. Nothing is paraphrased, so nothing can
be invented. The generator refuses (INSUFFICIENT_EVIDENCE) when:

  1. no query term exists anywhere in the knowledge base;
  2. the best retrieved chunk is not specific enough: the IDF mass of query
     terms it contains is < min_specificity * idf(term unique to one chunk);
  3. the evidence covers < min_coverage of the query's IDF-weighted, in-KB terms;
  4. two different documents match exactly the same query terms with
     (near-)equal strength, which is ambiguous and could mean conflicting policies.
"""
from __future__ import annotations

from dataclasses import dataclass

from .retrieval import Retriever
from .text import split_sentences, term_set, tokenize, unique

FALLBACK = "INSUFFICIENT_EVIDENCE"


@dataclass(frozen=True)
class GenerationConfig:
    min_specificity: float = 0.7   # x idf of a chunk-unique term
    min_coverage: float = 0.5      # IDF-weighted share of in-KB query terms covered
    ambiguity_tolerance: float = 0.05


def _clean(sentence: str) -> str:
    # Square brackets are reserved for citations.
    return sentence.replace("[", "(").replace("]", ")")


def generate_answer(query: dict, retrieval_record: dict, retriever: Retriever,
                    cfg: GenerationConfig = GenerationConfig()) -> dict:
    question = query["question"]
    results = retrieval_record.get("results", [])
    q_terms = unique(tokenize(question))
    known = [t for t in q_terms if retriever.in_vocabulary(t)]
    idf = retriever.idf
    threshold = cfg.min_specificity * retriever.unique_term_idf

    record = {
        "query_id": query["query_id"],
        "question": question,
        "retrieved_doc_ids": unique(r["doc_id"] for r in results),
    }
    evidence = {
        "query_terms": q_terms,
        "terms_not_in_kb": [t for t in q_terms if t not in known],
        "specificity_threshold": round(threshold, 4),
    }

    def fallback(reason: str) -> dict:
        return {**record, "answer": FALLBACK, "citations": [], "used_fallback": True,
                "fallback_reason": reason, "evidence": evidence}

    if not results:
        return fallback("no retrieval results")
    if not known:
        return fallback("none of the query terms occur in the knowledge base")

    # Evidence strength of each retrieved chunk = IDF mass of query terms in its text.
    scored = []
    for r in results:
        matched = [t for t in known if t in term_set(r["text"])]
        scored.append((sum(idf(t) for t in matched), r, matched))
    best_mass, primary, primary_matched = max(scored, key=lambda x: (x[0], -x[1]["rank"]))
    known_mass = sum(idf(t) for t in known)
    evidence.update(primary_chunk_id=primary["chunk_id"], primary_matched_terms=primary_matched,
                    primary_idf_mass=round(best_mass, 4))

    if best_mass < threshold:
        return fallback(f"weak evidence: best chunk matches query terms with IDF mass "
                        f"{best_mass:.2f} < threshold {threshold:.2f}")

    for mass, r, matched in scored:
        if r["doc_id"] != primary["doc_id"] and set(matched) == set(primary_matched) \
                and mass >= best_mass * (1 - cfg.ambiguity_tolerance):
            return fallback(f"ambiguous evidence: {primary['doc_id']} and {r['doc_id']} match "
                            f"the same query terms {sorted(matched)} equally")

    # Primary chunk is quoted in full (chunks are small and sentence-aligned).
    sentences = [(_clean(s), primary["doc_id"]) for s in split_sentences(primary["text"])]
    seen = {s for s, _ in sentences}
    covered = set(primary_matched)
    # Secondary chunks contribute a sentence only if it covers query terms the
    # primary evidence missed, with enough specificity on its own.
    for _, r, _ in sorted(scored, key=lambda x: x[1]["rank"]):
        if r is primary:
            continue
        for s in split_sentences(r["text"]):
            s = _clean(s)
            new_terms = (term_set(s) & set(known)) - covered
            if s not in seen and new_terms and sum(idf(t) for t in new_terms) >= threshold:
                sentences.append((s, r["doc_id"]))
                seen.add(s)
                covered |= new_terms

    coverage = sum(idf(t) for t in covered) / known_mass
    evidence.update(covered_terms=sorted(covered), coverage=round(coverage, 4),
                    uncovered_query_terms=[t for t in q_terms if t not in covered])
    if coverage < cfg.min_coverage:
        return fallback(f"low coverage: evidence covers {coverage:.0%} of the query's "
                        f"knowledge-base terms (< {cfg.min_coverage:.0%})")

    return {**record,
            "answer": " ".join(f"{s} [{d}]" for s, d in sentences),
            "citations": unique(d for _, d in sentences),
            "used_fallback": False,
            "fallback_reason": None,
            "evidence": evidence}
