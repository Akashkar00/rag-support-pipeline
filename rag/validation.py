"""Stage 3: answer validation gate.

The gate is independent of the generator: it re-reads the retrieval results
and checks the draft answer against them, so it would catch an LLM (or a bug)
producing ungrounded text. Checks per answer:

  * fallback records are well-formed (token answer, no citations)
  * every non-fallback answer has >= 1 citation
  * every cited doc_id (list + inline [..] markers) was retrieved for this query
  * no uncited text; every listed citation is used inline
  * each cited claim is supported by the cited chunks:
      - >= min_claim_support of its content terms appear in the cited context
      - every number in the claim appears in the cited context
      - negation polarity matches the closest source sentence(s)
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .generation import FALLBACK
from .text import has_negation, numbers, split_sentences, term_set, unique

_CITED = re.compile(r"([^\[\]]*?)\s*\[([^\[\]]+)\]")


@dataclass(frozen=True)
class GateConfig:
    min_claim_support: float = 0.8


def split_claims(answer: str) -> tuple[list[tuple[str, list[str]]], str]:
    """Return [(claim_text, [doc_ids])] and any trailing uncited text."""
    claims, end = [], 0
    for m in _CITED.finditer(answer):
        ids = [x.strip() for x in m.group(2).split(",") if x.strip()]
        claims.append((m.group(1).strip(), ids))
        end = m.end()
    return claims, answer[end:].strip()


def validate_answer(ans: dict, retrieval_record: dict | None,
                    cfg: GateConfig = GateConfig()) -> list[str]:
    issues: list[str] = []
    chunks = (retrieval_record or {}).get("results", [])
    if not chunks:
        issues.append("no retrieval results recorded for this query")
    retrieved = unique(r["doc_id"] for r in chunks)
    if list(ans.get("retrieved_doc_ids") or []) != retrieved:
        issues.append("retrieved_doc_ids does not match retrieval_results.json")

    text = (ans.get("answer") or "").strip()
    citations = list(ans.get("citations") or [])

    if ans.get("used_fallback"):
        if text != FALLBACK:
            issues.append(f"used_fallback is true but answer is not {FALLBACK}")
        if citations:
            issues.append("fallback answer must not carry citations")
        return issues
    if text == FALLBACK:
        issues.append("answer is the fallback token but used_fallback is false")
        return issues
    if not text:
        issues.append("empty answer")
        return issues
    if not citations:
        issues.append("non-fallback answer has no citations")
    for c in citations:
        if c not in retrieved:
            issues.append(f"citation {c} was not retrieved for this query")

    claims, leftover = split_claims(text)
    if term_set(leftover):
        issues.append(f"uncited text: {leftover[:80]!r}")
    if not claims:
        issues.append("answer contains no inline-cited claims")

    used_inline: set[str] = set()
    for claim, ids in claims:
        used_inline.update(ids)
        for i in ids:
            if i not in retrieved:
                issues.append(f"inline citation [{i}] refers to a document that was not retrieved")
            elif i not in citations:
                issues.append(f"inline citation [{i}] missing from citations list")
        ctx_chunks = [r for r in chunks if r["doc_id"] in ids]
        if not ctx_chunks:
            continue
        ctx = " ".join(r["text"] for r in ctx_chunks)
        claim_terms, ctx_terms = term_set(claim), term_set(ctx)
        short = claim[:90] + ("..." if len(claim) > 90 else "")
        if claim_terms:
            missing = sorted(claim_terms - ctx_terms)
            support = 1 - len(missing) / len(claim_terms)
            if support < cfg.min_claim_support:
                issues.append(f"unsupported claim ({support:.0%} of terms found in cited context; "
                              f"missing {missing}): {short!r}")
        bad_numbers = sorted(numbers(claim) - numbers(ctx))
        if bad_numbers:
            issues.append(f"numbers {bad_numbers} not present in cited context: {short!r}")
        # Negation polarity vs. the closest source sentence(s).
        src = split_sentences(ctx)
        if src and claim_terms:
            sims = [len(term_set(s) & claim_terms) / (len(term_set(s) | claim_terms) or 1) for s in src]
            best = max(sims)
            close = [s for s, sim in zip(src, sims) if best > 0 and sim >= 0.5 * best]
            if close and has_negation(claim) not in {has_negation(s) for s in close}:
                issues.append(f"negation mismatch with source sentence {close[0][:90]!r}: {short!r}")

    for c in citations:
        if c not in used_inline:
            issues.append(f"citation {c} is listed but never used inline")
    return issues


def finalize(draft: dict, issues: list[str], retrieved_doc_ids: list[str]) -> dict:
    """Apply the gate: a failed answer becomes a fallback, never an ungrounded answer."""
    rec = {
        "query_id": draft["query_id"],
        "question": draft["question"],
        "retrieved_doc_ids": retrieved_doc_ids,
        "answer": draft.get("answer"),
        "citations": list(draft.get("citations") or []),
        "used_fallback": bool(draft.get("used_fallback")),
        "fallback_reason": draft.get("fallback_reason"),
        "validation_passed": not issues,
    }
    if issues:
        rec.update(answer=FALLBACK, citations=[], used_fallback=True,
                   fallback_reason="validation_failed: " + "; ".join(issues))
    return rec
