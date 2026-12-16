# Run summary

Queries: 4 | answered: 4 | fallback (`INSUFFICIENT_EVIDENCE`): 0 | converted to fallback by validation gate: 0

## Retrieval method

Mode used: **hybrid**. Documents are split into sentence-aligned chunks (at most 80 words, 1-sentence overlap). Hybrid score = 0.6 x BM25 (normalised by the query's best BM25 score) + 0.4 x cosine over word-bounded character 3-5-gram TF-IDF. BM25 rewards exact, rare terms (`withdrawal`, `screenshot`); the char n-grams recover morphology and typos (`withdraw` vs `withdrawals`, `verfication`) that stemming misses. Both are local, deterministic and need no model download. Switch with `--mode bm25|tfidf|hybrid`.

## Speed vs quality tradeoff

I used lexical/char-gram retrieval plus extractive answers instead of embeddings plus an LLM. It runs in milliseconds, replays identically, and cannot hallucinate because every answer sentence is copied from a cited chunk. The cost is semantic recall: paraphrases with no shared vocabulary ("approve it manually" vs "bypass a manual review") are matched only through incidental overlap, and answers quote policy text rather than tailoring it to the user's wording. The validation gate is model-agnostic, so an LLM generator can be added later without weakening the guarantees.

## Fallback thresholds (retrieval debugging aid)

* Evidence specificity: the best chunk's IDF mass of matched query terms must be >= 0.7 x idf(term unique to one chunk); otherwise `INSUFFICIENT_EVIDENCE`.
* Coverage: the evidence must cover >= 50% of the IDF-weighted query terms that exist in the KB.
* Ambiguity: two different documents matching exactly the same query terms with near-equal strength -> fallback.
* Gate: each cited claim needs >= 80% term support in its cited chunk(s), no unseen numbers, and matching negation polarity.

## Hardest query

**Q3**: only 1 of its 3 content terms (leverag) appear in the evidence; offer, forex never occur in the knowledge base, so a lexical retriever has no signal for them and the answer can only be as specific as the KB. Outcome: answered from D5 without adding facts the KB lacks.

## Per-query outcome

| Query | Status | Citations | Gate | Reason / evidence |
|---|---|---|---|---|
| Q1 | answered | D2 | pass | covered terms: manual, support, withdrawal |
| Q2 | answered | D4 | pass | covered terms: accept, address, bank, proof, screenshot |
| Q3 | answered | D5 | pass | covered terms: leverag |
| Q4 | answered | D1 | pass | covered terms: access, email, password, reset |

## Top-3 retrieval side by side

**Q1**: My withdrawal is pending for a long time. Can support approve it manually?

| Rank | Doc | Score | BM25 | Char TF-IDF | Matched terms |
|---|---|---|---|---|---|
| 1 | D2 (Withdrawal review) | 0.763 | 4.421 | 0.407 | manual, support, withdrawal |
| 2 | D1 (Password reset) | 0.117 | 0.526 | 0.114 | support |
| 3 | D5 (Leverage changes) | 0.102 | 0.537 | 0.074 | support |

**Q2**: I uploaded a screenshot of my bank app as proof of address. Is that acceptable?

| Rank | Doc | Score | BM25 | Char TF-IDF | Matched terms |
|---|---|---|---|---|---|
| 1 | D4 (Address verification) | 0.827 | 7.701 | 0.567 | accept, address, bank, proof, screenshot |
| 2 | D1 (Password reset) | 0.108 | 0.855 | 0.102 | address |
| 3 | D5 (Leverage changes) | 0.009 | 0.000 | 0.021 | - |

**Q3**: What leverage do you offer on forex?

| Rank | Doc | Score | BM25 | Char TF-IDF | Matched terms |
|---|---|---|---|---|---|
| 1 | D5 (Leverage changes) | 0.781 | 2.305 | 0.452 | leverag |
| 2 | D1 (Password reset) | 0.014 | 0.000 | 0.036 | - |
| 3 | D3 (Trading account inactivity) | 0.007 | 0.000 | 0.016 | - |

**Q4**: I lost access to my email and cannot reset my password. What should I do?

| Rank | Doc | Score | BM25 | Char TF-IDF | Matched terms |
|---|---|---|---|---|---|
| 1 | D1 (Password reset) | 0.882 | 7.863 | 0.706 | access, email, password, reset |
| 2 | D4 (Address verification) | 0.025 | 0.000 | 0.062 | - |
| 3 | D3 (Trading account inactivity) | 0.014 | 0.000 | 0.035 | - |
