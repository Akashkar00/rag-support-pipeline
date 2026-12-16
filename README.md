# Grounded support RAG pipeline

This pipeline answers support questions from a local knowledge base only. Every answer comes with `[doc_id]` citations, and the pipeline returns `INSUFFICIENT_EVIDENCE` when the evidence is weak, missing or ambiguous. It uses only the Python 3.10+ standard library: there is nothing to install, no API key and no model download, and every run gives the same output.

```bash
python3 main.py          # or: make run      -> regenerates every artifact
python3 validate.py      # or: make validate -> artifact / schema / citation checks
python3 -m unittest -v   # or: make test     -> 12 tests incl. injected hallucinations
```

Replacement fixtures: overwrite `kb_documents.json` / `queries.json` (same schema), or pass
`--kb FILE --queries FILE --out-dir DIR`. Retrieval mode: `--mode bm25|tfidf|hybrid` (default hybrid).

## Stages (each reads from disk and writes its own artifact)

| Stage | Command | Output |
|---|---|---|
| 1. Retrieve | `python3 main.py retrieve` | `retrieval_results.json`: top 3 chunks per query with `doc_id`, `title`, `text`, `rank`, `score` (+ BM25, char-TF-IDF, matched terms) |
| 2. Generate | `python3 main.py generate` | `answers_draft.json`: extractive answers with inline `[doc_id]` citations, or a fallback with its reason and evidence stats |
| 3. Validate | `python3 main.py validate` | `validation_report.json` (`query_id`, `passed`, `issues`, `action`), `answers.json` (gated final answers), `final_responses.json` (clean product output) |
| 4. Summary | `python3 main.py summary` | `run_summary.md`: method, tradeoff, thresholds, hardest query, top-3 retrieval side by side |

## Design

- **Chunking:** sentences are packed into chunks of at most 80 words with a 1-sentence overlap. A chunk never cuts a sentence, so any chunk can be quoted.
- **Retrieval (hybrid):** BM25 over stemmed, stopword-free tokens of title and text, scored 0.6 × BM25 normalised to the query's best + 0.4 × cosine over character 3-5-gram TF-IDF. BM25 rewards exact rare terms. The char n-grams catch morphology and typos. Chunks are ordered by id internally, so document order in the input never changes the results.
- **Generation (extractive):** the answer quotes the retrieved chunk with the strongest evidence in full. A sentence from another retrieved chunk is added only when it covers query terms the main chunk missed. Every sentence carries its `[doc_id]`. Because the text is copied from the source, it cannot invent facts.
- **Fallback triggers:** (1) no query term exists in the KB; (2) the best chunk's IDF mass of matched terms is below 0.7 × the IDF of a term unique to one chunk, which scales with KB size; (3) the evidence covers less than 50% of the IDF-weighted in-KB query terms; (4) two documents match the same terms with near-equal strength (ambiguous).
- **Validation gate:** the gate does not depend on the generator. It re-reads `retrieval_results.json` and checks:
  - fallback records are well-formed
  - every answer has at least one citation, and every cited doc was retrieved
  - there is no uncited text, and every listed citation is used inline
  - at least 80% of each claim's terms appear in the cited chunk
  - every number in a claim appears in the cited chunk
  - each claim's negation matches its source sentence

  Any failure turns the answer into `INSUFFICIENT_EVIDENCE`, and the draft is kept in the report. The tests inject invented claims, invented numbers, a flipped negation ("can bypass"), missing citations, citations to documents that were not retrieved, and uncited text. The gate catches each one.

## Sample-fixture notes

- **Q1** (manual approval): D2. The user writes "approve it manually" and the policy says "cannot bypass a manual review". Lexical retrieval still links the two through `withdrawal`, `manual` and `support`.
- **Q2** (screenshot): D4, "Screenshots are not accepted."
- **Q3** (forex leverage) is the hardest. Neither `forex` nor `offer` appears anywhere in the KB. The pipeline returns D5's policy ("limits depend on jurisdiction, account type, and instrument category … should not state a single universal value"). That is grounded, and it does not invent a number. No leverage figure is ever produced.
- **Q4** (lost email access): D1, "support must verify identity before updating the email address."

## Known limits

Lexical retrieval misses paraphrases that share no words with the KB, so recall on those is weaker than with embeddings. A query like "close my account" can match D3's "positions must be closed" through the shared word. The `--mode` flag and the gate's design (it judges any draft, not only extractive ones) leave room to add an embedding retriever or an LLM generator without loosening the guarantees.
