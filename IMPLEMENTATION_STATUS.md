# PRD implementation and verification

| PRD requirement | Implementation | Evidence |
|---|---|---|
| Repository ingestion, Python AST chunks, text fallback | `codeqa/chunker` | Tests for async/decorated/nested definitions, overlapping windows, long lines, encoding, exclusions, and source locations |
| Oversized chunks | Character/line windows plus tokenizer-aware splitting | Token-limit tests; all 1,105 indexed HTTPX excerpts match original source citations |
| BM25 index | Identifier tokenization and BM25 over persisted chunks | Unit tests, real CLI query, real container HTTP query |
| Sentence Transformers + FAISS | Pinned MiniLM model, normalized vectors, `IndexFlatIP`, persistence | Real 1,105-chunk HTTPX index; round-trip tests; container semantic query |
| Hybrid fusion | Reciprocal-rank fusion, constant 60 | Score-fusion tests and real benchmark |
| Cross-encoder reranking | Pinned MiniLM cross-encoder; visible component scores | Real benchmark and container query; non-finite-score checks |
| Cited LLM answers | Anthropic Messages API; validated labels mapped to source metadata | Actual SDK exercised with HTTP mock transport; missing/invalid credentials and invalid citations tested. **Live paid API call remains unverified: no credentials/model configured.** |
| CLI | `python -m codeqa.cli index/query` | CLI tests, real indexing of the Flask example (34 token-bounded chunks / 7 files), and real persisted-index query |
| Fixed evaluation set | 30 HTTPX 0.28.1 questions with source anchors | All anchors resolve uniquely before retrieval; dataset/source hashes in report |
| Four-way retrieval evaluation | `python -m scripts.evaluate` | `eval/results.json`, README table, metric tests; dense-only wins on this set |
| REST API | FastAPI `/health`, `/query`, `/docs` | API tests; actual Uvicorn HTTP responses for all four modes inside Docker |
| Container setup | CPU-only PyTorch, pinned direct dependencies, non-root image, compose | Docker build succeeds; network-disabled container retrieves using cached models |
| Documentation | README architecture, setup, methods, results, limitations | README and `eval/README.md` |

The repository now has 44 passing unit/contract tests locally. The earlier
40-test baseline passed inside Docker; the four new cases verify configuration
checks before retrieval and API-client cleanup on success/failure. The Docker
image has not been rebuilt for these latest changes. The benchmark report was also checked against all 120
per-question records; aggregate metrics agree. Tests make no paid API calls.
The benchmark measures retrieval evidence coverage, not generated-answer quality.
Models are pinned by revision; direct Python dependencies are pinned by version.

## Remaining external verification

To check live answer generation, configure `ANTHROPIC_API_KEY` and
`CODEQA_LLM_MODEL` locally, then run:

```sh
HF_HOME="$PWD/.codeqa/models" python -m codeqa.cli query \
  "How are Authorization headers removed on redirects?" \
  --index .codeqa/httpx-index --mode dense --generate
```

Inspect the answer and its citations against the indexed source. Do not put API
keys in tracked files or paste them into a public issue. This paid-provider check
has not been represented as completed.

Changes remain local and uncommitted. Public-repository publication and commit
history are not verified by local tests. No push or deployment was performed.
