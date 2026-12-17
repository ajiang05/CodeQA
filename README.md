# CodeQA

Ask natural-language questions about a local codebase and retrieve exact source
excerpts. CodeQA combines keyword search (BM25), semantic search (Sentence
Transformers + FAISS), and cross-encoder reranking. An optional Anthropic API call
turns the retrieved evidence into an answer with file/line citations.

```text
Repository → Python AST / text windows → tokenizer size check
                                      → BM25 + FAISS indexes
Question → keyword + semantic search → rank fusion → reranker
         → ranked excerpts and scores → optional LLM → cited answer
```

See the [current architecture diagram](ARCHITECTURE.md) for the full data flow,
search modes, storage, and optional generation stage.

## Setup and first query

Use Python 3.12+ and a virtual environment. Initial indexing and reranking download
the small open models from Hugging Face; subsequent runs reuse the model cache.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export HF_HOME="$PWD/.codeqa/models"
python -m codeqa.cli index /path/to/repository --output .codeqa/index
python -m codeqa.cli query "Where are failed requests retried?" --index .codeqa/index
```

The index directory must be new. To refresh changed source, build another index
and point queries at it. Incremental indexing is outside v1 scope. Results describe
the indexed snapshot; rebuild after editing the source.

Select `--mode bm25`, `dense`, `hybrid`, or `hybrid-rerank` (default). Use `--top-k`
and `--candidates` to control results and the reranking pool. JSON output includes
source text, stable chunk IDs, file/line/column locations, and component scores.
BM25-only queries work without loading embedding or reranking models.

## Generate a cited answer

Configure `ANTHROPIC_API_KEY` and `CODEQA_LLM_MODEL` in your shell, then run:

```sh
python -m codeqa.cli query "How is authentication handled?" --generate
```

Use an Anthropic model ID available to your account. Generation sends the question
and retrieved source excerpts to that API and incurs its usage charges. Search,
indexing, and evaluation are local and need no paid API key. Missing credentials
produce an actionable error before retrieval models are loaded. API clients
created for generation are closed after each request, including failures. API
keys are never stored in the index.

Answers use labels such as `[C1]`; the response maps each label to a retrieved file
and line range. Invalid or missing citation labels are rejected. This checks that
references exist, not that every generated claim is supported. The model can also
report insufficient evidence. Review citations before relying on an answer.

## REST API

```sh
export CODEQA_INDEX="$PWD/.codeqa/index"
uvicorn codeqa.api:app --host 127.0.0.1 --port 8000
```

Interactive documentation: `http://127.0.0.1:8000/docs`. `GET /health` reports
whether an index is loaded. `POST /query` accepts:

```json
{"question":"How is authentication handled?","mode":"hybrid-rerank","top_k":5,"candidates":30,"generate":false}
```

Set `generate` to true for a cited LLM answer. This is a local, single-user API
without authentication, as specified by the PRD.

## Docker

With a local `.codeqa/index` already built:

```sh
docker compose up --build
```

The service binds only to localhost. The image installs CPU-only PyTorch, runs as
a non-root user, and mounts `.codeqa` for the index and model cache. You can also
index a repository through the container:

```sh
docker compose run --rm -v /absolute/path/to/repository:/repo:ro codeqa \
  python -m codeqa.cli index /repo --output /app/.codeqa/container-index
```

Set `CODEQA_INDEX` in the compose file to use that alternate index. Model downloads
are not baked into the image.

## Chunking and index design

Python functions/classes include decorators, async functions, and nested
definitions. Classes and methods intentionally overlap. Other supported text
formats (including Markdown, JavaScript, TypeScript, HTML, CSS, JSON, YAML, Go,
Java, and Rust) use overlapping line windows. Text windows do not infer hierarchy.

Default limits are 50 lines, up to 10 overlapping lines, and 1,000 characters.
Oversized definitions are split while preserving their source type and citation.
The embedding tokenizer performs another size check including special tokens;
excerpts over its limit are split again instead of silently truncated. This last
pass favors line boundaries but may split within a long line without overlap.

Line numbers are 1-based and inclusive. Columns are 0-based character offsets;
`end_column` is exclusive (`null` means the entire final line). Newlines are
normalized to LF. Direct chunker calls accept `max_lines`, `overlap_lines`, and
`max_chars`; the CLI uses defaults.

Repository scans skip symlinks, common dependency/build directories, `.codeqa`,
`.env` variants, and unsupported extensions. Python encoding declarations are
respected; other supported files must be UTF-8. Invalid Python, decoding failures,
and NUL-containing text files raise errors. `.gitignore` is not interpreted, and
module-level code outside definitions is not separately indexed when definitions
exist. Use a clean source checkout containing only material you intend to index.

Indexes store JSON chunk metadata, NumPy vectors, and an exported FAISS index.
Loading rebuilds FAISS from numeric vectors using `allow_pickle=False`; BM25 is
reconstructed from stored text. Cosine similarity uses normalized vectors with
`IndexFlatIP`. Reciprocal-rank fusion combines rankings rather than adding
incompatible BM25 and cosine score scales. Default model revisions are pinned in
`codeqa/models.py`; custom embedding models can be selected with `--embedding-model`.

CPU inference uses one OpenMP thread by default. macOS uses float64 inference
because local validation exposed non-finite float32 operations and a native
thread-runtime crash. FAISS vectors remain float32. Override
`CODEQA_INFERENCE_DTYPE=float32|float64` and `OMP_NUM_THREADS` before startup if
appropriate for your system; changing precision may slightly change rankings.

## Evaluation and tests

The fixed benchmark uses HTTPX 0.28.1 and 30 source-labeled questions authored
before retrieval evaluation. See [evaluation methodology](eval/README.md) and
[questions](eval/questions.json).

```sh
python -m scripts.evaluate
python -m pytest -q
python -m scripts.validate_chunks /path/to/repository
```

The evaluator runs all four retrieval configurations and writes actual measured
results to `eval/results.json`. It reports recall@5, recall@10, MRR@30, and median
query latency. The validation script separately checks chunk citations against
source, default size limits, and deterministic rescans.

Measured on the local macOS CPU using float64 inference, 1,105 chunks from 23
HTTPX source files, and 30 candidates per retrieval stage:

| Configuration | Recall@5 | Recall@10 | MRR@30 | Median query time |
|---|---:|---:|---:|---:|
| BM25 | 0.600 | 0.667 | 0.404 | 1.3 ms |
| Dense | 0.800 | 0.900 | 0.635 | 9.2 ms |
| Hybrid | 0.700 | 0.800 | 0.614 | 8.8 ms |
| Hybrid + rerank | 0.700 | 0.867 | 0.577 | 2,474.0 ms |

[Full measured results](eval/results.json) include per-question ranks. Dense search
performed best on this benchmark. Reranking improved hybrid recall@10 but reduced
MRR and added substantial CPU latency. These measurements do **not** support a
claim that hybrid+rerank beats dense-only for this dataset. Use `--mode dense` for
the best measured quality/cost tradeoff here. Tiny latency differences between
dense and hybrid are measurement noise, not evidence that hybrid is faster.

This is a small, self-authored development benchmark, not a held-out generalization
test. It measures retrieval of labeled evidence, not generated-answer correctness.
The inference runtime/precision affects latency and may affect rankings.

Verification: 44 unit/contract tests pass locally; the earlier 40-test baseline
also passed inside Docker; all 1,105 persisted chunk citations match
the original source. The CLI returns actual ranked HTTPX code excerpts. The
Anthropic SDK is tested through an in-memory HTTP transport, but a live paid-API
check has not been run because credentials/model configuration are absent.

The Docker image builds successfully, and real HTTP requests inside the container
returned successful responses for all four retrieval modes using the persisted
HTTPX index and cached models. No live LLM request or remote publication was made.
