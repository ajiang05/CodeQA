# CodeQA architecture — current implementation

The diagram shows the default `hybrid-rerank` search path. Indexing and retrieval
run locally; written answer generation is an optional external API call.

```mermaid
flowchart TD
    subgraph BUILD["1. Index the repository — local"]
        Repo["Local source repository"] --> Scan["Scan supported files"]
        Scan --> Python["Python: AST functions and classes"]
        Scan --> Text["Other text: overlapping line windows"]
        Python --> Chunks["Size-limited chunks with file, line, and column locations"]
        Text --> Chunks
        Chunks --> Budget["Split again if the embedding token limit is exceeded"]
        Budget --> Embed["Sentence Transformers: embed code chunks"]
        Embed --> Store[("Saved chunks and normalized vectors")]
        Budget --> Store
    end

    subgraph SEARCH["2. Search — local, no API key required"]
        Question["Question through CLI or FastAPI"] --> BM25["BM25: keyword and identifier matching"]
        Question --> QEmbed["Same embedding model: embed the question"]
        QEmbed --> FAISS["FAISS: semantic similarity search"]
        Store -. "Rebuild keyword index from stored text" .-> BM25
        Store -. "Rebuild vector index from stored vectors" .-> FAISS
        BM25 --> Fusion["Combine rankings with reciprocal-rank fusion"]
        FAISS --> Fusion
        Fusion --> Rerank["Cross-encoder: score question and excerpt pairs"]
        Rerank --> Results["Top code excerpts, relevance scores, and source locations"]
    end

    subgraph ANSWER["3. Optional written answer — requires configuration"]
        Results -. "Only with generation enabled" .-> LLM["Anthropic API: question plus retrieved excerpts"]
        LLM --> Validate["Validate response format and citation labels"]
        Validate --> Answer["Written answer with file and line citations"]
    end
```

## Search modes

| Mode | Route through the search pipeline |
|---|---|
| `bm25` | Keyword search → top excerpts |
| `dense` | Question embedding → FAISS → top excerpts |
| `hybrid` | Both searches → rank fusion → top excerpts |
| `hybrid-rerank` (default) | Both searches → rank fusion → cross-encoder → top excerpts |

The default returns 5 excerpts, with 30 candidates per retrieval branch and up to
30 fused candidates sent to the reranker. These counts are configurable. The
embedding model is `sentence-transformers/all-MiniLM-L6-v2`; the reranker is
`cross-encoder/ms-marco-MiniLM-L-6-v2`. Default revisions are pinned.

## Storage and interfaces

- `index.json` stores source chunks, citation metadata, and the embedding model name.
- `vectors.npy` stores embeddings. Loading reconstructs a FAISS `IndexFlatIP` index
  from these normalized vectors; inner product supplies cosine similarity.
- `index.faiss` is also exported, but the application currently rebuilds from the
  NumPy vectors rather than reading that export. BM25 is rebuilt from chunk text
  and file paths when the retriever is initialized.
- The CLI has `index` and `query` commands. FastAPI loads an existing index and
  exposes `/query`, `/health`, and `/docs`. Docker packages the same application;
  it is not a separate retrieval service. There is no web frontend.

Python AST parsing identifies code boundaries; output chunks are still a flat
list without explicit parent-child links. Other text formats use line windows.
Source locations are preserved through both size-based and token-based splitting.

## Optional generation

The CLI's `--generate` flag or the API's `generate: true` enables the last stage.
`ANTHROPIC_API_KEY` and `CODEQA_LLM_MODEL` must be configured; configuration is
checked before retrieval begins. Without generation enabled, the response stops
at ranked code excerpts and source locations.

Generation is implemented and tested with the actual SDK over a mock HTTP
transport. A live provider call has not been verified. Citation checks ensure
labels refer to retrieved excerpts; they do not prove every statement is correct.
Ollama/local answer generation has not been implemented.

## Evaluation

`scripts/evaluate.py` runs the same retriever in all four modes against 30 fixed
HTTPX questions. It reports recall@5, recall@10, MRR@30, and latency in
`eval/results.json`. Evaluation does not call the answer-generation API.

## Implementation map

| Responsibility | Source |
|---|---|
| File scanning and chunking | `codeqa/chunker/__init__.py` |
| Token sizing, embeddings, persistence, FAISS | `codeqa/indexer/__init__.py` |
| BM25, fusion, reranking | `codeqa/retriever/__init__.py` |
| LLM integration and citation validation | `codeqa/generator/__init__.py` |
| Command-line interface | `codeqa/cli.py` |
| REST API | `codeqa/api/__init__.py` |
