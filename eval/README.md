# Retrieval benchmark

The fixed corpus is the Python source distributed with **HTTPX 0.28.1**, a real
open-source HTTP client. `httpx==0.28.1` is pinned in `requirements.txt`; the evaluator
finds its installed package without downloading a separate repository. Upstream:
https://github.com/encode/httpx/tree/0.28.1/httpx

`questions.json` contains 30 manually authored questions across authentication,
redirects, headers, cookies, response handling, decoding, and URL manipulation.
The questions and source anchors were written before running retrieval. Each label
uses a qualified Python symbol and a unique line anchor; evaluation resolves these
to a source line and fails if the label is ambiguous or missing. It also verifies
that the gold evidence is present in the indexed corpus.

A result is relevant if it has the correct file, covers the gold line, and contains
the anchor. Multiple overlapping chunks can satisfy the same evidence requirement;
they do not count as additional gold items. Each question has one evidence item,
so recall@k is the fraction of questions with that evidence in the first k results.
MRR@30 averages the reciprocal rank of the first relevant result in the top 30,
assigning zero to misses. This is a truncated MRR, not an exhaustive corpus rank.

All four configurations use the same chunks and model settings. Hybrid search
uses reciprocal-rank fusion (constant 60) over the first 30 BM25 and dense results,
then retains 30 candidates. Hybrid+rerank orders those candidates using the
cross-encoder. Latencies are measured per query after warming models; they exclude
index construction, initial downloads, and LLM answer generation.

Run from the project root:

```sh
python -m scripts.evaluate
```

The index destination must not already exist. For a repeat run, choose a new path:

```sh
python -m scripts.evaluate --index .codeqa/httpx-repeat --output eval/repeat.json
```

The report records source/dataset hashes, model identifiers, package versions,
per-question ranks, retrieved chunk IDs, aggregate quality, and median latency.
No paid API is used by evaluation.

## Limits of the evidence

This is a small, self-authored development benchmark, not an independent test set.
Some questions resemble source wording, and URL/authentication questions are
related. Each label checks one evidence location, not whether a complete answer
can be generated. Overlapping chunks and large enclosing class chunks may contain
the same evidence. Results do not establish general codebase QA accuracy or prove
that a particular retrieval component will help on another repository.
