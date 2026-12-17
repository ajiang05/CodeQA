"""Independent lexical/dense retrieval, rank fusion, and cross-encoder reranking."""

from dataclasses import asdict, dataclass
import math
import warnings

import numpy as np
from rank_bm25 import BM25Okapi

from codeqa.models import RERANKER_REVISION, configure_cpu
from codeqa.chunker import Chunk
from codeqa.indexer import CodeIndex, tokenize_code

MODES = ("bm25", "dense", "hybrid", "hybrid-rerank")
DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@dataclass
class SearchHit:
    chunk_id: str
    chunk: Chunk
    score: float
    scores: dict[str, float]

    def to_dict(self):
        return asdict(self)


def reciprocal_rank_fusion(rankings: list[list[int]], constant: int = 60) -> dict[int, float]:
    """Combine ranks instead of mixing incompatible BM25 and cosine score scales."""
    if constant < 1:
        raise ValueError("Fusion constant must be positive")
    scores = {}
    for ranking in rankings:
        seen = set()
        for rank, identifier in enumerate(ranking, start=1):
            if identifier not in seen:
                scores[identifier] = scores.get(identifier, 0.0) + 1 / (constant + rank)
                seen.add(identifier)
    return scores


class Retriever:
    def __init__(self, index: CodeIndex, reranker=None, reranker_name=DEFAULT_RERANKER):
        self.index = index
        corpus = [tokenize_code(c.file_path + "\n" + c.text) or ["__empty__"] for c in index.chunks]
        self.bm25 = BM25Okapi(corpus)
        self.reranker = reranker
        self.reranker_name = reranker_name

    def search(self, question: str, mode="hybrid-rerank", top_k=5, candidates=30):
        if mode not in MODES:
            raise ValueError(f"Mode must be one of {MODES}")
        if not question.strip():
            raise ValueError("Question cannot be empty")
        if not 1 <= top_k <= candidates <= 1000:
            raise ValueError("Require 1 <= top_k <= candidates <= 1000")
        count = min(candidates, len(self.index.chunks))
        traces = {}
        rankings = []
        if mode != "dense":
            scores = self.bm25.get_scores(tokenize_code(question))
            order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:count]
            rankings.append(order)
            for i in order:
                traces.setdefault(i, {})["bm25"] = float(scores[i])
        if mode != "bm25":
            scores, ids = self.index.faiss.search(self.index.encode_query(question), count)
            order = [int(i) for i in ids[0] if i >= 0]
            rankings.append(order)
            for i, score in zip(ids[0], scores[0]):
                if i >= 0:
                    traces.setdefault(int(i), {})["dense"] = float(score)
        if mode in ("bm25", "dense"):
            ranking = rankings[0]
            final_scores = {i: traces[i][mode] for i in ranking}
        else:
            final_scores = reciprocal_rank_fusion(rankings)
            ranking = sorted(final_scores, key=lambda i: (-final_scores[i], i))[:count]
            for i in ranking:
                traces[i]["fusion"] = final_scores[i]
            if mode == "hybrid-rerank":
                if self.reranker is None:
                    from sentence_transformers import CrossEncoder
                    self.reranker = CrossEncoder(self.reranker_name, device="cpu", trust_remote_code=False,
                        revision=RERANKER_REVISION if self.reranker_name == DEFAULT_RERANKER else None)
                    configure_cpu(self.reranker.model)
                pairs = [(question, self.index.chunks[i].text) for i in ranking]
                predicted = np.asarray(self.reranker.predict(pairs)).reshape(-1)
                if not np.isfinite(predicted).all() and hasattr(self.reranker, "model"):
                    warnings.warn("Non-finite float32 reranking scores; retrying inference in float64", RuntimeWarning)
                    self.reranker.model.double()
                    predicted = np.asarray(self.reranker.predict(pairs)).reshape(-1)
                if len(predicted) != len(ranking) or not all(math.isfinite(float(s)) for s in predicted):
                    raise ValueError("Reranker returned invalid scores")
                final_scores = {i: float(score) for i, score in zip(ranking, predicted)}
                for i in ranking:
                    traces[i]["rerank"] = final_scores[i]
                ranking.sort(key=lambda i: (-final_scores[i], i))
        return [SearchHit(self.index.ids[i], self.index.chunks[i], final_scores[i], traces[i])
                for i in ranking[:top_k]]
