"""Build and persist BM25-ready chunks and a cosine-similarity FAISS index."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import warnings

import faiss
import numpy as np

from codeqa.chunker import Chunk, chunk_repository
from codeqa.models import EMBEDDING_REVISION, configure_cpu

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def tokenize_code(text: str) -> list[str]:
    """Keep identifiers and also expose their snake_case/camelCase components."""
    words = re.findall(r"[A-Za-z_][A-Za-z_0-9]*|[0-9]+", text)
    result = []
    for word in words:
        result.append(word.lower())
        parts = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", word).replace("_", " ").split()
        result.extend(part.lower() for part in parts if part.lower() != word.lower())
    return result


def chunk_id(chunk: Chunk) -> str:
    value = json.dumps(asdict(chunk), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(value.encode()).hexdigest()[:24]


def load_embedder(model_name: str = DEFAULT_EMBEDDING_MODEL):
    from sentence_transformers import SentenceTransformer
    return configure_cpu(SentenceTransformer(model_name, device="cpu", trust_remote_code=False,
        revision=EMBEDDING_REVISION if model_name == DEFAULT_EMBEDDING_MODEL else None))


def encode_checked(embedder, texts):
    vectors = embedder.encode(texts, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False, batch_size=8)
    if not np.isfinite(vectors).all() and hasattr(embedder, "double"):
        warnings.warn("Non-finite float32 embeddings; retrying inference in float64", RuntimeWarning)
        embedder.double()
        vectors = embedder.encode(texts, normalize_embeddings=True,
                                  convert_to_numpy=True, show_progress_bar=False, batch_size=8)
    if not np.isfinite(vectors).all():
        raise ValueError("Embedding model returned non-finite vectors")
    return vectors


def slice_chunk(chunk: Chunk, start: int, end: int) -> Chunk:
    """Slice by character offsets without losing the original citation coordinates."""
    prefix = chunk.text[:start]
    through_last = chunk.text[:end - 1]
    first_line = chunk.start_line + prefix.count("\n")
    last_line = chunk.start_line + through_last.count("\n")
    first_column = (len(prefix.rsplit("\n", 1)[-1]) if "\n" in prefix
                    else chunk.start_column + start)
    last_line_offset = through_last.rfind("\n") + 1
    last_column = end - last_line_offset
    if last_line == chunk.start_line:
        last_column += chunk.start_column
    return Chunk(chunk.text[start:end], chunk.file_path, first_line, last_line,
                 chunk.chunk_type, first_column, last_column)


def fit_token_budget(chunks: list[Chunk], tokenizer, max_tokens: int) -> list[Chunk]:
    """Split until every excerpt fits the model, including special tokens.

    This second pass prevents SentenceTransformer's silent input truncation.
    It prefers line boundaries and retains exact citations even within long lines.
    """
    if max_tokens < 4:
        raise ValueError("Embedding token budget must be at least 4")
    result = []
    pending = list(reversed(chunks))
    while pending:
        chunk = pending.pop()
        count = len(tokenizer.encode(chunk.text, add_special_tokens=True, truncation=False))
        if count <= max_tokens:
            result.append(chunk)
            continue
        if len(chunk.text) < 2:
            raise ValueError("A single character exceeds the embedding token budget")
        middle = len(chunk.text) // 2
        newline = chunk.text.rfind("\n", 0, middle)
        split = newline + 1 if newline >= 0 else middle
        parts = [slice_chunk(chunk, 0, split), slice_chunk(chunk, split, len(chunk.text))]
        pending.extend(reversed([part for part in parts if part.text.strip()]))
    # Nested definitions can produce identical excerpts after splitting.
    return list({chunk_id(chunk): chunk for chunk in result}.values())


class CodeIndex:
    def __init__(self, chunks: list[Chunk], vectors, model_name: str, embedder=None):
        if not chunks:
            raise ValueError("No indexable source chunks found")
        vectors = np.ascontiguousarray(vectors, dtype="float32")
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks) or vectors.shape[1] < 1:
            raise ValueError("Embedding dimensions do not match chunks")
        if not np.isfinite(vectors).all() or (np.linalg.norm(vectors, axis=1) == 0).any():
            raise ValueError("Embeddings must be finite, nonzero vectors")
        faiss.normalize_L2(vectors)
        self.chunks = chunks
        self.ids = [chunk_id(chunk) for chunk in chunks]
        self.model_name = model_name
        self.embedder = embedder
        self.vectors = vectors
        self.faiss = faiss.IndexFlatIP(vectors.shape[1])
        self.faiss.add(vectors)

    @classmethod
    def build(cls, repo_path, model_name=DEFAULT_EMBEDDING_MODEL, embedder=None):
        chunks = chunk_repository(repo_path)
        if not chunks:
            raise ValueError("No indexable source chunks found")
        embedder = embedder if embedder is not None else load_embedder(model_name)
        chunks = fit_token_budget(chunks, embedder.tokenizer, embedder.max_seq_length)
        vectors = encode_checked(embedder, [c.text for c in chunks])
        return cls(chunks, vectors, model_name, embedder)

    def save(self, directory):
        """Use a fresh directory to avoid replacing an existing index accidentally."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        np.save(directory / "vectors.npy", self.vectors, allow_pickle=False)
        faiss.write_index(self.faiss, str(directory / "index.faiss"))
        data = {"version": 1, "model": self.model_name,
                "chunks": [asdict(c) for c in self.chunks]}
        (directory / "index.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, directory, embedder=None):
        directory = Path(directory)
        data = json.loads((directory / "index.json").read_text(encoding="utf-8"))
        if data.get("version") != 1:
            raise ValueError("Unsupported index version; rebuild the index")
        vectors = np.load(directory / "vectors.npy", allow_pickle=False)
        # Rebuild FAISS from validated numeric vectors rather than deserialize a
        # native index from an untrusted file. index.faiss is an export artifact.
        return cls([Chunk(**c) for c in data["chunks"]], vectors, data["model"], embedder)

    def encode_query(self, question: str):
        if self.embedder is None:
            self.embedder = load_embedder(self.model_name)
        tokens = self.embedder.tokenizer.encode(question, add_special_tokens=True, truncation=False)
        if len(tokens) > self.embedder.max_seq_length:
            raise ValueError("Question exceeds the embedding model's token limit")
        vector = np.ascontiguousarray(encode_checked(self.embedder, [question]), dtype="float32")
        if vector.shape != (1, self.faiss.d) or not np.isfinite(vector).all():
            raise ValueError("Query embedding is incompatible with this index")
        faiss.normalize_L2(vector)
        return vector
