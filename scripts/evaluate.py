"""Reproduce the HTTPX benchmark: python -m scripts.evaluate."""

import argparse
import ast
import hashlib
import importlib.metadata
import json
from pathlib import Path
import statistics
import time

from codeqa.models import EMBEDDING_REVISION, RERANKER_REVISION
from codeqa.indexer import CodeIndex
from codeqa.retriever import MODES, Retriever


def resolve_evidence(root: Path, item: dict) -> int:
    """Resolve a reviewed symbol + unique source anchor to an exact gold line."""
    source = (root / item['file']).read_text(encoding='utf-8')
    nodes = ast.parse(source).body
    for name in item['symbol'].split('.'):
        matches = [node for node in nodes if getattr(node, 'name', None) == name]
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous symbol: {item['symbol']}")
        node = matches[0]
        nodes = getattr(node, 'body', [])
    lines = source.splitlines()
    found = [line for line in range(node.lineno, node.end_lineno + 1)
             if item['anchor'] in lines[line - 1]]
    if len(found) != 1:
        raise ValueError(f"Missing or ambiguous anchor: {item['symbol']} / {item['anchor']}")
    return found[0]


def first_relevant_rank(hits, file_path, line, anchor):
    for rank, hit in enumerate(hits, 1):
        if (hit.chunk.file_path == file_path and hit.chunk.start_line <= line <= hit.chunk.end_line
                and anchor in hit.chunk.text):
            return rank
    return None


def metrics(ranks: list[int | None]) -> dict:
    if not ranks:
        raise ValueError('Evaluation set cannot be empty')
    return {
        'recall@5': sum(rank is not None and rank <= 5 for rank in ranks) / len(ranks),
        'recall@10': sum(rank is not None and rank <= 10 for rank in ranks) / len(ranks),
        'mrr@30': sum(1 / rank if rank else 0 for rank in ranks) / len(ranks),
    }


def run(output: Path, index_dir: Path, questions_path: Path):
    import httpx
    if index_dir.exists():
        raise FileExistsError("Index destination already exists; use --index with a new directory")
    dataset = json.loads(questions_path.read_text())
    if httpx.__version__ != dataset['version']:
        raise ValueError(f"Install httpx=={dataset['version']} to reproduce this benchmark")
    root = Path(httpx.__file__).parent
    # Freeze labels before constructing retrieval results; fail rather than
    # silently evaluate a question whose ground truth is absent from the corpus.
    questions = [dict(item, line=resolve_evidence(root, item)) for item in dataset['questions']]
    index = CodeIndex.build(root)
    for item in questions:
        if not any(c.file_path == item['file'] and c.start_line <= item['line'] <= c.end_line
                   and item['anchor'] in c.text for c in index.chunks):
            raise ValueError(f"Ground truth not indexable: {item['question']}")
    index.save(index_dir)
    retriever = Retriever(index)
    # Warm all models before timing. Warm-up does not change questions or labels.
    retriever.search('HTTP request', top_k=1)
    rows = []
    details = {}
    for mode in MODES:
        ranks, durations, records = [], [], []
        for item in questions:
            start = time.perf_counter()
            hits = retriever.search(item['question'], mode=mode, top_k=30, candidates=30)
            durations.append((time.perf_counter() - start) * 1000)
            rank = first_relevant_rank(hits, item['file'], item['line'], item['anchor'])
            ranks.append(rank)
            records.append({**item, 'first_relevant_rank': rank,
                            'retrieved_ids': [hit.chunk_id for hit in hits]})
        rows.append({'mode': mode, **metrics(ranks), 'median_ms': statistics.median(durations)})
        details[mode] = records
    digest = hashlib.sha256()
    for path in sorted(root.rglob('*.py')):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    report = {'target': f"httpx=={httpx.__version__}", 'source_sha256': digest.hexdigest(),
              'questions_sha256': hashlib.sha256(questions_path.read_bytes()).hexdigest(),
              'questions': len(questions), 'chunks': len(index.chunks),
              'files': len({c.file_path for c in index.chunks}),
              'embedding_model': index.model_name, 'reranker': retriever.reranker_name,
              'embedding_revision': EMBEDDING_REVISION, 'reranker_revision': RERANKER_REVISION,
              'inference_dtype': str(next(index.embedder.parameters()).dtype),
              'candidate_pool': 30, 'results': rows, 'details': details,
              'packages': {name: importlib.metadata.version(name) for name in
                           ['sentence-transformers', 'torch', 'faiss-cpu', 'rank-bm25', 'httpx']}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('| Mode | Recall@5 | Recall@10 | MRR@30 | Median ms |')
    print('|---|---:|---:|---:|---:|')
    for row in rows:
        print(f"| {row['mode']} | {row['recall@5']:.3f} | {row['recall@10']:.3f} | {row['mrr@30']:.3f} | {row['median_ms']:.1f} |")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('eval/results.json'))
    parser.add_argument('--index', type=Path, default=Path('.codeqa/httpx-index'))
    parser.add_argument('--questions', type=Path, default=Path('eval/questions.json'))
    args = parser.parse_args()
    run(args.output, args.index, args.questions)
