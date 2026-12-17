"""Run with python -m codeqa.cli --help."""

import json
from pathlib import Path

import typer

from codeqa.indexer import CodeIndex, DEFAULT_EMBEDDING_MODEL
from codeqa.retriever import MODES, Retriever

app = typer.Typer(no_args_is_help=True, help="Index and ask questions about local source code.")


@app.command("index")
def index_repository(
    repo: Path = typer.Argument(..., exists=True, file_okay=False),
    output: Path = typer.Option(Path(".codeqa/index"), "--output", "-o"),
    embedding_model: str = typer.Option(DEFAULT_EMBEDDING_MODEL),
):
    """Build a persistent BM25-ready/FAISS index in a new output directory."""
    if output.exists():
        raise typer.BadParameter("Output already exists; choose a new directory")
    try:
        index = CodeIndex.build(repo, embedding_model)
        index.save(output)
    except (ValueError, OSError, SyntaxError) as error:
        typer.echo(f"Indexing failed: {error}", err=True)
        raise typer.Exit(1) from error
    typer.echo(json.dumps({"index": str(output), "chunks": len(index.chunks),
                           "files": len({c.file_path for c in index.chunks}),
                           "embedding_model": index.model_name}, indent=2))


@app.command()
def query(
    question: str,
    index: Path = typer.Option(Path(".codeqa/index")),
    mode: str = typer.Option("hybrid-rerank", help=", ".join(MODES)),
    top_k: int = typer.Option(5, min=1, max=100),
    candidates: int = typer.Option(30, min=1, max=1000),
    generate: bool = typer.Option(False, "--generate", help="Generate a cited answer using the configured LLM API."),
):
    """Return ranked excerpts and scores; optionally generate a cited answer."""
    try:
        if generate:
            from codeqa.generator import validate_generation_config
            validate_generation_config()
        retriever = Retriever(CodeIndex.load(index))
        hits = retriever.search(question, mode=mode, top_k=top_k, candidates=candidates)
        result = {"question": question, "mode": mode, "results": [hit.to_dict() for hit in hits]}
        if generate:
            from codeqa.generator import generate_answer
            result.update(generate_answer(question, hits))
    except (ValueError, OSError, RuntimeError) as error:
        typer.echo(f"Query failed: {error}", err=True)
        raise typer.Exit(1) from error
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    app()
