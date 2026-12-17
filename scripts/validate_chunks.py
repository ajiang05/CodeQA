"""Run from the project root: python -m scripts.validate_chunks /path/to/repo."""

import argparse
from collections import Counter
import json
from pathlib import Path
import tokenize

from codeqa.chunker import chunk_repository


def validate_repository(repo_path: str) -> dict:
    # Resolve the input to an absolute path and scan with the default chunk limits.
    root = Path(repo_path).resolve()
    chunks = chunk_repository(root)
    # Cache each file's original lines so overlapping chunks do not cause
    # the same file to be read from disk repeatedly.
    sources = {}
    for chunk in chunks:
        if chunk.file_path not in sources:
            path = root / chunk.file_path
            # Match the chunker's decoding: Python may declare its encoding
            # in a source comment; other supported text files use UTF-8.
            if path.suffix.lower() == ".py":
                with tokenize.open(path) as stream:
                    source = stream.read()
            else:
                source = path.read_text(encoding="utf-8")
            # Keep newline characters so we can reconstruct the exact excerpt.
            sources[chunk.file_path] = source.splitlines(keepends=True)
        lines = sources[chunk.file_path]
        # Citation lines must exist in the source and run from first to last.
        # A failed assertion stops validation and reports the offending file.
        assert 1 <= chunk.start_line <= chunk.end_line <= len(lines), chunk.file_path
        # Citation lines are 1-based and inclusive; Python slices are 0-based
        # with an exclusive endpoint, so only the start needs subtracting by 1.
        selected = lines[chunk.start_line - 1:chunk.end_line]
        # Long lines may be split across chunks. Trim to the recorded columns
        # to recover only this chunk's portion. Trim the end first so a chunk
        # within a single line still uses the original source column positions.
        if chunk.end_column is not None:
            selected[-1] = selected[-1][:chunk.end_column]
        selected[0] = selected[0][chunk.start_column:]
        # Verify the actual text matches the citation, including whitespace.
        assert chunk.text == "".join(selected), chunk.file_path
        # Check the default character and line budgets. These are not token
        # counts; model-specific token limits need a separate tokenizer check.
        assert len(chunk.text) <= 1000, chunk.file_path
        assert chunk.end_line - chunk.start_line + 1 <= 50, chunk.file_path
    # An empty scan should not count as successful validation.
    assert chunks, "No nonempty chunks found"
    # Scan again: the chunk contents, metadata, and ordering must be identical.
    assert chunks == chunk_repository(root), "Repository scan was not deterministic"
    # This report is reached only if all assertions pass. Counter totals the
    # chunks of each type (function, class, module, or text).
    return {
        "repository": root.name,
        "files": len(sources),
        "chunks": len(chunks),
        "types": dict(Counter(c.chunk_type for c in chunks)),
        "max_chunk_characters": max(len(c.text) for c in chunks),
        "citation_mismatches": 0,
        "deterministic": True,
    }


if __name__ == "__main__":
    # Run this block only when launched as a script, not when imported.
    # argparse reads the repository path supplied on the command line.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo_path")
    args = parser.parse_args()
    # Print the validation summary as readable, indented JSON.
    print(json.dumps(validate_repository(args.repo_path), indent=2))
