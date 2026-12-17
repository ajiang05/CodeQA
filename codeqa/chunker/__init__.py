"""Split Python source into searchable chunks with exact source locations."""

import ast
from bisect import bisect_right
import os
import tokenize
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Chunk:
    # Keep the code together with its location so answers can cite the source.
    # Line numbers are 1-based, and both start_line and end_line are included.
    text: str
    file_path: str
    start_line: int
    end_line: int
    chunk_type: str
    # Zero-based character columns; end_column is exclusive on end_line.
    # None means the citation includes the entire last line.
    start_column: int = 0
    end_column: int | None = None


def _validate_limits(max_lines: int, overlap_lines: int, max_chars: int) -> None:
    if max_lines < 1 or max_chars < 1 or not 0 <= overlap_lines < max_lines:
        raise ValueError("Require max_lines > 0, max_chars > 0, and 0 <= overlap_lines < max_lines")


def _split_chunk(chunk: Chunk, max_lines: int, overlap_lines: int, max_chars: int) -> list[Chunk]:
    """Prefer whole-line windows; split individual long lines only when necessary."""
    lines = chunk.text.splitlines(keepends=True)
    if len(lines) <= max_lines and len(chunk.text) <= max_chars:
        return [chunk] if chunk.text.strip() else []
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    result = []
    start = 0
    while start < len(chunk.text):
        first_line = bisect_right(offsets, start) - 1
        end = min(offsets[min(first_line + max_lines, len(lines))], start + max_chars)
        # If the character budget cuts a line, stop at the preceding full line
        # when possible. Otherwise split the long line and retain its columns.
        boundary = offsets[bisect_right(offsets, end) - 1]
        if boundary > start:
            end = boundary
        last_line = bisect_right(offsets, end - 1) - 1
        text = chunk.text[start:end]
        if text.strip():
            result.append(Chunk(
                text, chunk.file_path, chunk.start_line + first_line,
                chunk.start_line + last_line, chunk.chunk_type,
                start - offsets[first_line], end - offsets[last_line],
            ))
        if end == len(chunk.text):
            break
        # Reuse up to overlap_lines complete lines, but always move forward.
        # A partial-line split advances directly to its end without overlap.
        if end == offsets[last_line + 1]:
            candidate = offsets[max(first_line + 1, last_line + 1 - overlap_lines)]
            start = candidate if candidate > start else end
        else:
            start = end
    return result


def chunk_text_file(
    file_path: str | Path, *, max_lines: int = 50,
    overlap_lines: int = 10, max_chars: int = 1000,
) -> list[Chunk]:
    """Split UTF-8 text into bounded overlapping windows with source locations."""
    _validate_limits(max_lines, overlap_lines, max_chars)
    path = Path(file_path)
    source = path.read_text(encoding="utf-8")
    if "\x00" in source:
        raise ValueError(f"Binary content in text file: {path}")
    chunk = Chunk(source, str(path), 1, len(source.splitlines()), "text")
    return _split_chunk(chunk, max_lines, overlap_lines, max_chars)


def chunk_python_file(
    file_path: str | Path, *, max_lines: int = 50,
    overlap_lines: int = 10, max_chars: int = 1000,
) -> list[Chunk]:
    """Extract definitions, including nested definitions, in source order.

    Classes and their methods intentionally overlap to support both class-level
    and method-level questions. Decorators are included in each definition.
    Files without definitions become module chunks. Oversized chunks are split
    into bounded windows, preserving their type and source locations.
    """
    _validate_limits(max_lines, overlap_lines, max_chars)
    file_path = Path(file_path)
    # Respect Python encoding declarations, including files that are not UTF-8.
    with tokenize.open(file_path) as source_file:
        source = source_file.read()
    # An abstract syntax tree (AST) identifies code structures such as functions
    # and classes without relying on text patterns or fixed-size splits.
    tree = ast.parse(source, filename=str(file_path))
    # Preserve newlines so each chunk retains the original code formatting.
    lines = source.splitlines(keepends=True)
    chunks = []

    # Visit nested structures too: methods and inner functions get their own chunks.
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        # A definition's line number excludes its decorators, so start at the
        # earliest decorator when one is present (for example, @staticmethod).
        start_line = min([node.lineno] + [item.lineno for item in node.decorator_list])
        end_line = node.end_lineno
        assert end_line is not None
        chunks.append(Chunk(
            # Convert 1-based source lines to a 0-based slice. The exclusive
            # slice endpoint naturally includes the definition's last line.
            text="".join(lines[start_line - 1:end_line]),
            file_path=str(file_path),
            start_line=start_line,
            end_line=end_line,
            chunk_type="class" if isinstance(node, ast.ClassDef) else "function",
        ))

    # Keep useful files containing only imports or constants; skip blank files.
    if not chunks and source.strip():
        chunks.append(Chunk(source, str(file_path), 1, len(lines), "module"))
    # AST traversal is not source order. Sort by location, putting a larger
    # enclosing definition first if two chunks start on the same line.
    bounded_chunks = [
        part for chunk in chunks
        for part in _split_chunk(chunk, max_lines, overlap_lines, max_chars)
    ]
    return sorted(bounded_chunks, key=lambda chunk: (chunk.start_line, chunk.start_column, -chunk.end_line))


# Avoid indexing installed dependencies, version-control data, and build output.
EXCLUDED_DIRECTORIES = {
    ".git", ".codeqa", ".venv", "venv", "env", "__pycache__", ".pytest_cache",
    ".mypy_cache", ".ruff_cache", "node_modules", "build", "dist",
}


TEXT_EXTENSIONS = {
    ".md", ".mdx", ".rst", ".txt", ".js", ".jsx", ".ts", ".tsx",
    ".json", ".yaml", ".yml", ".toml", ".html", ".css", ".scss",
    ".java", ".go", ".rs", ".c", ".h", ".cpp", ".hpp", ".sh", ".sql",
}


def chunk_repository(
    repo_path: str | Path, *, max_lines: int = 50,
    overlap_lines: int = 10, max_chars: int = 1000,
) -> list[Chunk]:
    """Chunk Python and supported text files deterministically, using repository-relative paths.

    Skip symlinks and common dependency/build directories. Invalid Python or
    unreadable files raise an error rather than silently omitting source code.
    """
    _validate_limits(max_lines, overlap_lines, max_chars)
    root = Path(repo_path).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Repository directory does not exist: {root}")

    chunks = []
    for directory, directories, filenames in os.walk(root, followlinks=False):
        # Modify the list in place so os.walk never enters excluded folders.
        # Sorting folders and files makes repeated scans use the same order.
        directories[:] = sorted(
            name for name in directories
            if name not in EXCLUDED_DIRECTORIES
            and not (Path(directory) / name).is_symlink()
        )
        for filename in sorted(filenames):
            path = Path(directory) / filename
            # Explicitly allow text formats; do not read arbitrary binary files
            # or .env variants. Symlinks may lead outside the repository.
            suffix = path.suffix.lower()
            if (path.is_symlink() or path.name.startswith(".env")
                    or suffix not in TEXT_EXTENSIONS | {".py"}):
                continue
            chunker = chunk_python_file if suffix == ".py" else chunk_text_file
            for chunk in chunker(path, max_lines=max_lines,
                                 overlap_lines=overlap_lines, max_chars=max_chars):
                # Store portable paths such as "codeqa/cli.py" instead of a
                # machine-specific absolute path. Use forward slashes consistently.
                chunk.file_path = path.relative_to(root).as_posix()
                chunks.append(chunk)
    return chunks
