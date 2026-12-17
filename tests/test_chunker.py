import pytest

from codeqa.chunker import chunk_python_file, chunk_repository


def test_definitions_preserve_decorators_async_and_citations(tmp_path):
    source = (
        "@decorate\n"
        "class Client:\n"
        "    @staticmethod\n"
        "    async def fetch():\n"
        "        return 'result'\n"
        "\n"
        "def outer():\n"
        "    def inner():\n"
        "        return 1\n"
        "    return inner()\n"
    )
    path = tmp_path / "client.py"
    path.write_text(source)
    chunks = chunk_python_file(path)
    assert [(c.chunk_type, c.start_line, c.end_line) for c in chunks] == [
        ("class", 1, 5), ("function", 3, 5),
        ("function", 7, 10), ("function", 8, 9),
    ]
    for chunk in chunks:
        assert chunk.text == "".join(
            source.splitlines(keepends=True)[chunk.start_line - 1:chunk.end_line]
        )
        assert chunk.file_path == str(path)


def test_module_fallback_and_empty_file(tmp_path):
    path = tmp_path / "config.py"
    path.write_text("TIMEOUT = 30\nRETRIES = 3")
    chunk, = chunk_python_file(path)
    assert (chunk.chunk_type, chunk.start_line, chunk.end_line) == ("module", 1, 2)
    assert chunk.text == path.read_text()
    path.write_text("\n  \n")
    assert chunk_python_file(path) == []


def test_python_encoding_cookie(tmp_path):
    path = tmp_path / "legacy.py"
    path.write_bytes("# coding: latin-1\nLABEL = 'café'\n".encode("latin-1"))
    assert "café" in chunk_python_file(path)[0].text


def test_invalid_python_reports_filename(tmp_path):
    path = tmp_path / "broken.py"
    path.write_text("def unfinished(")
    with pytest.raises(SyntaxError) as error:
        chunk_python_file(path)
    assert error.value.filename == str(path)


def test_repository_scanning(tmp_path):
    (tmp_path / "app.py").write_text("def run():\n    pass\n")
    package = tmp_path / "package"
    package.mkdir()
    (package / "config.py").write_text("LIMIT = 10\n")
    (tmp_path / "README.md").write_text("Documentation")
    for name in (".venv", ".git", "__pycache__", "build"):
        excluded = tmp_path / name
        excluded.mkdir()
        (excluded / "broken.py").write_text("invalid python!")
    (tmp_path / "linked.py").symlink_to(tmp_path / "app.py")
    (tmp_path / "linked_package").symlink_to(package, target_is_directory=True)
    chunks = chunk_repository(tmp_path)
    assert [chunk.file_path for chunk in chunks] == ["README.md", "app.py", "package/config.py"]
    assert chunks == chunk_repository(tmp_path)


def test_missing_repository(tmp_path):
    with pytest.raises(NotADirectoryError):
        chunk_repository(tmp_path / "missing")


def assert_citations(chunks, source):
    lines = source.splitlines(keepends=True)
    for chunk in chunks:
        selected = lines[chunk.start_line - 1:chunk.end_line]
        if chunk.end_column is not None:
            selected[-1] = selected[-1][:chunk.end_column]
        selected[0] = selected[0][chunk.start_column:]
        assert chunk.text == "".join(selected)


@pytest.mark.parametrize("suffix", [".md", ".js"])
def test_text_windows_overlap_and_cover_source(tmp_path, suffix):
    from codeqa.chunker import chunk_text_file
    path = tmp_path / ("example" + suffix)
    source = "".join(f"line {i}\n" for i in range(120))
    path.write_text(source)
    chunks = chunk_text_file(path, max_chars=10000)
    assert [(c.start_line, c.end_line) for c in chunks] == [(1, 50), (41, 90), (81, 120)]
    assert all(c.chunk_type == "text" and c.file_path == str(path) for c in chunks)
    assert_citations(chunks, source)


@pytest.mark.parametrize("kind", ["function", "class", "module"])
def test_oversized_python_chunks(tmp_path, kind):
    source = "".join(f"    value_{i} = {i}\n" for i in range(120))
    source = {"function": "@decorator\ndef large():\n", "class": "class Large:\n", "module": ""}[kind] + source
    if kind == "module":
        source = source.replace("    ", "")
    path = tmp_path / "large.py"
    path.write_text(source)
    chunks = chunk_python_file(path, max_lines=20, overlap_lines=5, max_chars=300)
    assert len(chunks) > 1
    assert all(len(c.text) <= 300 and c.end_line - c.start_line < 20 for c in chunks)
    assert all(c.chunk_type == kind for c in chunks)
    assert_citations(chunks, source)
    covered = {i for c in chunks for i in range(c.start_line, c.end_line + 1)}
    assert covered == set(range(1, len(source.splitlines()) + 1))


def test_long_unicode_line_is_bounded_without_losing_text(tmp_path):
    from codeqa.chunker import chunk_text_file
    path = tmp_path / "long.js"
    source = "const text = '" + "é" * 3000 + "';\n"
    path.write_text(source)
    chunks = chunk_text_file(path, max_chars=100)
    assert all(len(c.text) <= 100 for c in chunks)
    assert "".join(c.text for c in chunks) == source
    assert_citations(chunks, source)


@pytest.mark.parametrize("options", [
    {"max_lines": 0}, {"max_chars": 0}, {"overlap_lines": -1}, {"overlap_lines": 50},
])
def test_invalid_limits(tmp_path, options):
    with pytest.raises(ValueError):
        chunk_repository(tmp_path, **options)


def test_text_empty_binary_and_no_final_newline(tmp_path):
    from codeqa.chunker import chunk_text_file
    path = tmp_path / "example.md"
    path.write_text("")
    assert chunk_text_file(path) == []
    path.write_text("one\ntwo\nthree")
    chunks = chunk_text_file(path, max_lines=2, overlap_lines=0)
    assert "".join(c.text for c in chunks) == path.read_text()
    assert_citations(chunks, path.read_text())
    path.write_bytes(b"binary\x00content")
    with pytest.raises(ValueError, match="Binary"):
        chunk_text_file(path)


def test_repository_excludes_unsupported_and_env_files(tmp_path):
    (tmp_path / "app.js").write_text("const answer = 42;")
    (tmp_path / ".env.local").write_text("SECRET=value")
    (tmp_path / ".env.json").write_text('{"SECRET": "value"}')
    (tmp_path / "image.png").write_bytes(b"\x00\xff")
    assert [c.file_path for c in chunk_repository(tmp_path)] == ["app.js"]
