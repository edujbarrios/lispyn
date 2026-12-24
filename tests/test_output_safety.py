from unittest.mock import patch

import nbformat
import pytest

from lispyn import cli, notebooks


@pytest.mark.parametrize("command", ["build", "execute"])
@pytest.mark.parametrize("alias", ["source", "symlink", "hardlink"])
def test_source_protected(tmp_path, command, alias):
    source = tmp_path / "study.hy"
    source.write_text("(print 1)")
    output = tmp_path / "out.ipynb"
    if alias == "source":
        output = source
    elif alias == "symlink":
        output.symlink_to(source)
    else:
        output.hardlink_to(source)
    with patch.object(cli, "build_notebook") as build:
        assert cli.main([command, str(source), "-o", str(output)]) == 1
        build.assert_not_called()
    assert source.read_text() == "(print 1)"


def test_failed_rerun(tmp_path):
    source = tmp_path / "study.hy"
    source.write_text("(print 1)")
    output = source.with_suffix(".ipynb")
    output.write_bytes(b"previous")
    with patch.object(cli, "execute_notebook", side_effect=RuntimeError("kernel")):
        assert cli.main(["execute", str(source)]) == 1
    assert output.read_bytes() == b"previous"
    recovery, = tmp_path.glob("study.failed-*.ipynb")
    assert nbformat.read(recovery, as_version=4).cells


def test_atomic_write(tmp_path):
    def fail(nb, path):
        path.write_bytes(b"incomplete")
        raise OSError("disk full")

    output = tmp_path / "study.ipynb"
    output.write_bytes(b"previous")
    with patch.object(nbformat, "write", side_effect=fail), pytest.raises(OSError):
        notebooks.write_notebook(nbformat.v4.new_notebook(), output)
    assert list(tmp_path.iterdir()) == [output]
    assert output.read_bytes() == b"previous"


def test_multiline_marker(tmp_path):
    code = '(setv prompt "start\n; %% [markdown]\nend")'
    text = code + "\n; %%\n(print prompt)"
    assert notebooks.split_sections(text) == [("code", code), ("code", "(print prompt)")]
    source = tmp_path / "prompt.hy"
    source.write_text(text)
    with patch.object(notebooks, "_parse_sections", wraps=notebooks._parse_sections) as parse:
        assert len(notebooks.build_notebook(source).cells) == 3
        parse.assert_called_once_with(text)
