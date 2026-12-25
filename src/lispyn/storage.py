"""Small filesystem primitives shared by CLI commands."""
from contextlib import contextmanager
from pathlib import Path
import tempfile

from .compiler import LispynError


def destination(path, suffix, *inputs):
    path = Path(path).expanduser()
    if path.is_symlink() or path.suffix.lower() != suffix:
        raise LispynError(f"Expected a regular {suffix} output, not a link: {path}")
    for source in inputs:
        if source is None:
            continue
        source = Path(source).expanduser()
        if path.resolve() == source.resolve() or (
            path.exists() and source.exists() and path.samefile(source)
        ):
            raise LispynError(f"Output would overwrite input: {source}")
    return path


@contextmanager
def atomic_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".lispyn-") as directory:
        staged = Path(directory) / path.name
        yield staged
        if path.is_file():
            staged.chmod(path.stat().st_mode & 0o777)
        staged.replace(path)
