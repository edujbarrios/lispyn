"""Bounded local execution, with fresh kernels and immutable sweep inputs."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import time

import nbformat

from .compiler import LispynError
from .notebooks import execute_notebook, write_notebook
from .parameterization import build_sweep
from .storage import atomic_file


def run_sweep(nb, grid, directory, cwd, jobs=1, resume=False):
    if not 1 <= jobs <= 16:
        raise LispynError("Use 1 to 16 parallel kernels")
    directory = Path(directory).expanduser().resolve()
    # Regenerate from trusted input, never execute a notebook from the output directory.
    with tempfile.TemporaryDirectory() as work:
        manifest = build_sweep(nb, grid, Path(work) if resume else directory)
        if resume and manifest.read_bytes() != (directory / "sweep.json").read_bytes():
            raise LispynError("Source or grid changed since the previous sweep")
        variants = json.loads(manifest.read_text(encoding="utf-8"))["variants"]

        def run(entry):
            source = manifest.parent / entry["notebook"]
            target = directory / (source.stem + ".executed.ipynb")
            if target.is_symlink():
                raise LispynError(f"Unexpected link: {target}")
            variant = nbformat.read(source, as_version=4)
            digest = sha256(source.read_bytes()).hexdigest()
            if target.exists():
                if resume:
                    old = nbformat.read(target, as_version=4)
                    if old.metadata.lispyn.get("completed_input") == digest:
                        return "skipped"
                raise LispynError(f"Existing output does not match: {target}")
            execute_notebook(variant, cwd=cwd)
            variant.metadata.lispyn["completed_input"] = digest
            write_notebook(variant, target)
            return "completed"

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            outcomes = list(pool.map(run, variants))
    return {key: outcomes.count(key) for key in ("completed", "skipped")}


def watch(source, output, execute, interval, main):
    if not 0.1 <= interval <= 3600:
        raise LispynError("Polling interval must be between 0.1 and 3600 seconds")
    last = None
    try:
        while True:
            try:
                current = sha256(source.read_bytes()).digest()
            except FileNotFoundError:
                current = None
            if current is not None and current != last:
                main(["execute" if execute else "build", str(source), "-o", str(output)])
            last = current
            time.sleep(interval)
    except KeyboardInterrupt:
        return 0
