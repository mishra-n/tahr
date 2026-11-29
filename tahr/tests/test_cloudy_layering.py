"""tahr.cloudy must stay JAX-free (static source scan, as tahr/tests/test_fastlike.py does)."""

from __future__ import annotations

import re
from pathlib import Path

import tahr.cloudy

_FORBIDDEN = re.compile(r"^\s*(import\s+(jax|equinox|optimistix|interpax|exojax)\b|from\s+(jax|equinox|optimistix|interpax|exojax)\b)", re.M)


def test_no_jax_imports_in_cloudy_package():
    pkg_dir = Path(tahr.cloudy.__file__).parent
    offenders = []
    for path in sorted(pkg_dir.glob("*.py")):
        if _FORBIDDEN.search(path.read_text()):
            offenders.append(path.name)
    assert not offenders, f"JAX-family imports found in tahr.cloudy: {offenders}"


def test_grid_tools_do_not_import_tahr_core():
    """runner/parse/assemble/spec/grid depend only on tahr.cloudy (and numpy/scipy/yaml)."""
    pkg_dir = Path(tahr.cloudy.__file__).parent
    pat = re.compile(r"^\s*(from\s+tahr(?!\.cloudy)\S*\s+import|import\s+tahr(?!\.cloudy)\b)", re.M)
    for name in ("spec.py", "parse.py", "assemble.py", "grid.py", "store.py", "species.py", "abundances.py"):
        text = (pkg_dir / name).read_text()
        assert not pat.search(text), f"{name} imports tahr core"
