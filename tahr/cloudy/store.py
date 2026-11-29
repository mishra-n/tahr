"""Where grids live on disk, and where Cloudy itself is installed.

Grids and raw Cloudy output are large. The store root is ``$TAHR_CLOUDY_GRIDS`` or the
``[cloudy] grids`` entry of the config file (see :mod:`tahr.config`); a grid ``<name>`` is the
directory ``<root>/<name>/`` holding ``spec.yaml``, ``input_files/``, ``output_files/``,
``status.jsonl`` and the assembled ``grid.npz``. Grids converted from plain-text
``full_grid.dat`` tables sit under ``<root>/legacy/<name>.npz``.

The Cloudy executable and data directory are found the same way (``$CLOUDY_EXE``,
``$CLOUDY_DATA_PATH``, or ``[cloudy] exe`` / ``data``). ``[cloudy] protect`` (or
``$TAHR_CLOUDY_PROTECT``) lists directories that :func:`tahr.cloudy.runner.run_grid` refuses
to write under, for sites where some drive must not receive bulky output.
"""

from __future__ import annotations

import os
from pathlib import Path

from ..config import ConfigError, get_setting, require_setting

__all__ = [
    "grid_root",
    "grid_dir",
    "resolve_grid",
    "list_grids",
    "protected_roots",
    "protected_root_of",
    "cloudy_executable",
    "cloudy_data_path",
]


def grid_root() -> Path:
    """Root directory of the grid store; raises :class:`tahr.config.ConfigError` when unset."""
    root = require_setting("cloudy", "grids", what="The Cloudy grid store", argument="an explicit grid path")
    return Path(root).expanduser()


def grid_dir(name: str) -> Path:
    return grid_root() / name


def resolve_grid(name_or_path: str | Path) -> Path:
    """Find the ``grid.npz`` for a grid name, a grid directory or an explicit ``.npz`` path."""
    p = Path(name_or_path).expanduser()
    candidates = []
    if p.suffix == ".npz":
        candidates.append(p)
    candidates.append(p / "grid.npz")
    try:
        root: Path | None = grid_root()
    except ConfigError:
        root = None
    if root is not None:
        candidates += [
            root / str(name_or_path) / "grid.npz",
            root / f"{name_or_path}.npz",            # e.g. "legacy/<name>"
            root / "legacy" / f"{name_or_path}.npz",  # bare legacy grid name
        ]
    for c in candidates:
        if c.is_file():
            return c
    where = f"grid root {root}" if root is not None else "no grid root configured"
    raise FileNotFoundError(
        f"no grid found for {name_or_path!r}; looked at {[str(c) for c in candidates]} "
        f"({where}; set TAHR_CLOUDY_GRIDS or [cloudy] grids in the config file)"
    )


def list_grids() -> list[str]:
    """Names of the grids in the configured grid store.

    Returns
    -------
    list of str
        Each subdirectory of :func:`grid_root` that holds ``grid.npz`` or ``spec.yaml``,
        sorted, then ``legacy/<name>`` for each ``.npz`` file in ``<root>/legacy``. Empty
        when no grid root is configured or the directory does not exist.
    """
    try:
        root = grid_root()
    except ConfigError:
        return []
    if not root.is_dir():
        return []
    names = [d.name for d in sorted(root.iterdir()) if (d / "grid.npz").is_file() or (d / "spec.yaml").is_file()]
    legacy = root / "legacy"
    if legacy.is_dir():
        names += [f"legacy/{f.stem}" for f in sorted(legacy.glob("*.npz"))]
    return names


def _resolved(path: str | Path) -> Path:
    try:
        return Path(path).expanduser().resolve()
    except OSError:
        return Path(path).expanduser().absolute()


def protected_roots() -> tuple[Path, ...]:
    """Directories grid output must not be written under (empty unless the site configures some)."""
    raw = get_setting("cloudy", "protect")
    if not raw:
        return ()
    return tuple(_resolved(part) for part in raw.split(os.pathsep) if part.strip())


def protected_root_of(path: str | Path) -> Path | None:
    """The protected directory that contains ``path``, or ``None``."""
    resolved = _resolved(path)
    for root in protected_roots():
        if resolved == root or root in resolved.parents:
            return root
    return None


def cloudy_executable(explicit: str | Path | None = None) -> Path:
    """The Cloudy binary: explicit argument, ``$CLOUDY_EXE``, ``$cloudy``, or the config file."""
    for cand in (explicit, os.environ.get("CLOUDY_EXE"), os.environ.get("cloudy"), get_setting("cloudy", "exe")):
        if cand:
            p = Path(cand).expanduser()
            if p.is_file():
                return p
    raise FileNotFoundError(
        "no Cloudy executable found; pass cloudy_exe=, set CLOUDY_EXE, or add 'exe = ...' under [cloudy] "
        "in the tahr config file"
    )


def cloudy_data_path(explicit: str | Path | None = None) -> Path:
    """The Cloudy data directory (needed in the subprocess env as ``CLOUDY_DATA_PATH``)."""
    for cand in (explicit, os.environ.get("CLOUDY_DATA_PATH"), get_setting("cloudy", "data")):
        if cand:
            p = Path(cand).expanduser()
            if p.is_dir():
                return p
    raise FileNotFoundError(
        "no Cloudy data directory found; pass data_path=, set CLOUDY_DATA_PATH, or add 'data = ...' under "
        "[cloudy] in the tahr config file"
    )
