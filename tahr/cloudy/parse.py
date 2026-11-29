"""Readers for Cloudy output files: ``.col`` (species column densities), ``.avr`` (averages),
``.cool``/``.heat`` (zone-by-zone cooling and heating rates) and ``.out`` (the main log, used
for provenance and run status).

Only the parts of ``.out`` that the assembler needs are kept in the ``.outdigest`` files the
runner writes when it deletes the 300-450 KB logs: the header (Cloudy version, the note
about a modified UVB table, the continuum summary with ``U(1.0----)``, the composition
block), every "Calculation stopped because" line, every warning/caution/problem line and the
final "Cloudy ends" / exit lines. :func:`parse_out_text` accepts either the full log or a digest.
"""

from __future__ import annotations

import gzip
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Mapping

from .abundances import parse_composition_block

__all__ = [
    "OutSummary",
    "read_species_columns",
    "read_averages",
    "read_cooling",
    "read_heating",
    "read_out_text",
    "parse_out_text",
    "read_out_summary",
    "digest_out_text",
    "STOP_REASON_CODES",
]

_COL_PREFIX = "#column density "

_RE_EXEC = re.compile(r"ExecTime\(s\)\s+([\d.]+)")
_RE_ENDS = re.compile(r"Cloudy ends:\s+(\d+)\s+zones?,\s+(\d+)\s+iterations?([^\n]*)")
_RE_COUNT = re.compile(r"(\d+)\s+(warning|caution|problem)")
_RE_U = re.compile(r"U\(1\.0----\):\s*([0-9.]+E[+-]?\d+|[0-9.]+)")
_RE_STOP = re.compile(r"Calculation stopped because (.+?)\.\s+Iteration")
_RE_VERSION = re.compile(r"Cloudy\s+(\d+\.\d+(?:\.\d+)?)")
_RE_METALS = re.compile(r"^\s*\*\s*metals\s+(-?[\d.]+)\s+log", re.MULTILINE)

#: Compact codes for the stop reason, stored in the grid ``extras``.
STOP_REASON_CODES: Mapping[str, int] = {
    "unknown": 0,
    "H column dens reached": 1,
    "H0 column dens reached": 2,
    "outer radius reached": 3,
    "lowest Te reached": 4,
    "zone limit reached": 5,
    "other": 9,
}


@dataclass(frozen=True)
class OutSummary:
    """What the assembler keeps from a ``.out`` file."""

    exited_ok: bool
    exec_time_s: float
    n_zones: int | None
    n_iterations: int | None
    n_warnings: int
    n_cautions: int
    n_problems: int
    log_U_1ryd: float
    version: str | None
    stop_reason: str | None
    metals_log: float | None
    composition: dict[str, float] = field(default_factory=dict)
    modified_data_note: bool = False

    @property
    def stop_code(self) -> int:
        if self.stop_reason is None:
            return STOP_REASON_CODES["unknown"]
        return STOP_REASON_CODES.get(self.stop_reason, STOP_REASON_CODES["other"])

    def to_dict(self) -> dict:
        return asdict(self)


def read_species_columns(path: str | Path) -> dict[str, float]:
    """Parse a ``save species column density`` file into ``{cloudy_label: N [cm^-2]}``.

    The header is one tab-separated line whose first token is literally
    ``"#column density H"`` (the label of neutral hydrogen glued to the title), followed by
    one tab-separated line of values.
    """
    header: str | None = None
    values: str | None = None
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if not line.strip():
                continue
            if header is None:
                if not line.startswith("#"):
                    raise ValueError(f"{path}: expected a '#column density' header, got {line[:40]!r}")
                header = line
                continue
            values = line
            break
    if header is None or values is None:
        raise ValueError(f"{path}: missing header/value lines")
    if header.startswith(_COL_PREFIX):
        header = header[len(_COL_PREFIX):]
    else:
        header = header.lstrip("#").strip()
        if header.lower().startswith("column density"):
            header = header[len("column density"):].strip()
    labels = [t for t in header.split("\t") if t != ""]
    tokens = [t for t in values.split("\t") if t != ""]
    if len(labels) != len(tokens):
        labels = header.split()
        tokens = values.split()
        if len(labels) != len(tokens):
            raise ValueError(f"{path}: {len(labels)} labels but {len(tokens)} values")
    out: dict[str, float] = {}
    for label, token in zip(labels, tokens):
        out[label.strip()] = float(token)
    return out


def read_averages(path: str | Path) -> dict[str, float]:
    """Parse a ``save averages`` file with the ``temperature, hydrogen 1`` request -> ``{"T_H_K": K}``."""
    with open(path, encoding="utf-8") as fh:
        lines = [ln.strip() for ln in fh if ln.strip()]
    for line in lines:
        if line.startswith("#"):
            continue
        for tok in line.split():
            try:
                val = float(tok)
            except ValueError:
                continue
            if math.isfinite(val) and val > 0:
                return {"T_H_K": val}
    raise ValueError(f"{path}: no temperature value found")


def _read_rates(path: str | Path, kind: str) -> dict[str, float]:
    """Last-zone ``Htot``/``Ctot``/``T`` from a ``save cooling`` or ``save heating`` file.

    Both formats share their first four columns -- ``depth cm``, ``Temp K``, ``Htot
    erg/cm3/s``, ``Ctot erg/cm3/s`` -- and then diverge into a variable number of
    ``label fraction`` pairs, so only the leading four are read. The last zone is the one the
    ionic columns are dominated by and the one the legacy ``full_grid.dat`` tables report.
    """
    last = None
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            bits = line.split("\t") if "\t" in line else line.split()
            if len(bits) < 4:
                continue
            try:
                depth, temp, htot, ctot = (float(bits[i]) for i in range(4))
            except ValueError:
                continue
            last = {"depth_cm": depth, "T_K": temp, "Htot": htot, "Ctot": ctot}
    if last is None:
        raise ValueError(f"{path}: no {kind} zone rows found")
    return last


def read_cooling(path: str | Path) -> dict[str, float]:
    """Last zone of a ``save cooling`` file -> ``{"depth_cm", "T_K", "Htot", "Ctot"}`` (erg/cm3/s)."""
    return _read_rates(path, "cooling")


def read_heating(path: str | Path) -> dict[str, float]:
    """Last zone of a ``save heating`` file -> ``{"depth_cm", "T_K", "Htot", "Ctot"}`` (erg/cm3/s)."""
    return _read_rates(path, "heating")


def read_out_text(path: str | Path) -> str:
    """Read a ``.out``, ``.out.gz`` or ``.outdigest`` file as text."""
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    return path.read_text(encoding="utf-8", errors="replace")


def parse_out_text(text: str) -> OutSummary:
    """Extract status and provenance from the text of a Cloudy ``.out`` (or its digest)."""
    exited_ok = "Cloudy exited OK" in text
    exec_matches = _RE_EXEC.findall(text)
    exec_time = float(exec_matches[-1]) if exec_matches else float("nan")
    n_zones = n_iter = None
    n_warn = n_caut = n_prob = 0
    ends = _RE_ENDS.findall(text)
    if ends:
        zones, iters, rest = ends[-1]
        n_zones, n_iter = int(zones), int(iters)
        for count, kind in _RE_COUNT.findall(rest):
            if kind == "warning":
                n_warn = int(count)
            elif kind == "caution":
                n_caut = int(count)
            else:
                n_prob = int(count)
    u_matches = _RE_U.findall(text)
    log_u = math.log10(float(u_matches[0])) if u_matches and float(u_matches[0]) > 0 else float("nan")
    stops = _RE_STOP.findall(text)
    stop_reason = stops[-1].strip() if stops else None
    vm = _RE_VERSION.search(text[:2000])
    version = vm.group(1) if vm else None
    mm = _RE_METALS.search(text)
    metals_log = float(mm.group(1)) if mm else None
    composition = parse_composition_block(text)
    return OutSummary(
        exited_ok=exited_ok,
        exec_time_s=exec_time,
        n_zones=n_zones,
        n_iterations=n_iter,
        n_warnings=n_warn,
        n_cautions=n_caut,
        n_problems=n_prob,
        log_U_1ryd=log_u,
        version=version,
        stop_reason=stop_reason,
        metals_log=metals_log,
        composition=composition,
        modified_data_note="using modified data" in text,
    )


def read_out_summary(path: str | Path) -> OutSummary:
    """:func:`parse_out_text` on a ``.out`` / ``.out.gz`` / ``.outdigest`` file."""
    return parse_out_text(read_out_text(path))


def digest_out_text(text: str, *, n_head_lines: int = 60) -> str:
    """Keep the informative lines of a ``.out`` so the full log can be deleted.

    Head lines carry the version, the "using modified data" note, the continuum summary
    (``U(1.0----)``) and the composition block; the remaining kept lines are the per-iteration
    stop reasons, warnings/cautions/problems and the final "Cloudy ends" and exit lines.
    """
    lines = text.splitlines()
    head = lines[:n_head_lines]
    keep: list[str] = []
    for line in lines[n_head_lines:]:
        s = line.strip()
        if (
            "Calculation stopped because" in line
            or s.startswith(("W-", "C-", "PROBLEM"))
            or "Cloudy ends" in line
            or "Cloudy exited" in line
            or "Cloudy was stopped" in line
            or "ExecTime" in line
        ):
            keep.append(line)
    return "\n".join(head + ["   [... digest: full log removed by tahr.cloudy.runner ...]"] + keep) + "\n"
