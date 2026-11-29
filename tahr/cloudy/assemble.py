"""Collect the per-point Cloudy output files of a grid into one :class:`IonGrid`.

For every point of the :class:`GridSpec` (Cartesian-product order) the assembler reads the
``.col`` file (species column densities), the ``.avr`` file (hydrogen-weighted temperature)
and the ``.out`` / ``.out.gz`` / ``.outdigest`` file (run status, ionization parameter,
composition), then writes a NaN cell for anything missing. It also checks that the achieved
stopping column matches the axis value: a point that Cloudy stopped early (default outer
radius, or the total-column guard) did not compute the cloud the axis names, and is
excluded (``stop_mismatch="nan"``), kept but flagged (``"keep"``) or fatal (``"error"``).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from .abundances import SolarAbundances
from .grid import IonGrid

from .parse import OutSummary, read_averages, read_cooling, read_out_summary, read_species_columns
from .species import DEFAULT_ELEMENTS, atomic_species, to_cloudy
from .spec import GridSpec, render_input

__all__ = ["AssemblyReport", "assemble_grid", "find_output_dir", "uvb_table_sha256"]

_UVB_FILES: Mapping[str, str] = {
    "HM12": "hm12_galaxy.ascii",
    "HM05": "hm05_galaxy.ascii",
}


@dataclass
class AssemblyReport:
    n_points: int = 0
    n_ok: int = 0
    n_missing: int = 0
    n_failed: int = 0
    n_stop_mismatch: int = 0
    n_no_out: int = 0
    missing: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    stop_mismatch: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        for key in ("missing", "failed", "stop_mismatch"):
            d[key] = d[key][:200]
        return d

    def summary(self) -> str:
        return (
            f"{self.n_ok}/{self.n_points} ok, {self.n_missing} missing, {self.n_failed} failed, "
            f"{self.n_stop_mismatch} stop mismatches, {self.n_no_out} without .out"
        )


def find_output_dir(out_dir: str | Path) -> Path:
    """``<out_dir>/output_files`` when it exists, else ``out_dir`` itself."""
    out_dir = Path(out_dir)
    sub = out_dir / "output_files"
    return sub if sub.is_dir() else out_dir


def uvb_table_sha256(uvb: str | None, data_path: str | Path | None) -> dict | None:
    """SHA-256 and size of the UVB table file a grid used (None when unknown)."""
    if not uvb or data_path is None:
        return None
    fname = _UVB_FILES.get(uvb.upper())
    if fname is None:
        return None
    path = Path(data_path) / fname
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return {"file": str(path), "sha256": h.hexdigest(), "bytes": path.stat().st_size}


def _find_out(output_dir: Path, prefix: str) -> Path | None:
    for suffix in (".out", ".out.gz", ".outdigest"):
        p = output_dir / f"{prefix}{suffix}"
        if p.is_file():
            return p
    return None


# Defined locally rather than imported from tahr._constants: test_cloudy_layering asserts the
# grid tools (spec/parse/assemble/grid/store/species/abundances) depend only on tahr.cloudy, so
# they stay importable without astropy or JAX.
_K_B_ERG_K = 1.380649e-16


def _log_or_nan(value: float) -> float:
    return math.log10(value) if value > 0 else float("nan")


def _log_tcool(ctot: float, htot: float, lognH: float, T_K: float) -> float:
    """``log10`` of ``t_cool = 1.5 n_H k_B T / (C - H)`` in seconds; NaN where the gas net-heats.

    Net rather than gross cooling, so the zero of ``C - H`` is the photoionization equilibrium
    temperature: below it the gas is heated and a cooling time is not defined. Same convention
    as the ``log_tcool`` column of plain-text ``full_grid.dat`` tables.
    """
    net = ctot - htot
    if not (net > 0) or not (T_K > 0):
        return float("nan")
    return math.log10(1.5 * (10.0 ** lognH) * _K_B_ERG_K * T_K / net)


def assemble_grid(
    spec: GridSpec,
    out_dir: str | Path,
    *,
    species: str | Sequence[str] = "atomic",
    elements: Sequence[str] = DEFAULT_ELEMENTS,
    allow_missing: bool = False,
    stop_mismatch: str = "nan",
    stop_tol_dex: float = 0.02,
    floor_log: float = -30.0,
    read_out: bool = True,
    data_path: str | Path | None = None,
    progress: bool = False,
) -> IonGrid:
    """Build an :class:`IonGrid` from the output tree of ``spec``.

    ``species="atomic"`` keeps every atomic ion of ``elements`` found in the first ``.col``
    header; a sequence of tahr ion names selects explicitly. The returned grid carries
    ``extras``: ``logT`` (H-weighted, from ``.avr``), ``logU`` (from ``.out``), ``logNH_total``,
    ``logNHI`` (achieved neutral column), ``exec_time_s``, ``n_zones``, ``stop_code``, ``ok``
    (computed and exited OK) and ``stop_ok`` (achieved stopping column matches the axis).
    """
    if stop_mismatch not in ("nan", "keep", "error"):
        raise ValueError("stop_mismatch must be 'nan', 'keep' or 'error'")
    out_dir = Path(out_dir)
    output_dir = find_output_dir(out_dir)
    if not output_dir.is_dir():
        raise FileNotFoundError(f"no output directory at {output_dir}")

    shape = spec.shape
    n_points = spec.n_points
    report = AssemblyReport(n_points=n_points)

    # Species selection from the first available .col header.
    label_map: dict[str, str] | None = None
    if isinstance(species, str):
        if species != "atomic":
            raise ValueError("species must be 'atomic' or a sequence of ion names")
        for index in np.ndindex(shape):
            p = output_dir / f"{spec.prefix(spec.point_at(index))}.col"
            if p.is_file():
                label_map = atomic_species(read_species_columns(p).keys(), elements)
                break
        if label_map is None:
            raise FileNotFoundError(f"no .col files found under {output_dir}")
    else:
        label_map = {ion: to_cloudy(ion) for ion in species}
    ions = tuple(label_map)
    labels = [label_map[i] for i in ions]

    logN = np.full(shape + (len(ions),), np.nan, dtype=float)
    ex = {
        "logT": np.full(shape, np.nan),
        "logU": np.full(shape, np.nan),
        "logNH_total": np.full(shape, np.nan),
        "logNHI": np.full(shape, np.nan),
        "exec_time_s": np.full(shape, np.nan),
        "n_zones": np.full(shape, -1, dtype=np.int32),
        "stop_code": np.zeros(shape, dtype=np.int8),
        "ok": np.zeros(shape, dtype=bool),
        "stop_ok": np.zeros(shape, dtype=bool),
    }
    # Cooling/heating are optional: only grids run with save_heating_cooling have them. The
    # names match the log_* columns of plain-text full_grid.dat tables, which
    # IonGrid.from_legacy_dat already passes through, so both kinds of grid carry the same
    # extras and downstream code need not know which it has.
    if spec.cloudy.save_heating_cooling:
        ex["log_heat_rate"] = np.full(shape, np.nan)
        ex["log_cool_rate"] = np.full(shape, np.nan)
        ex["log_tcool"] = np.full(shape, np.nan)
    stop_axis = spec.stop_axis
    solar: SolarAbundances | None = None
    version: str | None = None
    modified_note = False
    example_input: str | None = None

    for k, index in enumerate(np.ndindex(shape)):
        point = spec.point_at(index)
        prefix = spec.prefix(point)
        if example_input is None:
            example_input = render_input(spec, point)
        col_path = output_dir / f"{prefix}.col"
        if not col_path.is_file():
            report.n_missing += 1
            report.missing.append(prefix)
            continue
        try:
            cols = read_species_columns(col_path)
        except (ValueError, OSError):
            report.n_failed += 1
            report.failed.append(prefix)
            continue
        vals = np.array([cols.get(lab, np.nan) for lab in labels], dtype=float)
        logN[index] = _log_floor(vals, floor_log)
        n_h0 = cols.get("H", 0.0)
        n_hp = cols.get("H+", 0.0)
        n_h2 = cols.get("H2", 0.0) + cols.get("H2*", 0.0)
        total = n_h0 + n_hp + 2.0 * n_h2
        ex["logNH_total"][index] = math.log10(total) if total > 0 else np.nan
        ex["logNHI"][index] = math.log10(n_h0) if n_h0 > 0 else np.nan

        avr_path = output_dir / f"{prefix}.avr"
        if avr_path.is_file():
            try:
                ex["logT"][index] = math.log10(read_averages(avr_path)["T_H_K"])
            except (ValueError, OSError):
                pass

        if spec.cloudy.save_heating_cooling:
            cool_path = output_dir / f"{prefix}.cool"
            if cool_path.is_file():
                try:
                    rates = read_cooling(cool_path)
                except (ValueError, OSError):
                    rates = None
                if rates is not None:
                    ex["log_heat_rate"][index] = _log_or_nan(rates["Htot"])
                    ex["log_cool_rate"][index] = _log_or_nan(rates["Ctot"])
                    ex["log_tcool"][index] = _log_tcool(rates["Ctot"], rates["Htot"],
                                                        point["lognH"], rates["T_K"])

        summary: OutSummary | None = None
        if read_out:
            out_path = _find_out(output_dir, prefix)
            if out_path is not None:
                try:
                    summary = read_out_summary(out_path)
                except (ValueError, OSError):
                    summary = None
            if summary is None:
                report.n_no_out += 1
        exited_ok = True if summary is None else summary.exited_ok
        if summary is not None:
            ex["logU"][index] = summary.log_U_1ryd
            ex["exec_time_s"][index] = summary.exec_time_s
            ex["n_zones"][index] = -1 if summary.n_zones is None else summary.n_zones
            ex["stop_code"][index] = summary.stop_code
            if version is None and summary.version:
                version = summary.version
            modified_note = modified_note or summary.modified_data_note
            if solar is None and summary.composition and summary.metals_log is not None:
                try:
                    solar = SolarAbundances.from_out_text(
                        "Gas Phase Chemical Composition\n"
                        + "\n".join(f"{el}: {v:.4f}" for el, v in summary.composition.items()),
                        metals_log=summary.metals_log,
                    )
                except ValueError:
                    solar = None
        if not exited_ok:
            report.n_failed += 1
            report.failed.append(prefix)
            logN[index] = np.nan
            continue
        ex["ok"][index] = True

        achieved = ex["logNHI"][index] if stop_axis == "logNHI" else ex["logNH_total"][index]
        target = point[stop_axis]
        stop_ok = bool(np.isfinite(achieved) and abs(achieved - target) <= stop_tol_dex)
        ex["stop_ok"][index] = stop_ok
        if not stop_ok:
            report.n_stop_mismatch += 1
            report.stop_mismatch.append(prefix)
            if stop_mismatch == "error":
                raise ValueError(
                    f"{prefix}: achieved {stop_axis}={achieved:.3f} but the axis says {target:.3f}"
                )
            if stop_mismatch == "nan":
                logN[index] = np.nan
                for name in ("logT", "logU", "logNH_total", "logNHI"):
                    ex[name][index] = np.nan
                continue
        report.n_ok += 1
        if progress and (k + 1) % 1000 == 0:
            print(f"[assemble {spec.name}] {k + 1}/{n_points} points", flush=True)

    if report.n_missing and not allow_missing:
        raise FileNotFoundError(
            f"{report.n_missing} of {n_points} grid points have no .col file "
            f"(first: {report.missing[:5]}); pass allow_missing=True to assemble with NaN cells"
        )

    data_path = data_path or os.environ.get("CLOUDY_DATA_PATH")
    meta = {
        "schema": 1,
        "name": spec.name,
        "spec": spec.to_dict(),
        "stop_axis": stop_axis,
        "source_dir": str(output_dir.resolve()),
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "cloudy_version": version,
        "uvb": spec.cloudy.uvb,
        "uvb_table": uvb_table_sha256(spec.cloudy.uvb, data_path),
        "uvb_modified_data_note": modified_note,
        "solar": (solar or SolarAbundances.cloudy_default()).to_dict(),
        "solar_source": "out" if solar is not None else "cloudy_default_fallback",
        "floor_log": floor_log,
        "stop_tol_dex": stop_tol_dex,
        "stop_mismatch_policy": stop_mismatch,
        "example_input": example_input,
        "species_labels": dict(label_map),
        "report": report.to_dict(),
    }
    if len(spec.axes.z) == 1:
        meta["z"] = float(spec.axes.z[0])
    grid = IonGrid({n: spec.axes.values(n) for n in spec.axis_names}, ions, logN, ex, meta)
    if progress:
        print(f"[assemble {spec.name}] {report.summary()}", flush=True)
    return grid


def _log_floor(values: np.ndarray, floor: float) -> np.ndarray:
    out = np.full(values.shape, np.nan, dtype=float)
    pos = values > 0
    out[pos] = np.log10(values[pos])
    out[values == 0] = floor
    return out
