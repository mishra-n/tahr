"""Save and reload :class:`CloudyResult` objects.

Layout in ``out_dir`` (``prefix`` defaults to ``cloudy``):

* ``<prefix>_result.json`` -- sampler settings, diagnostics, quantile summary of every
  parameter / derived quantity / predicted column, the model and observation specs and
  the grid metadata (self-describing; small);
* ``<prefix>_samples.npz`` -- the chains (``param/<name>``, ``raw`` y-space, ``derived/<name>``,
  ``pred/<component>/<ion>``, ``log_prob``);
* ``<prefix>_report.txt`` -- a human-readable table;
* figures when ``plots=True`` and :mod:`tahr.cloudy.plots` is importable.

The ``.npz`` chains are large, so keep them out of version control; the JSON, report and
figures are small and are the files to keep with an analysis.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np

from .inference import CloudyResult, summarize

__all__ = ["save_cloudy_result", "load_cloudy_result", "format_report", "jsonable"]

_log = logging.getLogger(__name__)


def jsonable(obj: Any):
    """Recursively convert numpy scalars/arrays and non-finite floats for ``json.dump``."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def format_report(result: CloudyResult) -> str:
    """Median [q16, q84] tables for parameters, derived quantities and predicted columns."""
    s = result.summary or summarize(result)
    lines = [
        f"sampler {result.sampler_name}: {result.n_walkers} walkers x {result.n_steps} steps, burn {result.burn}, "
        f"{result.n_eval} evaluations in {result.wall_s:.1f} s",
    ]
    d = result.diagnostics
    conv = d.get("converged")
    lines.append(
        f"max R-hat {d.get('max_rhat', float('nan')):.3f}, min ESS {d.get('min_ess_bulk', float('nan')):.0f}, "
        f"accept {d.get('accept_prob', float('nan')):.2f}, converged: {conv}"
    )

    def block(title: str, names):
        names = list(names)
        if not names:
            return
        lines.append("")
        lines.append(title)
        lines.append(f"  {'name':30s} {'median':>9s} {'q16':>9s} {'q84':>9s} {'q05':>9s} {'q95':>9s}")
        for n in names:
            q = s[n]
            lines.append(f"  {n:30s} {q['median']:9.3f} {q['q16']:9.3f} {q['q84']:9.3f} {q['q05']:9.3f} {q['q95']:9.3f}")

    block("sampled parameters", result.samples_physical)
    block("derived quantities", result.derived)
    block("predicted columns (log N)", result.predicted)
    return "\n".join(lines) + "\n"


def save_cloudy_result(result: CloudyResult, out_dir: str | Path, *, prefix: str = "cloudy",
                       plots: bool = True, formats=("png",), obs=None) -> dict:
    """Write JSON + npz + report (+ figures). Returns the JSON dict."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = result.summary or summarize(result)
    payload = {
        "schema": 1,
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "sampler": result.sampler_name,
        "n_walkers": int(result.n_walkers),
        "n_steps": int(result.n_steps),
        "burn": int(result.burn),
        "n_eval": int(result.n_eval),
        "wall_s": float(result.wall_s),
        "derived_thin": int(result.derived_thin),
        "converged": result.converged,
        "diagnostics": jsonable(result.diagnostics),
        "param_names": list(result.free_param_names),
        "bounds": [list(b) for b in result.free_param_bounds],
        "summary": jsonable(summary),
        "model": jsonable(result.model_spec),
        "obs": jsonable(result.obs_spec),
        "grid": jsonable(result.grid_meta),
    }
    (out_dir / f"{prefix}_result.json").write_text(json.dumps(payload, indent=2, sort_keys=True))
    arrays: dict[str, np.ndarray] = {"raw": result.samples_raw}
    for name, arr in result.samples_physical.items():
        arrays[f"param/{name}"] = np.asarray(arr)
    for name, arr in result.derived.items():
        arrays[f"derived/{name}"] = np.asarray(arr)
    for name, arr in result.predicted.items():
        arrays[f"pred/{name}"] = np.asarray(arr)
    if result.log_prob is not None:
        arrays["log_prob"] = np.asarray(result.log_prob)
    np.savez_compressed(out_dir / f"{prefix}_samples.npz", **arrays)
    (out_dir / f"{prefix}_report.txt").write_text(format_report(result))
    if plots:
        try:
            from . import plots as _plots
        except ImportError as exc:  # pragma: no cover - plots module optional during build-up
            _log.warning("save_cloudy_result: plots module unavailable (%s)", exc)
        else:
            try:
                _plots.save_standard_figures(result, out_dir, prefix=prefix, formats=formats, obs=obs)
            except Exception as exc:  # noqa: BLE001 - figures are best-effort
                _log.warning("save_cloudy_result: figure generation failed (%s)", exc)
    return payload


def load_cloudy_result(out_dir: str | Path, *, prefix: str = "cloudy") -> CloudyResult:
    """Rebuild a :class:`CloudyResult` (without the model object) from a saved directory."""
    out_dir = Path(out_dir)
    payload = json.loads((out_dir / f"{prefix}_result.json").read_text())
    samples_physical: dict[str, np.ndarray] = {}
    derived: dict[str, np.ndarray] = {}
    predicted: dict[str, np.ndarray] = {}
    with np.load(out_dir / f"{prefix}_samples.npz") as data:
        raw = data["raw"]
        log_prob = data["log_prob"] if "log_prob" in data.files else None
        for key in data.files:
            if key.startswith("param/"):
                samples_physical[key[6:]] = data[key]
            elif key.startswith("derived/"):
                derived[key[8:]] = data[key]
            elif key.startswith("pred/"):
                predicted[key[5:]] = data[key]
    names = tuple(payload["param_names"])
    result = CloudyResult(
        samples_physical=samples_physical,
        samples_raw=raw,
        samples_raw_named={n: raw[:, :, i] for i, n in enumerate(names)},
        free_param_names=names,
        free_param_bounds=tuple((float(lo), float(hi)) for lo, hi in payload["bounds"]),
        free_param_uses_log=tuple(False for _ in names),
        diagnostics=payload.get("diagnostics", {}),
        derived=derived,
        predicted=predicted,
        summary=payload.get("summary", {}),
        model_spec=payload.get("model", {}),
        obs_spec=payload.get("obs", {}),
        grid_meta=payload.get("grid", {}),
        sampler_name=payload.get("sampler", "emcee"),
        n_walkers=int(payload.get("n_walkers", raw.shape[0])),
        n_steps=int(payload.get("n_steps", 0)),
        burn=int(payload.get("burn", 0)),
        n_eval=int(payload.get("n_eval", 0)),
        wall_s=float(payload.get("wall_s") or float("nan")),
        log_prob=log_prob,
        derived_thin=int(payload.get("derived_thin", 1)),
    )
    return result
