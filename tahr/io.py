"""Result-saving helpers.

One-call dumps of a Levenberg-Marquardt fit or an emcee posterior to disk — the
``np.savez`` + ``json.dump`` (+ plots) boilerplate that otherwise gets re-written at
the end of every fitting script.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Mapping

import jax.numpy as jnp
import numpy as np

from .fit import FitResult, physical_summary
from .spectrum import Spectrum
from .windows import LineWindowSet

__all__ = ["save_fit_result", "save_mcmc_result"]

_log = logging.getLogger(__name__)


def _jsonable(obj):
    """Best-effort conversion of numpy scalars/arrays to JSON-native types."""
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Mapping):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def save_fit_result(
    result: FitResult,
    spectrum: Spectrum,
    windows: LineWindowSet,
    out_dir: str,
    *,
    prefix: str = "tahr",
    extra: Mapping | None = None,
) -> dict:
    """Save an LM :class:`~tahr.FitResult` to ``out_dir``.

    Writes two files:

    * ``<prefix>_model.npz`` — ``wave``, ``flux``, ``sigma``, the fitted ``model`` flux,
      and the boolean fit ``mask``.
    * ``<prefix>.json`` — fit metadata (convergence, steps, loss) and a
      ``params`` table of physical value ± σ from :func:`tahr.physical_summary`.

    ``extra`` is merged into the JSON (e.g. ``{"elapsed_seconds": ...}``). Returns the
    JSON dict.

    For a :class:`tahr.JointPipeline` result pass the sequences of spectra and window
    sets: one ``<prefix>_<label>_model.npz`` is written per dataset, and the JSON
    gains a ``datasets`` table (pixels per dataset).
    """
    from .joint import as_dataset_lists, is_joint

    os.makedirs(out_dir, exist_ok=True)
    summary = physical_summary(result)
    if is_joint(result.pipeline):
        spectra, wins = as_dataset_lists(result.pipeline, spectrum, windows)
        items = [(f"{prefix}_{lab}_model.npz", result.pipeline.view(k), spectra[k], wins[k])
                 for k, lab in enumerate(result.pipeline.labels)]
    else:
        items = [(f"{prefix}_model.npz", result.pipeline, spectrum, windows)]
    n_px = {}
    for fname, pipe_k, spec_k, win_k in items:
        pixel_mask = win_k.to_pixel_mask(spec_k.wave_aa)
        model = np.asarray(pipe_k(jnp.asarray(spec_k.wave_aa)), dtype=np.float64)
        np.savez(
            os.path.join(out_dir, fname),
            wave=spec_k.wave_aa,
            flux=spec_k.flux,
            sigma=spec_k.sigma,
            model=model,
            mask=pixel_mask.astype(bool),
        )
        n_px[fname] = int(pixel_mask.sum())

    n_params = int(result.cov_raw.shape[0]) if getattr(result.cov_raw, "size", 0) else 0
    out = {
        "n_free_params": n_params,
        "n_pixels_in_mask": int(sum(n_px.values())),
        "converged": bool(result.converged),
        "termination_reason": result.termination_reason,
        "n_steps": int(result.n_steps),
        "final_loss": float(result.final_loss),
        "params": {
            k: {"value": float(v["value"]), "sigma": float(v["sigma"])}
            for k, v in summary.items()
        },
    }
    if len(items) > 1:
        out["datasets"] = {lab: {"n_pixels_in_mask": n_px[f"{prefix}_{lab}_model.npz"]}
                           for lab in result.pipeline.labels}
    if extra:
        out.update(_jsonable(dict(extra)))
    with open(os.path.join(out_dir, f"{prefix}.json"), "w") as fh:
        json.dump(out, fh, indent=2, sort_keys=True, default=_jsonable)
    return out


def save_mcmc_result(mcmc_result, out_dir: str, *, prefix: str = "tahr") -> dict:
    """Save an emcee :class:`~tahr.MCMCResult` to ``out_dir``.

    Writes ``<prefix>_mcmc.json`` (sampler settings, diagnostics, per-parameter
    posterior quantiles from :func:`tahr.physical_samples_summary`),
    ``<prefix>_mcmc_samples.npz`` (the physical-axis samples per parameter), and — if
    ``corner``/``arviz`` are installed — ``<prefix>_corner.png`` and
    ``<prefix>_mcmc_diagnostics.png``. Returns the JSON dict.
    """
    os.makedirs(out_dir, exist_ok=True)
    from .mcmc import physical_samples_summary

    summary = physical_samples_summary(mcmc_result)
    out = {
        "sampler": mcmc_result.sampler_name,
        "n_walkers": int(mcmc_result.n_walkers),
        "n_steps": int(mcmc_result.n_steps),
        "burn": int(mcmc_result.burn),
        "wall_s": float(mcmc_result.wall_s),
        "diagnostics": _jsonable(mcmc_result.diagnostics),
        "params": _jsonable(summary),
    }
    with open(os.path.join(out_dir, f"{prefix}_mcmc.json"), "w") as fh:
        json.dump(out, fh, indent=2, sort_keys=True, default=_jsonable)

    np.savez(
        os.path.join(out_dir, f"{prefix}_mcmc_samples.npz"),
        **{name: np.asarray(s) for name, s in mcmc_result.samples_physical.items()},
    )

    # Plots are best-effort: corner/arviz are optional MCMC extras.
    try:
        from .plotting import plot_corner, plot_nuts_diagnostics

        plot_corner(mcmc_result, save_path=os.path.join(out_dir, f"{prefix}_corner.png"))
        plot_nuts_diagnostics(
            mcmc_result, save_path=os.path.join(out_dir, f"{prefix}_mcmc_diagnostics.png")
        )
    except Exception as exc:  # pragma: no cover - depends on optional deps
        _log.warning("save_mcmc_result: skipped plots (%s)", exc)

    return out
