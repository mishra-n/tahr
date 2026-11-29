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

    * ``<prefix>_model.npz`` — ``wave``, ``flux``, ``sigma``, the fitted ``model`` flux
      on the full spectrum grid, and the boolean fit-window ``mask``.
    * ``<prefix>.json`` — ``n_free_params``, ``n_pixels_in_mask``, ``converged``,
      ``termination_reason``, ``n_steps``, ``final_loss``, and a ``params`` table of
      physical value ± σ from :func:`tahr.physical_summary`.

    For a :class:`tahr.JointPipeline` result pass the sequences of spectra and window
    sets: one ``<prefix>_<label>_model.npz`` is written per dataset, and the JSON
    gains a ``datasets`` table (pixels per dataset).

    Parameters
    ----------
    result : FitResult
        Output of :func:`tahr.least_squares_fit`.
    spectrum : Spectrum, or sequence of Spectrum
        The data that were fitted (one per dataset for a joint pipeline).
    windows : LineWindowSet, or sequence of LineWindowSet
        The fit windows; they define ``mask`` and the pixel counts.
    out_dir : str
        Output directory, created if needed. Existing files are overwritten.
    prefix : str, default "tahr"
        File-name prefix.
    extra : mapping, optional
        Merged into the top level of the JSON (e.g. ``{"elapsed_seconds": ...}``);
        NumPy scalars and arrays are converted to JSON types. Keys that collide
        with the standard ones replace them.

    Returns
    -------
    dict
        The JSON content as written.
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

    Writes ``<prefix>_mcmc.json`` (``sampler``, ``n_walkers``, ``n_steps``, ``burn``,
    ``wall_s``, the ``diagnostics`` dict, and per-parameter posterior summaries from
    :func:`tahr.physical_samples_summary` under ``params``),
    ``<prefix>_mcmc_samples.npz`` (``samples_physical``: one ``(n_walkers,
    n_samples)`` array per parameter, on the sampling axis, i.e. log10 for N and T),
    ``<prefix>_mcmc_state.npz`` (what is needed to continue or re-analyse the chain:
    ``free_param_names``, ``samples_raw``, and ``final_y``, ``log_prob`` and
    ``continuum__<name>`` arrays when the result has them), and, if ``corner`` and
    ``arviz`` are installed, ``<prefix>_corner.png`` and
    ``<prefix>_mcmc_diagnostics.png``. A plotting failure is logged as a warning and
    does not raise.

    Parameters
    ----------
    mcmc_result : MCMCResult
        Output of :func:`tahr.mcmc_fit`.
    out_dir : str
        Output directory, created if needed. Existing files are overwritten.
    prefix : str, default "tahr"
        File-name prefix.

    Returns
    -------
    dict
        The JSON content as written.

    Notes
    -----
    To continue a saved chain::

        st = np.load(f"{out_dir}/{prefix}_mcmc_state.npz")
        mcmc_fit(..., init_y=st["final_y"], init_y_names=list(st["free_param_names"]))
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

    state = {
        "free_param_names": np.asarray(mcmc_result.free_param_names, dtype=str),
        "samples_raw": np.asarray(mcmc_result.samples_raw),
    }
    for key in ("final_y", "log_prob"):
        value = getattr(mcmc_result, key, None)
        if value is not None:
            state[key] = np.asarray(value)
    for name, draws in (getattr(mcmc_result, "continuum_samples", None) or {}).items():
        state[f"continuum__{name}"] = np.asarray(draws)
    np.savez(os.path.join(out_dir, f"{prefix}_mcmc_state.npz"), **state)

    # Plots are best-effort: corner/arviz are optional MCMC extras.
    try:
        from .plotting import plot_corner, plot_mcmc_diagnostics

        plot_corner(mcmc_result, save_path=os.path.join(out_dir, f"{prefix}_corner.png"))
        plot_mcmc_diagnostics(
            mcmc_result, save_path=os.path.join(out_dir, f"{prefix}_mcmc_diagnostics.png")
        )
    except Exception as exc:  # pragma: no cover - depends on optional deps
        _log.warning("save_mcmc_result: skipped plots (%s)", exc)

    return out
