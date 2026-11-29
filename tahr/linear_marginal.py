"""Exact linear marginalization of continuum knot coefficients.

Conditional on each piece's knot LOCATIONS (which stay free, nonlinear
parameters), the spline continuum is exactly affine in the knot VALUES ``v``::

    continuum(λ) = c0(λ) + B(λ) @ v
    c0(λ) = 1 - Σ_p 1_dom_p(λ)          (the mosaic's out-of-domain baseline)
    B[:, k] = w_pk(λ) · 1_dom_p(λ)      (unit-knot spline of piece p, knot k)

and the LSF is affine (``LSF(f) = L f + d``: the convolution is linear; the
chunk-tail pad fill — 1.0 in "constant" mode — contributes the constant ``d =
LSF(0)``, which is θ-independent). So the full model is affine in ``v``::

    model(θ, v) = m0(θ) + M(θ) v
    m0 = LSF(S(e ⊙ c0)),   M_k = LSF(S0(e ⊙ B_k)) − LSF(S0(0))

with ``e(θ) = exp(−Στ)``, ``S`` the chunk scatter-into-ones and ``S0`` the
scatter-into-zeros (identity maps on the dense path). Under the Gaussian noise
model and a Gaussian prior ``v ~ N(μ, diag(σ_c²))`` the coefficients integrate
out EXACTLY (no approximation):

    A = MᵀWM + Σc⁻¹,   b = MᵀW r0 + Σc⁻¹ μ,   r0 = d_obs − m0,   W = diag(1/σ²)

    log p(d|θ) = −½ r0ᵀW r0 − ½ μᵀΣc⁻¹μ + ½ bᵀA⁻¹b
                 − ½ log|A| − ½ log|Σc| − (m/2) log 2π + ½ Σ log W

    v | d, θ  ~  N(ĉ, A⁻¹),   ĉ = A⁻¹ b        (draws for plots/summaries)

This removes every ``continuum_coef`` dimension from the sampled space (the
bulk of the parameter budget at scale) and replaces the sigmoid-box coefficient
prior with the Gaussian above — an intentional, documented prior change, which
is why marginalization is OPT-IN everywhere.

The same machinery gives the LM fitter a variable-projection (VarPro) residual:
``[√W (d − m0 − M ĉ); Σc^{−1/2}(ĉ − μ)]`` — LM optimizes only the nonlinear θ
(knot locations included) while ĉ is solved exactly per iteration. Note the LM
profile objective omits the marginal's ``½log|A(θ)|`` term (standard VarPro);
the MCMC path uses the exact marginal.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .bijectors import monotone_increasing
from .continuum import ContinuumMosaic, _cubic_spline_eval
from .waveoffset import apply_wave_offsets

__all__ = [
    "ContinuumPrior",
    "continuum_prior_arrays",
    "continuum_affine_parts",
    "model_affine_parts",
    "marginal_loglike",
    "draw_conditional_c",
]

_LN_2PI = float(np.log(2.0 * np.pi))


@dataclass(frozen=True)
class ContinuumPrior:
    """Gaussian prior on continuum knot coefficients, ``c_k ~ N(mean_k, sigma_k²)``.

    ``mean=None`` (default) centers each coefficient on its piece's
    ``coef_bounds`` box center — the local flux level for ``scale="local"``
    pieces, 1.0 for unity-normalized pieces. ``sigma_frac`` sets
    ``sigma_k = sigma_frac · |mean_k|`` (default 0.1: a ±15% sigmoid box
    sits at 1.5σ); ``sigma_abs`` overrides with an absolute value.

    ``sigma_rel_box`` overrides both with ``sigma_k = sigma_rel_box · (hi−lo)/2``
    of that piece's own ``coef_bounds``. Use it when the mosaic carries per-line
    boxes of different widths: ``sigma_frac`` is keyed to the box CENTRE, which is
    1.0 for every unity-normalized piece however wide the box, so one global
    ``sigma_frac`` would hand a deliberately-wide piece and a deliberately-tight
    one the same prior and undo the point of setting them apart.
    """

    mean: float | None = None
    sigma_frac: float = 0.1
    sigma_abs: float | None = None
    sigma_rel_box: float | None = None


def continuum_prior_arrays(
    mosaic: ContinuumMosaic, prior: ContinuumPrior | None = None, *, piece_offset: int = 0
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Resolve the prior to per-coefficient ``(mu, sigma, names)`` arrays.

    Names follow the registry convention ``continuum_{pi}_coef{k}`` in flat
    (piece, knot) order — the same order :func:`continuum_affine_parts` stacks
    basis columns in. ``piece_offset`` shifts ``pi`` to the global piece number of
    a :class:`tahr.JointPipeline` dataset.
    """
    prior = prior or ContinuumPrior()
    mu, sigma, names = [], [], []
    for pi, piece in enumerate(mosaic.pieces):
        lo_b, hi_b = float(piece.coef_bounds[0]), float(piece.coef_bounds[1])
        center = 0.5 * (lo_b + hi_b)
        half_width = 0.5 * (hi_b - lo_b)
        for k in range(len(piece.knot_coef_raw)):
            m_k = center if prior.mean is None else float(prior.mean)
            if prior.sigma_rel_box is not None:
                s_k = float(prior.sigma_rel_box) * half_width
            elif prior.sigma_abs is not None:
                s_k = float(prior.sigma_abs)
            else:
                s_k = float(prior.sigma_frac) * abs(m_k)
            if not s_k > 0:
                raise ValueError(f"continuum prior sigma must be positive, got {s_k}")
            mu.append(m_k)
            sigma.append(s_k)
            names.append(f"continuum_{piece_offset + pi}_coef{k}")
    return np.asarray(mu, float), np.asarray(sigma, float), tuple(names)


def continuum_affine_parts(mosaic: ContinuumMosaic, wavelengths_aa: jax.Array):
    """Return ``(c0, B)`` with ``mosaic(λ) == c0 + B @ v`` for knot values ``v``.

    ``v`` is the concatenation over pieces of each piece's knot-value vector, in
    the flat parameter order (matching :func:`continuum_prior_arrays` names).
    Exact (to float rounding) for any knot locations, including sampled/fitted
    ones — the basis is rebuilt from the pieces' CURRENT ``knot_loc_raw`` on
    every call, mirroring ``ContinuumPiece.__call__`` (domain mask + clip +
    ``_cubic_spline_eval``), whose linearity in the knot values is what makes
    this exact.
    """
    m = wavelengths_aa.shape[0]
    dtype = wavelengths_aa.dtype
    c0 = jnp.ones(m, dtype=dtype)
    col_blocks = []
    for piece in mosaic.pieces:
        lo, hi = piece._domain_aa()
        locs = monotone_increasing(
            piece.knot_loc_raw, lo, hi, anchor_edges=piece.anchor_edges
        )
        in_window = (wavelengths_aa >= lo) & (wavelengths_aa <= hi)
        safe_wave = jnp.clip(wavelengths_aa, locs[0], locs[-1])
        n_ck = piece.knot_coef_raw.shape[0]
        unit = jnp.eye(n_ck, dtype=dtype)
        w_cols = jax.vmap(
            lambda e_k: _cubic_spline_eval(safe_wave, locs, e_k, bc_type=piece.bc_type)
        )(unit)                                             # (n_ck, m)
        col_blocks.append(jnp.where(in_window[None, :], w_cols, 0.0))
        c0 = c0 - in_window.astype(dtype)
    if not col_blocks:
        return c0, jnp.zeros((m, 0), dtype=dtype)
    return c0, jnp.concatenate(col_blocks, axis=0).T        # (m, n_c)


def model_affine_parts(model, wavelengths_aa, *, chunk_idx=None, lsf_base=None):
    """Full-grid affine decomposition ``model(θ, v) = m0 + Mᵀ_rows v``.

    ``chunk_idx`` (static gather indices of LSF-chunk pixels) selects the
    pipeline's chunked fast path: τ and the continuum basis are evaluated only
    there, scattered into ones (m0) / zeros (columns) exactly as
    ``AbsorptionPipeline._call_chunked`` does. ``lsf_base = LSF(0)`` is the
    LSF's affine constant (pad-fill contribution) — θ-independent, precompute
    once. Returns ``(m0_full, M_rows)`` with ``M_rows`` shaped ``(n_c, n_wave)``.
    """
    n_wave = wavelengths_aa.shape[0]
    dtype = wavelengths_aa.dtype
    if lsf_base is None:
        lsf_base = model.lsf(jnp.zeros(n_wave, dtype=dtype))
    wave_pts = wavelengths_aa[chunk_idx] if chunk_idx is not None else wavelengths_aa
    # Wavecal offsets shift tau only; the continuum basis stays on observed lambda.
    # This mirrors AbsorptionPipeline.__call__ — omitting it would make fitted
    # offsets silently inert on the VarPro/marginalized path (the MCMC likelihood
    # with a marginalized continuum, and the LM with marginalize_continuum=True).
    wave_tau = apply_wave_offsets(wave_pts, getattr(model, "wave_offsets", ()))
    tau = jnp.zeros_like(wave_tau)
    for a in model.absorbers:
        tau = tau + a.tau(wave_tau)
    e = jnp.exp(-tau)
    c0, B = continuum_affine_parts(model.continuum, wave_pts)
    if chunk_idx is not None:
        ones_full = jnp.ones(n_wave, dtype=dtype)
        zeros_full = jnp.zeros(n_wave, dtype=dtype)
        m0_full = model.lsf(ones_full.at[chunk_idx].set(e * c0))
        cols = jax.vmap(
            lambda col: model.lsf(zeros_full.at[chunk_idx].set(e * col))
        )(B.T)                                          # (n_c, n_wave)
    else:
        m0_full = model.lsf(e * c0)
        cols = jax.vmap(model.lsf)(e[None, :] * B.T)
    return m0_full, cols - lsf_base[None, :]


def marginal_loglike(resid0, M, inv_var, mu, sigma_c):
    """Exact marginal log-likelihood + conditional posterior of the coefficients.

    Parameters: ``resid0 = d − m0`` (masked pixels, shape (m,)), design matrix
    ``M`` (m, n_c), ``inv_var = 1/σ²`` per pixel, prior ``(mu, sigma_c)``.

    Returns ``(loglike, chat, chol_L)`` where ``v|d,θ ~ N(chat, A⁻¹)`` and
    ``chol_L`` is the lower Cholesky factor of ``A = MᵀWM + Σc⁻¹``.
    """
    MW = M * inv_var[:, None]
    A = M.T @ MW + jnp.diag(1.0 / (sigma_c * sigma_c))
    b = MW.T @ resid0 + mu / (sigma_c * sigma_c)
    L = jnp.linalg.cholesky(A)
    z = jax.scipy.linalg.solve_triangular(L, b, lower=True)
    chat = jax.scipy.linalg.solve_triangular(L.T, z, lower=False)

    m_px = resid0.shape[0]
    quad0 = jnp.sum(resid0 * inv_var * resid0)
    loglike = (
        -0.5 * quad0
        - 0.5 * jnp.sum((mu / sigma_c) ** 2)
        + 0.5 * jnp.sum(z * z)                      # ½ bᵀA⁻¹b
        - jnp.sum(jnp.log(jnp.diag(L)))             # −½ log|A|
        - jnp.sum(jnp.log(sigma_c))                 # −½ log|Σc|
        - 0.5 * m_px * _LN_2PI
        + 0.5 * jnp.sum(jnp.log(inv_var))
    )
    return loglike, chat, L


def draw_conditional_c(chat, chol_L, z_normal):
    """Map standard-normal draws to ``v | d, θ`` draws: ``ĉ + L⁻ᵀ z``.

    ``z_normal`` has shape ``(n_c,)`` or ``(n_draws, n_c)``; the covariance of
    the result is ``(L Lᵀ)⁻¹ = A⁻¹`` exactly.
    """
    if z_normal.ndim == 1:
        return chat + jax.scipy.linalg.solve_triangular(chol_L.T, z_normal, lower=False)
    solve = jax.vmap(
        lambda z: jax.scipy.linalg.solve_triangular(chol_L.T, z, lower=False)
    )
    return chat[None, :] + solve(z_normal)
