"""Priors stated on the DERIVED broadening quantities (T, b_NT).

``TurbFractionBroadening`` samples ``(b_ref, f_turb)`` because that geometry
mixes — on a dwarf-galaxy test system fit it gave R-hat 1.04 / ESS 2906 against 1.30 / 500
for sampling ``(T, b_other)`` directly. But nobody has physical intuition in
those coordinates: a box of ``b_ref in (2, 120)``, ``f_turb in (0, 1)`` at a
hydrogen reference mass is really the statement "T anywhere in [0, 8.7e5] K and
turbulence up to 120 km/s", which no one would write down on purpose.

So: state the prior where it means something, sample where it mixes. With

    T    = (1 - f) * b^2 * m / C^2          b_NT = b * sqrt(f)
    b^2  = C^2*T/m + b_NT^2                 f    = b_NT^2 / b^2

(``m = ref_mass_amu``, ``C = THERMAL_B_COEF``) the exact change of variables is

    |d(T, b_NT)/d(b_ref, f)| = b^2 * m / (C^2 * sqrt(f))
    log|J| = 2*log(b) + log(m) - 2*log(C) - 0.5*log(f)

verified against ``jax.jacfwd`` to machine precision in
``tahr/tests/test_derived_broadening_prior.py``. Derivation, for the record:

    dT/db = 2(1-f)*b*m/C^2      dT/df    = -b^2*m/C^2
    db_NT/db = sqrt(f)          db_NT/df = b/(2*sqrt(f))
    det = (b^2*m/C^2) * [(1-f) + f] / sqrt(f) = b^2*m/(C^2*sqrt(f))

Geometrically: with ``b_th^2 = (1-f)*b^2``, the pair ``(b_th, b_NT)`` is
CARTESIAN and ``(b_ref, f_turb)`` is POLAR (``b_ref`` = radius, ``f_turb`` =
sin^2 of the angle). A box in (T, b_NT) is a rectangle in Cartesian, hence a
curved region in the sampled coordinates — which is why the enclosing sampling
box is strictly larger than the prior's support and the support check below
does the rest of the work.

Two deliberate choices worth knowing:

* **Hard support, no taper.** Outside the rectangle the prior is exactly zero
  (``-inf``). A smooth taper would quietly widen the prior past the range the
  user stated, and would make "does the sampled density match the requested
  density?" unfalsifiable. The cost is that ``-inf`` is now reachable, handled
  at the two places it bites: ``build_problem`` projects ``x_init`` into the
  support and ``EmceeSampler`` shrinks stray initial walkers toward it.
* **The ``f -> 0`` spike is kept exact.** ``|J| ~ f^(-1/2)`` diverges as the
  turbulence vanishes, but integrably, and ``b_NT = 0`` is a physically
  meaningful boundary. Note ``bounded(y)`` underflows to exactly 0.0 for
  ``y <~ -745``, where an unguarded ``-0.5*log(0)`` would be ``+inf`` and would
  PIN an ensemble sampler on that walker forever; the ``_TINY`` floors cap the
  term at a finite ~+345 instead.

This module MUST NOT import jax or tahr (see ``fastlike/model.py``): the same
kernel runs traced under ``jax.numpy`` from ``tahr/mcmc/problem.py`` and under
plain ``numpy`` in the fork-safe twin, with the array module passed in as
``xp``. One implementation, so the two cannot drift — which is worth more here
than the usual twin-parity test, because a prior that disagrees between
backends is a silently wrong posterior rather than a crash.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = ["DerivedBroadeningPrior", "derived_log_prior", "build_derived_prior"]

# Matches the floor convention in fastlike/model.py; see the module docstring
# for why an unfloored log here would pin a walker rather than merely be wrong.
_TINY = 1e-300


@dataclass(frozen=True)
class DerivedBroadeningPrior:
    """One absorber's (T, b_NT) prior, as plain picklable data.

    Indices are into the SAMPLED axis vector ``x`` (not the full parameter
    vector). ``thermal_b_coef`` is carried rather than imported so the term is
    self-contained across the fork/pickle boundary into the twin.
    """

    absorber: int
    i_b_ref: int
    i_f_turb: int
    ref_mass_amu: float
    thermal_b_coef: float
    T_log: bool
    T_lo: float
    T_hi: float
    bNT_log: bool
    bNT_lo: float
    bNT_hi: float
    log_norm: float          # log(m) - 2*log(C) - logZ_T - logZ_bNT, folded at build time
    fill_fraction: float     # diagnostics only: target area / sampling-box area


def _log_norm_one(lo: float, hi: float, use_log: bool) -> float:
    """-log of the normalising constant for Uniform / LogUniform on [lo, hi]."""
    if use_log:
        if lo <= 0.0:
            raise ValueError("a log/jeffreys prior needs lo > 0")
        return -math.log(math.log(hi) - math.log(lo))
    return -math.log(hi - lo)


def build_derived_prior(*, absorber, i_b_ref, i_f_turb, ref_mass_amu, thermal_b_coef,
                        T_log, T_lo, T_hi, bNT_log, bNT_lo, bNT_hi,
                        fill_fraction=float("nan")) -> DerivedBroadeningPrior:
    """Fold every constant into ``log_norm`` so runtime is ~15 scalar ops."""
    log_norm = (math.log(ref_mass_amu)
                - 2.0 * math.log(thermal_b_coef)
                + _log_norm_one(T_lo, T_hi, T_log)
                + _log_norm_one(bNT_lo, bNT_hi, bNT_log))
    return DerivedBroadeningPrior(
        absorber=int(absorber), i_b_ref=int(i_b_ref), i_f_turb=int(i_f_turb),
        ref_mass_amu=float(ref_mass_amu), thermal_b_coef=float(thermal_b_coef),
        T_log=bool(T_log), T_lo=float(T_lo), T_hi=float(T_hi),
        bNT_log=bool(bNT_log), bNT_lo=float(bNT_lo), bNT_hi=float(bNT_hi),
        log_norm=float(log_norm), fill_fraction=float(fill_fraction))


def to_physical(term, b_ref, f_turb, xp):
    """(b_ref, f_turb) -> (T, b_NT) for one term, under array module ``xp``."""
    c2 = term.thermal_b_coef * term.thermal_b_coef
    T = (1.0 - f_turb) * b_ref * b_ref * term.ref_mass_amu / c2
    b_NT = b_ref * xp.sqrt(xp.maximum(f_turb, 0.0))
    return T, b_NT


def _one_term(term, b_ref, f_turb, xp):
    # Floors keep the UNTAKEN branch of the select NaN-free: jnp.where evaluates
    # both sides, so an unguarded log(0) would poison the result even when the
    # point is inside the support.
    fs = xp.maximum(f_turb, _TINY)
    bs = xp.maximum(b_ref, _TINY)
    T, b_NT = to_physical(term, b_ref, f_turb, xp)

    lp = term.log_norm + 2.0 * xp.log(bs) - 0.5 * xp.log(fs)     # + log|J|
    if term.T_log:
        lp = lp - xp.log(xp.maximum(T, _TINY))
    if term.bNT_log:
        lp = lp - xp.log(xp.maximum(b_NT, _TINY))

    inside = ((T >= term.T_lo) & (T <= term.T_hi)
              & (b_NT >= term.bNT_lo) & (b_NT <= term.bNT_hi))
    return xp.where(inside, lp, -xp.inf)


def derived_log_prior(terms, x, xp):
    """Total derived (T, b_NT) log-prior at sampled-axis vector ``x``.

    ``terms`` is a tuple of :class:`DerivedBroadeningPrior`; it is closed over at
    trace time on the JAX side, so this loop unrolls and costs nothing at runtime.
    ``x`` holds PHYSICAL values for b_ref and f_turb (both carry ``uses_log=False``,
    so the axis is the physical value — no ``10**`` unwrapping here).
    """
    total = 0.0
    for t in terms:
        total = total + _one_term(t, x[t.i_b_ref], x[t.i_f_turb], xp)
    return total
