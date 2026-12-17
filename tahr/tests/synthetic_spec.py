"""Random fit problems as frozen specs, without a pipeline: for testing the NumPy / numba likelihoods.

:func:`synthetic_problem` draws a spectrum, its LSF chunks, absorbers of every broadening kind, a marginalized
(or fixed) continuum and optional wavelength offsets, and returns ``(spec, y_true)``. Thousands can be made in
a minute, which the pipeline route (JAX compilation per problem) cannot do.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from tahr.fastlike.broadening_prior import build_derived_prior
from tahr.fastlike._constants import THERMAL_B_COEF
from tahr.fastlike.model import NumpyLogPosterior
from tahr.fastlike.spec import AbsorberSpec, ContinuumSpec, FrozenModelSpec, PieceSpec, WaveOffsetSpec

#: lam0 (A), gamma (1/s), f, mass (amu), ion number: enough for the unit tests
LINES = np.array([
    (1215.6701, 6.265e8, 0.4164, 1.008, 0), (1025.7223, 1.897e8, 0.07912, 1.008, 0),
    (972.5368, 8.127e7, 0.02900, 1.008, 0), (1031.9261, 4.16e8, 0.1325, 15.999, 1),
    (1037.6167, 4.09e8, 0.0658, 15.999, 1), (1260.4221, 2.95e9, 1.18, 28.086, 2),
    (1193.2897, 4.07e9, 0.582, 28.086, 2), (1190.4158, 4.08e9, 0.292, 28.086, 2),
    (1548.204, 2.65e8, 0.1899, 12.011, 3), (1550.781, 2.64e8, 0.09475, 12.011, 3)])
KINDS = ("thermal", "grouped_thermal", "turb_frac", "per_ion_total", "frozen")


def gaussian_kernel(sigma_px, skew=0.0):
    h = max(2, int(np.ceil(5 * sigma_px)))
    t = np.arange(-h, h + 1)
    k = np.exp(-0.5 * (t / sigma_px) ** 2) * (1.0 + skew * np.tanh(t / sigma_px))
    return k / k.sum()


def synthetic_problem(rng, *, kernels=None, dv_px=2.3, lines=None, z=None, n_comp=None, logN=(12.0, 16.0),
                      b_kms=(3.0, 80.0), kinds=KINDS, continuum="marginal", sampled_knots=True, n_int=3,
                      bc="natural", pad_mode="constant", n_offsets=0, px=(220, 700), n_chunks=3, sn=(5.0, 50.0),
                      derived=False, sigma_c=0.1, from_prior=False, pieces_per_chunk=1,
                      anchor=True):
    """``kernels``: LSF kernels to draw from (odd lengths); ``lines``: rows as :data:`LINES`; ``b_kms`` and
    ``logN``: ranges the true values are drawn from, log-uniformly in b. ``from_prior``: every true value
    (continuum included) is drawn from its own prior and the noise does not depend on the model, which is what
    makes credible intervals cover the truth at exactly their nominal rate. ``pieces_per_chunk`` > 1 puts
    continuum pieces a few pixels apart inside one LSF chunk, so that likelihood pixels see several of them.
    ``anchor=False`` (frozen knots only) leaves the piece edges without knots; ``n_int`` may be 0 with frozen
    knots. ``derived``: True, or "linear T" for a prior flat in T and in log b_NT."""
    lines = LINES if lines is None else np.asarray(lines, float)
    z = float(rng.uniform(0.0, 0.6)) if z is None else float(z)
    n_comp = int(rng.integers(1, 5)) if n_comp is None else int(n_comp)
    kernels = [gaussian_kernel(2.0), gaussian_kernel(3.5, 0.3)] if kernels is None else list(kernels)

    # wavelength grid: one LSF chunk around each of n_chunks lines, a few unused pixels in between
    pick = np.unique(rng.choice(len(lines), size=min(n_chunks, len(lines)), replace=False))
    waves, starts, stops, used, n = [], [], [], [], 0
    for c in pick[np.argsort(lines[pick, 0])]:
        lam = lines[c, 0] * (1 + z)
        step = lam * dv_px / 2.99792458e5
        m = int(rng.integers(*px))
        w = lam + step * (np.arange(m) - m // 2)
        if waves and w[0] <= waves[-1][-1] + 25 * step:
            continue                                   # would overlap the previous chunk
        if waves:
            g0 = waves[-1][-1]
            waves.append(np.linspace(g0, w[0], 14)[1:-1])
            n += 12
        starts.append(n)
        waves.append(w)
        n += m
        stops.append(n)
        used.append(c)
    if rng.random() < 0.5:
        waves.append(waves[-1][-1] + step * np.arange(1, 8))
        n += 7
    wave = np.concatenate(waves)
    starts, stops = np.asarray(starts, np.int64), np.asarray(stops, np.int64)
    ks = [kernels[int(rng.integers(len(kernels)))] for _ in starts]
    K = max(k.size for k in ks)
    ks = np.array([np.pad(k, (K - k.size) // 2) for k in ks])

    # likelihood pixels: the chunks minus a margin (sometimes none) and a random masked gap
    sel = []
    for st, sp in zip(starts, stops):
        mar = int(rng.choice([0, 5, 25]))
        keep = np.zeros(wave.size, bool)
        keep[st + mar:sp - mar] = True
        g = int(rng.integers(st + 40, sp - 40))
        keep[g:g + int(rng.choice([0, 3, 60]))] = False
        sel.append(np.flatnonzero(keep))
    sel = np.concatenate(sel)
    from tahr.mcmc.backends import _eval_pixels
    L = int(np.max(stops - starts))
    ev = _eval_pixels(sel, ks, starts, stops, wave.size, L, pad_mode)
    we = wave[ev]

    names, lo, hi, al, pl, x0, groups, derived_terms = [], [], [], [], [], [], [], []

    def par(name, value, a, b, log=False, prior_log=None):
        if from_prior:
            p_log = log if prior_log is None else prior_log
            value = rng.uniform(a, b)                   # flat on the axis, unless axis and prior differ
            if log and not p_log:
                value = np.log10(rng.uniform(10.0 ** a, 10.0 ** b))
            elif p_log and not log:
                value = np.exp(rng.uniform(np.log(a), np.log(b)))
        names.append(name)
        lo.append(a), hi.append(b), al.append(log), pl.append(log if prior_log is None else prior_log)
        x0.append(min(max(value, a + 1e-9 * (b - a)), b - 1e-9 * (b - a)))
        return ("x", len(names) - 1)

    # absorbers: every line of the table, for one to all ions
    absorbers = []
    for i in range(n_comp):
        ions = np.unique(lines[:, 4])
        take = rng.choice(ions, size=int(rng.integers(1, min(len(ions), 6) + 1)), replace=False)
        if i == 0:
            take = np.union1d(take, lines[used, 4])
        row = lines[np.isin(lines[:, 4], take)]
        ion = np.searchsorted(np.unique(take), row[:, 4])
        N_src = tuple(par(f"N{i}_{j}", rng.uniform(*logN), logN[0] - 0.5, logN[1] + 0.5, log=True)
                      for j in range(len(np.unique(take))))
        v_src = par(f"v{i}", rng.uniform(-200, 200), -260.0, 260.0)
        b = float(np.exp(rng.uniform(*np.log(b_kms))))
        blo, bhi = 0.9 * b_kms[0], 1.1 * b_kms[1]
        kind = str(rng.choice(kinds))
        if kind == "thermal":
            br = {"T_src": par(f"T{i}", rng.uniform(3.2, 5.8), 3.0, 6.0, log=True, prior_log=bool(rng.integers(2))),
                  "b_other_src": par(f"bo{i}", b, blo, bhi)}
        elif kind == "grouped_thermal":
            n_g = min(2, len(N_src))
            br = {"T_srcs": tuple(par(f"T{i}g{g}", rng.uniform(3.2, 5.8), 3.0, 6.0, log=True) for g in range(n_g)),
                  "b_other_src": par(f"bo{i}", b, blo, bhi), "ion_to_group": np.arange(len(N_src)) % n_g}
        elif kind == "turb_frac":
            m = float(row[0, 3])
            br = {"b_ref_src": par(f"br{i}", b, blo, bhi), "f_turb_src": par(f"f{i}", rng.uniform(0.05, 0.95), 0, 1),
                  "ref_mass_amu": m}
            if derived:
                derived_terms.append(build_derived_prior(
                    absorber=i, i_b_ref=len(names) - 2, i_f_turb=len(names) - 1, ref_mass_amu=m,
                    thermal_b_coef=THERMAL_B_COEF, T_log=derived != "linear T", T_lo=1.0, T_hi=1e12,
                    bNT_log=derived == "linear T", bNT_lo=0.0 if derived is True else 0.01, bNT_hi=bhi))
        elif kind == "per_ion_total":
            br = {"b_src": tuple(par(f"b{i}_{j}", b * rng.uniform(0.95, 1.05), blo, bhi, prior_log=bool(j % 2))
                                 for j in range(len(N_src)))}
        else:
            br = {"b_kms": b}
        absorbers.append(AbsorberSpec(
            z=z, lam0_aa=row[:, 0], gamma_hz=row[:, 1], fosc=row[:, 2], mass_amu=row[:, 3], ion_idx=ion,
            N_src=N_src, v_src=v_src, broadening_kind=kind, broadening=br))

    # continuum: one piece per chunk
    cont, pieces = None, []
    c0 = np.ones(we.size)
    if continuum == "marginal":
        spans = []
        for c, (st, sp) in enumerate(zip(starts, stops)):
            mar = int(rng.choice([0, 12]))
            cut = np.linspace(st + mar, sp - mar, pieces_per_chunk + 1).round().astype(int)
            for k in range(pieces_per_chunk):
                gap = int(rng.integers(1, 6)) if k + 1 < pieces_per_chunk else 1
                spans.append((c, cut[k], cut[k + 1] - gap))
        for q, (c, i0, i1) in enumerate(spans):
            a, b = float(wave[i0]), float(wave[i1])
            dom = (we >= a) & (we <= b)
            c0 -= dom
            edge = 0.0 if from_prior else 0.05 * (b - a)
            at = np.sort(rng.uniform(a + edge, b - edge, n_int))
            if sampled_knots:
                loc = tuple(par(f"loc{q}_{k}", at[k], a, b) for k in range(n_int))
                x0[-n_int:] = at.tolist()               # sorted uniform draws: the prior of an ordered group
                groups.append((np.array([v for _, v in loc], np.int64), a, b))
            else:
                loc = tuple(("const", float(v)) for v in at)
            pieces.append(PieceSpec(dom_lo=a, dom_hi=b, bc_type=bc, anchor_edges=anchor, loc_src=loc, coef_src=None,
                                    eval_sel=np.flatnonzero(dom), chunk_ids=np.array([c])))
        n_c = len(pieces) * (n_int + (2 if anchor else 0))
        cont = ContinuumSpec(pieces=tuple(pieces), marginal=True, c0_eval=c0, mu=np.ones(n_c),
                             sigma_c=np.full(n_c, sigma_c), lsf_base_full=None)
    offs = []
    for k in range(n_offsets):
        a, b = sorted(rng.choice(we, 2, replace=False))
        offs.append(WaveOffsetSpec(dv_src=par(f"dv{k}", rng.uniform(-8, 8), -10, 10), mask=(we >= a) & (we <= b)))

    spec = FrozenModelSpec(
        n_params=len(names), param_names=tuple(names), lo_axis=np.array(lo, float), hi_axis=np.array(hi, float),
        axis_log=np.array(al, bool), prior_log=np.array(pl, bool), ordered_groups=tuple(groups), mode="chunked",
        n_wave=wave.size, wave_eval=we, eval_idx=ev, sel_full=sel, flux_sel=np.ones(sel.size),
        inv_var_sel=np.ones(sel.size), kernels=ks, chunk_starts=starts, chunk_stops=stops, max_chunk_len=L,
        pad_mode=pad_mode, absorbers=tuple(absorbers), continuum=cont, wave_offsets=tuple(offs),
        derived_broadening=tuple(derived_terms))

    # data: the model at the true values plus noise
    x0 = np.array(x0)
    twin = NumpyLogPosterior(spec)
    e = twin._absorption(x0)
    if cont is None:
        model = twin._m_sel(e)
    else:
        model = twin._m_sel(e * c0)
        model[twin._col_plan.rows] += twin._marginal_columns_restricted(e, x0) @ rng.normal(1.0, sigma_c if from_prior else 0.05, n_c)
    sig = np.full(sel.size, 1.0 / rng.uniform(*sn))
    if not from_prior:
        sig = sig * np.sqrt(0.2 + 0.8 * np.clip(model, 0, 1))
    spec = replace(spec, flux_sel=model + sig * rng.standard_normal(sel.size), inv_var_sel=1.0 / sig ** 2)
    if cont is not None:
        spec = replace(spec, continuum=replace(cont, lsf_base_full=twin._lsf_apply(np.zeros(wave.size))))

    # the y that maps to x0: logit, and stick-breaking inside the ordered groups
    u = (x0 - spec.lo_axis) / (spec.hi_axis - spec.lo_axis)
    for gi, a, b in groups:
        prev = a
        for i in gi:
            u[i] = (x0[i] - prev) / (b - prev)
            prev = x0[i]
    return spec, np.log(u) - np.log1p(-u)
