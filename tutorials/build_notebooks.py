"""Generate the tutorial notebooks from the cell lists below.

    python tutorials/build_notebooks.py            # (re)write every notebook, outputs cleared
    python tutorials/build_notebooks.py 03 04      # only these
    python tutorials/build_notebooks.py --text 03  # update only the markdown of an executed
                                                   # notebook, keeping its outputs

Then execute them in place (from the tutorials/ directory):

    jupyter nbconvert --to notebook --execute --inplace 0*.ipynb

The notebooks are committed executed. Each writes its files under tutorials/outputs/ and
tutorial 05 caches the downloaded spectrum under tutorials/mast_cache/ (both ignored by git).
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent


def md(text: str):
    return new_markdown_cell(text.strip("\n"))


def code(text: str):
    return new_code_cell(text.strip("\n"))


SETUP = '''
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import jax.numpy as jnp

plt.rcParams.update({"figure.dpi": 80, "savefig.dpi": 80})
logging.getLogger("emcee").setLevel(logging.ERROR)   # the convergence controller reports tau itself
'''

# ---------------------------------------------------------------------------------------- 01
NB01 = [
    md("""
# 01 · Quickstart: fitting one absorption line

This notebook fits a single H I Lyα absorber in a synthetic spectrum with tahr's
Levenberg-Marquardt (LM) fitter. It introduces the objects every fit uses:

- `Spectrum`: wavelengths, flux and 1σ errors;
- `LineWindowSet`: which pixels around which transitions enter the fit;
- `build_voigt_absorber`: one velocity component with its column densities, velocity and
  Doppler parameter;
- a continuum model and a line-spread function (LSF);
- `AbsorptionPipeline`: the model, a pure function of its parameters;
- `least_squares_fit` and `physical_summary`.

Names of transitions follow the catalog convention `<Ion>_<wavelength>`: H I Lyα is `HI_1215`.
"""),
    code(SETUP + '''
from tahr import (AbsorptionPipeline, LineWindowSet, Spectrum, build_gaussian_lsf,
                  build_voigt_absorber, least_squares_fit, mosaic_from_windows,
                  physical_summary, quicklook)
'''),
    md("""
## Synthetic data

An absorber at z = 0.1 with log N(H I) = 13.8, b = 25 km/s and a velocity offset of −20 km/s,
observed with a Gaussian LSF of 18 km/s FWHM (roughly HST/COS resolution) on 0.01 Å pixels
with S/N ≈ 30 per pixel. The continuum has a gentle 2% tilt across the line, which the fit
has to model.

Column densities are given to tahr in linear units (cm⁻²); velocities and `b` in km/s.
"""),
    code('''
z = 0.1
wave = np.arange(1330.0, 1344.0, 0.01)                      # observed wavelengths, Å
windows = LineWindowSet.uniform(tempnames=["HI_1215"], z=z, vmin=-400.0, vmax=400.0)
lsf = build_gaussian_lsf(wave, windows, fwhm_kms=18.0)

def hi_absorber(N, b, v):
    return build_voigt_absorber(
        ["HI_1215"], z, {"kind": "per_ion_total", "b_initial": {"HI": b}},
        N_initial={"HI": N}, v_initial=v,
        bounds={"N_HI": (1e11, 1e17), "v": (-150.0, 150.0), "b_HI": (2.0, 100.0)})

truth = AbsorptionPipeline(absorbers=(hi_absorber(10**13.8, 25.0, -20.0),), continuum=None, lsf=lsf)
continuum_truth = 1.0 + 0.02 * (wave - 1337.0) / 7.0
rng = np.random.default_rng(1)
sigma = np.full(wave.size, 0.033)
flux = np.asarray(truth(jnp.asarray(wave))) * continuum_truth + rng.normal(0.0, sigma)
spec = Spectrum.from_arrays(wave, flux, sigma)

fig, ax = plt.subplots(figsize=(8, 3))
ax.step(spec.wave_aa, spec.flux, where="mid", lw=0.6, color="k")
ax.set(xlabel="observed wavelength (Å)", ylabel="flux", xlim=(1333, 1341));
'''),
    md("""
## The model

The fit model has three parts:

- **the absorber**, started from deliberately wrong values. With only one ion, the thermal and
  non-thermal parts of `b` cannot be separated, so the broadening mode is `per_ion_total`: one
  free `b` for H I. The `bounds` are hard limits the fit cannot cross; set them on purpose.
- **the continuum**: `mosaic_from_windows` puts one cubic-spline piece over the window, with two
  interior knots, fitted together with the line.
- **the LSF** built above from the same windows.
"""),
    code('''
model = AbsorptionPipeline(
    absorbers=(hi_absorber(1e13, 15.0, 0.0),),
    continuum=mosaic_from_windows(spec, windows, n_interior_knots=2),
    lsf=lsf,
)
'''),
    md("""
## Fitting

`least_squares_fit` minimises χ² over the window pixels. The first call compiles the model,
which takes a few seconds; refits of the same structure reuse the compiled program.
"""),
    code('''
fit = least_squares_fit(model, spec, windows)
print(f"converged={fit.converged}  reason={fit.termination_reason}  steps={fit.n_steps}")
print(f"chi2 = {2 * fit.final_loss:.1f} for {int(windows.to_pixel_mask(spec.wave_aa).sum())} pixels")
'''),
    md("""
## Reading the result

`physical_summary` returns, for every free parameter, its physical value, a 1σ estimate from
the curvature of χ² at the optimum, and its bounds. Parameter names follow a fixed scheme:
`absorber_<i>_N_<ion>`, `absorber_<i>_v`, `absorber_<i>_b_<ion>`, and
`continuum_<p>_loc<k>` / `continuum_<p>_coef<k>` for the spline knots. Column densities come
back in linear cm⁻².
"""),
    code('''
summary = physical_summary(fit)
for name, s in summary.items():
    if name.startswith("absorber"):
        print(f"{name:18s} {s['value']:12.4g}  ± {s['sigma']:.2g}   bounds {s['lo']:g} .. {s['hi']:g}")

N = summary["absorber_0_N_HI"]
print(f"\\nlog N(HI) = {np.log10(N['value']):.3f}, curvature 1-sigma {N['sigma'] / N['value'] / np.log(10):.3f} dex")
print("truth: log N = 13.8, b = 25 km/s, v = -20 km/s")
'''),
    code('''
fig = quicklook(fit.pipeline, spec, windows, vrange_kms=400.0)
'''),
    md("""
The curvature errors are a quick check, not a final answer: they assume the χ² surface is
quadratic, they shrink to nothing for a parameter at its bound, and they cannot describe a
limit. Tutorial [03](03_mcmc_and_priors.ipynb) samples the posterior instead, and tutorial
[04](04_limits.ipynb) treats non-detections.

Where to go next:

- [02_building_models](02_building_models.ipynb): several ions and components, instrument LSFs, masks.
- [docs/fitting.md](../docs/fitting.md): convergence criteria and the `FitResult` fields.
"""),
]

# ---------------------------------------------------------------------------------------- 02
NB02 = [
    md("""
# 02 · Building models

A realistic absorber has several ions, several velocity components and contaminating lines,
and is observed with a real instrument. This notebook builds such a model piece by piece:

1. looking up transitions in the catalog;
2. multi-ion, multi-component absorbers and the broadening modes;
3. windows, and masking a blend with `Exclude`;
4. the continuum mosaic;
5. the bundled HST/COS LSF compared with a Gaussian;
6. fitting, figures, a column-ranking constraint and saving.

The spectrum is synthetic, sampled like COS G130M and G160M data, so the true values are
known.
"""),
    code(SETUP + '''
import json

from tahr import (CATALOG, AbsorptionPipeline, ColumnRank, Exclude, LineWindowSet, Spectrum,
                  build_absorber_components, build_gaussian_lsf, build_instrument_lsf,
                  build_voigt_absorber, least_squares_fit, mosaic_from_windows,
                  physical_summary, plot_ion_panels, save_fit_result)

OUT = Path("outputs/02")
OUT.mkdir(parents=True, exist_ok=True)
'''),
    md("""
## 1. The line catalog

Every transition is looked up by name in `tahr.CATALOG`. A name is the ion plus the vacuum
rest wavelength truncated to an integer Å (`docs/line_catalog.md`).
"""),
    code('''
LINES = ["HI_1215", "HI_1025", "SiII_1260", "SiIII_1206", "CIV_1548", "CIV_1550", "OVI_1031", "OVI_1037"]
for name in LINES:
    r = CATALOG.lookup(name)
    print(f"{r.tempname:11s} {r.ion:6s} lambda0 = {r.lam0_aa:9.4f} A   f = {r.f:.4g}   m = {r.mass_amu:6.3f} amu")
'''),
    md("""
## 2. Absorbers and broadening

The system at z = 0.1 has two components with the same eight transitions. In the truth both
components share one temperature and turbulent `b` per component (`thermal` broadening).
`build_absorber_components` makes one absorber per starting velocity with a shared line list
and bounds.

A contaminating H I Lyα line from a higher redshift falls in the Si II 1260 window; it is
part of the data but will not be part of the model.
"""),
    code('''
z = 0.1
truth_cols = [  # (v, log N per ion, T, b_other)
    (-30.0, {"HI": 14.3, "SiII": 12.6, "SiIII": 12.9, "CIV": 13.4, "OVI": 13.6}, 2.0e4, 8.0),
    (+40.0, {"HI": 13.6, "SiII": 11.8, "SiIII": 12.3, "CIV": 13.1, "OVI": 13.9}, 3.0e4, 12.0),
]
truth_absorbers = tuple(
    build_voigt_absorber(LINES, z, {"kind": "thermal", "T_initial": T, "b_other_initial": bo},
                         N_initial={ion: 10**lg for ion, lg in cols.items()}, v_initial=v)
    for v, cols, T, bo in truth_cols)
z_int = CATALOG.lookup("SiII_1260").lam0_aa * (1 + z) * (1 + 110.0 / 299792.458) / CATALOG.lookup("HI_1215").lam0_aa - 1
interloper = build_voigt_absorber(["HI_1215"], z_int, {"kind": "per_ion_total", "b_initial": {"HI": 22.0}},
                                  N_initial={"HI": 10**13.5})

# COS-like sampling: G130M (9.97 mA/px) up to 1460 A, G160M (12.23 mA/px) around C IV
wave = np.concatenate([np.arange(1120.0, 1460.0, 0.00997), np.arange(1695.0, 1712.0, 0.01223)])
print(f"{wave.size} pixels; interloping Lya at z = {z_int:.5f}")
'''),
    md("""
The broadening mode decides how the Doppler parameter of each line is built from the free
parameters. For one absorber with these ions, here is the `b` each line gets under four modes
(the absorber's `broadening.b_per_line` evaluates it):

- `thermal`: one `T` and one non-thermal `b_other` for all ions, `b² = 2kT/m + b_other²`;
- `grouped_thermal`: one `T` per ion group (here O VI separately), one shared `b_other`;
- `turb_frac`: the same physics as `thermal`, parameterised by `b_ref` (the total `b` of the
  lightest ion) and the turbulent fraction `f_turb = b_NT² / b_ref²`; the best geometry for
  sampling;
- `per_ion_total`: a free `b` per ion, no thermal assumption.
"""),
    code('''
modes = {
    "thermal": {"kind": "thermal", "T_initial": 2e4, "b_other_initial": 8.0},
    "grouped_thermal": {"kind": "grouped_thermal", "groups": {"cool": ["HI", "SiII", "SiIII", "CIV"], "warm": ["OVI"]},
                        "T_initial": {"cool": 2e4, "warm": 3e5}, "b_other_initial": 8.0},
    "turb_frac": {"kind": "turb_frac", "T_initial": 2e4, "b_other_initial": 8.0},
    "per_ion_total": {"kind": "per_ion_total",
                      "b_initial": {"HI": 20.0, "SiII": 9.0, "SiIII": 9.0, "CIV": 10.0, "OVI": 25.0}},
}
print(f"{'line':11s}" + "".join(f"{m:>17s}" for m in modes))
b_table = {}
for mode, spec_ in modes.items():
    a = build_voigt_absorber(LINES, z, spec_, N_initial=1e13)
    b_table[mode] = np.asarray(a.broadening.b_per_line(jnp.asarray(a.line_mass_amu), jnp.asarray(a.line_ion_idx)))
for i, name in enumerate(LINES):
    print(f"{name:11s}" + "".join(f"{b_table[m][i]:17.2f}" for m in modes))
'''),
    md("""
`thermal` and `turb_frac` started from the same `(T, b_other)` give identical `b`: they differ
only in which coordinates are free. The fit below uses `thermal`, matching the truth.

## 3. LSF, synthetic data, windows and masks

The data are made with the bundled COS LSF for lifetime position 4. LSFs are built from the
windows, because the windows say where kernels are needed.

`LineWindowSet.per_line` gives each line a symmetric window with per-line overrides. The
contaminating line sits at about +110 km/s in the Si II 1260 window, so that range is
removed with `Exclude`.
"""),
    code('''
windows = LineWindowSet.per_line(
    tempnames=LINES, z=z, default_half_kms=300.0,
    overrides={"HI_1215": 400.0, "SiII_1260": Exclude((60.0, 170.0))})
cos_lsf = build_instrument_lsf(wave, windows, cos_lifetime_position=4)

truth = AbsorptionPipeline(absorbers=truth_absorbers + (interloper,), continuum=None, lsf=cos_lsf)
continuum_truth = 1.0 + 0.03 * np.sin((wave - 1100.0) / 40.0)
rng = np.random.default_rng(7)
sigma = np.full(wave.size, 0.05)
flux = np.asarray(truth(jnp.asarray(wave))) * continuum_truth + rng.normal(0.0, sigma)
spec = Spectrum.from_arrays(wave, flux, sigma)
mask = windows.to_pixel_mask(spec.wave_aa)
print(f"{len(windows)} windows, {mask.sum()} pixels in the fit")
'''),
    md("""
## 4. Continuum

`mosaic_from_windows` puts one spline piece over each group of overlapping windows (the C IV
and O VI doublets each share one piece) and seeds the knots from the local flux.
`scale="unity"` is for normalised data; the knot values are bounded by `coef_rel_bounds`.
"""),
    code('''
continuum = mosaic_from_windows(spec, windows, n_interior_knots=2, coef_rel_bounds=(0.85, 1.15))
for p, piece in enumerate(continuum.pieces):
    lam_c = piece.rest_wavelength_aa * (1 + piece.z)
    lo, hi = piece.velocity_domain_kms
    print(f"piece {p}: centred at {lam_c:8.2f} A, velocity domain {lo:+.0f} .. {hi:+.0f} km/s")
'''),
    md("""
## 5. The COS LSF versus a Gaussian

The COS line-spread function has a narrow core and broad wings that hold a large fraction of
the power. Below, the bundled LP4 kernel for the chunk around H I Lyα is compared with a
Gaussian of the same FWHM: the Gaussian puts too much flux in the core. Fitting COS data with
a Gaussian LSF biases `b` and, for strong lines, N.

The bundled COS kernels are tabulated per native detector pixel, so they are only valid on
unbinned data like this.
"""),
    code('''
lam_lya = CATALOG.lookup("HI_1215").lam0_aa * (1 + z)
k = int(np.argmin([abs(spec.wave_aa[(s + e) // 2] - lam_lya) for s, e in zip(cos_lsf.chunk_starts, cos_lsf.chunk_stops)]))
kern = np.asarray(cos_lsf.kernels[k])
x = np.arange(kern.size) - kern.size // 2
half = kern.max() / 2
above = x[kern >= half]
fwhm_px = above.max() - above.min() + 1
dv = 0.00997 / lam_lya * 299792.458
gauss_lsf = build_gaussian_lsf(wave, windows, fwhm_kms=fwhm_px * dv)
kg = np.asarray(gauss_lsf.kernels[k])
xg = np.arange(kg.size) - kg.size // 2

fig, ax = plt.subplots(figsize=(7, 3))
ax.semilogy(x * dv, kern, label="COS LP4 kernel")
ax.semilogy(xg * dv, kg, "--", label=f"Gaussian, FWHM {fwhm_px * dv:.1f} km/s")
ax.set(xlabel="velocity (km/s)", ylabel="kernel weight", ylim=(1e-6, 0.2), xlim=(-150, 150))
ax.legend();
'''),
    md("""
## 6. Fitting

The fit model has two components with the system's line list, started away from the truth,
and no interloper. `marginalize_continuum=True` solves for the continuum knot values exactly
at every LM step (variable projection) instead of fitting them as parameters.
"""),
    code('''
start = build_absorber_components(
    LINES, z, v_initials=(-20.0, 30.0),
    broadening_spec={"kind": "thermal", "T_initial": 3e4, "b_other_initial": 10.0},
    N_initial={"HI": 1e14, "SiII": 1e12, "SiIII": 1e12, "CIV": 1e13, "OVI": 1e13},
    N_bounds_default=(1e10, 1e17),
    bounds={"v": (-150.0, 150.0), "T": (1e3, 1e6), "b_other": (0.0, 50.0)})
model = AbsorptionPipeline(absorbers=start, continuum=continuum, lsf=cos_lsf)

fit = least_squares_fit(model, spec, windows, marginalize_continuum=True)
print(f"converged={fit.converged} ({fit.termination_reason}, {fit.n_steps} steps), chi2/pixel = {2 * fit.final_loss / mask.sum():.3f}")
summary = physical_summary(fit)
for i in range(2):
    v = summary[f"absorber_{i}_v"]["value"]
    cols = "  ".join(f"{ion} {np.log10(summary[f'absorber_{i}_N_{ion}']['value']):.2f}"
                     for ion in ("HI", "SiII", "SiIII", "CIV", "OVI"))
    print(f"component {i}: v = {v:6.1f} km/s, log N: {cols}")
'''),
    md("""
The LM labels components in whatever order the start put them; compare with the truth by
velocity. `plot_ion_panels` draws every window with the model, each component separately
(`show_components=True`), and shades in grey the pixels the fit does not see, including the
excluded blend.
"""),
    code('''
fig = plot_ion_panels(fit.pipeline, spec, windows, main_absorber_indices=(0, 1), show_components=True,
                      vrange_kms=350.0, cols=4)
'''),
    md("""
### A column-ranking constraint

Least squares cannot tell components apart by label. Physical statements such as "the
component with more H I also has more Si II" are expressed with constraints. `ColumnRank`
reparameterises the columns so the listed ions rank the same way across the listed
components, in ascending order: here component 1 must be poorer than component 0 in both.
The data already satisfy it, so the fit and χ² are unchanged: a satisfied constraint costs
nothing.
"""),
    code('''
v0, v1 = summary["absorber_0_v"]["value"], summary["absorber_1_v"]["value"]
poor, rich = (1, 0) if summary["absorber_1_N_HI"]["value"] < summary["absorber_0_N_HI"]["value"] else (0, 1)
ranked = least_squares_fit(model, spec, windows, marginalize_continuum=True,
                           constraints=[ColumnRank(ions=("HI", "SiII"), components=(poor, rich))])
print(f"chi2 without / with the constraint: {2 * fit.final_loss:.2f} / {2 * ranked.final_loss:.2f}")
'''),
    md("""
## Saving

`save_fit_result` writes the convergence record and the `physical_summary` table as JSON,
and the data, model and mask as an `.npz` (`docs/outputs.md`).
"""),
    code('''
record = save_fit_result(fit, spec, windows, OUT, extra={"tutorial": "02"})
print(sorted(p.name for p in OUT.iterdir()))
print(json.dumps({k: record[k] for k in ("converged", "termination_reason", "n_free_params", "n_pixels_in_mask")}, indent=1))
'''),
    md("""
Next: [03_mcmc_and_priors](03_mcmc_and_priors.ipynb) samples a posterior and checks which
parameters the data actually constrain. Reference: [docs/models.md](../docs/models.md).
"""),
]

# ---------------------------------------------------------------------------------------- 03
NB03 = [
    md("""
# 03 · Posterior sampling and priors

The LM fit gives a best fit and a curvature estimate. A posterior gives the uncertainties
you report, and shows which parameters the data actually constrain. This notebook:

1. builds a blended two-component H I system (Lyα and Lyβ) and fits it;
2. samples the posterior with `mcmc_fit`: priors, velocity ordering, the marginalised
   continuum and the convergence controller;
3. inspects the chain (diagnostics, corner plot);
4. checks, parameter by parameter, whether the data or the prior set each number.

The last step is the one to never skip.
"""),
    code(SETUP + '''
from tahr import (AbsorptionPipeline, ContinuumPrior, ConvergenceConfig, LineWindowSet, ParamPrior,
                  PriorSpec, Spectrum, build_gaussian_lsf, build_voigt_absorber, least_squares_fit,
                  mcmc_fit, mosaic_from_windows, physical_samples_summary, plot_corner,
                  plot_ion_panels, plot_mcmc_diagnostics, save_mcmc_result, turbfrac_to_T)

OUT = Path("outputs/03")
OUT.mkdir(parents=True, exist_ok=True)
'''),
    md("""
## Data and LM fit

Two H I components 60 km/s apart at z = 0.05, both seen in Lyα and Lyβ, on a 2% continuum
tilt, at S/N ≈ 25 and 18 km/s resolution. The broadening mode is `turb_frac`: each component
has `b_ref` (the total `b` of H I, the lightest ion here) and `f_turb`, the turbulent fraction
of `b²`. The box is given physically, `T` in 10³-10⁵ K and `b_NT` in 0-40 km/s, and tahr
derives the enclosing `(b_ref, f_turb)` box.
"""),
    code('''
z = 0.05
LINES = ["HI_1215", "HI_1025"]
wave = np.concatenate([np.arange(1072.0, 1082.0, 0.01), np.arange(1270.0, 1283.0, 0.01)])
windows = LineWindowSet.uniform(tempnames=LINES, z=z, vmin=-350.0, vmax=350.0)
lsf = build_gaussian_lsf(wave, windows, fwhm_kms=18.0)
BOUNDS = {"N_HI": (1e11, 1e17), "v": (-150.0, 150.0), "T": (1e3, 1e5), "b_NT": (0.0, 40.0)}

def component(logN, v, T, b_nt):
    return build_voigt_absorber(LINES, z, {"kind": "turb_frac", "T_initial": T, "b_other_initial": b_nt},
                                N_initial={"HI": 10**logN}, v_initial=v, bounds=BOUNDS)

truth = AbsorptionPipeline(absorbers=(component(14.2, -30.0, 2.0e4, 15.0), component(13.6, 30.0, 1.5e4, 10.0)),
                           continuum=None, lsf=lsf)
rng = np.random.default_rng(3)
sigma = np.full(wave.size, 0.04)
cont = 1.0 + 0.02 * np.where(wave < 1200, (wave - 1077) / 5, (wave - 1276) / 6.5)
spec = Spectrum.from_arrays(wave, np.asarray(truth(jnp.asarray(wave))) * cont + rng.normal(0.0, sigma), sigma)

start = AbsorptionPipeline(absorbers=(component(13.8, -20.0, 1e4, 10.0), component(13.8, 20.0, 1e4, 10.0)),
                           continuum=mosaic_from_windows(spec, windows, n_interior_knots=2, coef_rel_bounds=(0.9, 1.1)),
                           lsf=lsf)
fit = least_squares_fit(start, spec, windows, marginalize_continuum=True)
print(f"LM: {fit.termination_reason} after {fit.n_steps} steps, chi2/pixel = {2 * fit.final_loss / windows.to_pixel_mask(wave).sum():.3f}")
fig = plot_ion_panels(fit.pipeline, spec, windows, main_absorber_indices=(0, 1), show_components=True, cols=2)
'''),
    md("""
Look at the fit before sampling. A sampler started from a bad fit spends its time finding the
right region, or never finds it.

## Sampling

`mcmc_fit` starts walkers around the LM solution and samples with emcee:

- **Priors.** Each parameter is sampled on an axis, log10 for N and T and linear otherwise,
  inside the bounds the model was built with. By default the prior is flat on that axis: flat
  in log N (Jeffreys) for columns, flat in `v`, `b_ref` and `f_turb`. `PriorSpec` narrows
  boxes or changes the scale per parameter kind, per component or per name; here the
  velocities get a narrower box.
- **Ordering.** The two components are exchangeable. `ordering="auto"` (the default) orders
  them by velocity, so component 0 is always the bluer one.
- **Continuum.** `marginalize_continuum=True` integrates the continuum knot values out
  analytically under a Gaussian prior (`ContinuumPrior`, here 5% of the local level);
  `sample_continuum_loc=False` keeps the knot positions at their LM values.
- **Stopping.** `n_steps="auto"` samples in windows of 500 steps and stops when R-hat ≤ 1.01,
  the bulk ESS ≥ 400 and the chain is longer than 50 autocorrelation times.
"""),
    code('''
priors = PriorSpec(by_kind={"v": ParamPrior(bounds=(-100.0, 100.0))})
result = mcmc_fit(
    fit.pipeline, spec, windows, priors=priors,
    marginalize_continuum=True, continuum_prior=ContinuumPrior(sigma_frac=0.05),
    sample_continuum_loc=False,
    n_walkers=32, n_steps="auto", convergence=ConvergenceConfig(window=500, max_steps=30_000),
    seed=1, progress=False)
ctrl = result.diagnostics["controller"]
print(f"converged={ctrl['converged']} ({ctrl['stop_reason']}) after {ctrl['true_steps']} steps, burn {result.burn}")
print(f"max R-hat = {result.diagnostics['max_rhat']:.3f}, min bulk ESS = {result.diagnostics['min_ess_bulk']:.0f}, "
      f"acceptance = {result.diagnostics['accept_prob']:.2f}, wall {result.wall_s:.0f} s")
print("priors:")
for name, p in result.diagnostics["prior_spec"].items():
    print(f"  {name:22s} {p}")
save_mcmc_result(result, OUT / "run")      # JSON summary, samples and figures
plt.close("all")
'''),
    code('''
fig = plot_mcmc_diagnostics(result)
'''),
    md("""
## Which numbers did the data set?

A posterior summary always returns numbers. Before quoting any, compare each marginal with
its prior. The figure shows every sampled parameter on its sampling axis, with the prior box
shaded: the prior is flat across the shaded range.
"""),
    code('''
names = result.free_param_names
fig, axes = plt.subplots(2, 4, figsize=(11, 4.6))
for ax, name, (lo, hi), is_log in zip(axes.flat, names, result.free_param_bounds, result.free_param_uses_log):
    x = np.asarray(result.samples_physical[name]).ravel()
    lo_ax, hi_ax = (np.log10(lo), np.log10(hi)) if is_log else (lo, hi)
    ax.axvspan(lo_ax, hi_ax, color="0.9", zorder=0)
    ax.hist(x, bins=60, range=(lo_ax, hi_ax), density=True, color="C0")
    ax.set_title(name.replace("absorber_", "abs "), fontsize=9)
    ax.set_yticks([])
fig.tight_layout()

summary = physical_samples_summary(result)
for name, s in summary.items():
    print(f"{name:22s} q16 {s['q16']:8.3f}  median {s['median']:8.3f}  q84 {s['q84']:8.3f}  ({'log10' if s['is_log'] else 'linear'})")
'''),
    md("""
Reading the figure against the priors:

- **Measured**: both columns, both velocities and both `b_ref`. Each posterior is narrow and
  sits far from both edges of its box, so moving an edge would not change it. These may be
  quoted as median and 16th-84th percentile range: log N(H I) = 14.17 ± 0.01 and
  13.59 ± 0.01, `b_ref` = 24.2 ± 0.5 and 18.1 ± 0.8 km/s, v = −30.1 ± 0.4 and
  +29.7 ± 0.6 km/s (input values 14.2 and 13.6, 23.5 and 18.6 km/s, −30 and +30 km/s). The
  chain is seeded (`seed=1`); another platform or library version can change the last
  digits.
- **Unconstrained**: both `f_turb`. The posterior fills its whole box [0, 1] with the shape of
  the flat prior. Lyα and Lyβ of one ion fix the total Doppler parameter but cannot split it
  into thermal and turbulent parts; the quantiles printed above (about 0.17-0.83) describe the
  prior, not the gas, and must not be quoted.

This is the general pattern: whenever a combination of parameters is constrained and the
individual parameters are not, the sampler returns the prior along the unconstrained direction.
`f_turb` makes it easy to see because its box is the physical range.
"""),
    md("""
### The derived temperature

`T` is not sampled directly: `T = (1 − f_turb) b_ref² m / (2k)` follows from the samples. A
quantity derived from an unconstrained parameter inherits its prior, and here the implied prior
on `T` is not flat in log T either. The histogram below shows the posterior of log T next to
what the prior alone gives (sampling `b_ref` from its posterior and `f_turb` uniformly).
"""),
    code('''
m_H = 1.008
b_ref = np.asarray(result.samples_physical["absorber_0_b_ref"]).ravel()
f_turb = np.asarray(result.samples_physical["absorber_0_f_turb"]).ravel()
logT_post = np.log10(np.clip(turbfrac_to_T(b_ref, f_turb, m_H), 1.0, None))
f_lo, f_hi = result.free_param_bounds[names.index("absorber_0_f_turb")]
f_prior = np.random.default_rng(0).uniform(f_lo, f_hi, b_ref.size)
logT_prior = np.log10(np.clip(turbfrac_to_T(b_ref, f_prior, m_H), 1.0, None))

fig, ax = plt.subplots(figsize=(6, 3))
bins = np.linspace(2.0, 5.5, 60)
ax.hist(logT_prior, bins=bins, density=True, histtype="step", color="0.4", label="prior (f_turb uniform)")
ax.hist(logT_post, bins=bins, density=True, histtype="step", color="C3", label="posterior")
ax.set(xlabel="log T (K), component 0", yticks=[])
ax.legend();
'''),
    md("""
The two histograms coincide: below its upper edge the temperature distribution is the prior
pushed through the parameterisation, and the peak near log T ≈ 4.5 is an artefact of a flat
prior on `f_turb`, not a temperature measurement. What the data do set is the upper edge: all of
`b` thermal (`f_turb = 0`) gives the largest temperature the line width allows,
`T_max = m_H b_ref² / 2k`, a function of the measured `b_ref` alone:
"""),
    code('''
for i in (0, 1):
    b = np.asarray(result.samples_physical[f"absorber_{i}_b_ref"]).ravel()
    q16, q50, q84 = np.percentile(np.log10(turbfrac_to_T(b, 0.0, m_H)), [16, 50, 84])
    print(f"component {i}: T < T_max, log T_max = {q50:.2f} (16-84%: {q16:.2f} to {q84:.2f})")
'''),
    md("""
So H I alone gives an upper limit on the temperature of each component and nothing more. A
second ion of different mass (a metal line in the same component) is what turns `T` into a
measurement.

## Summary

- Start from an LM fit you have looked at.
- Read the resolved priors (`result.diagnostics["prior_spec"]`) and the convergence record
  (`diagnostics["controller"]`) of every chain.
- Classify every parameter against its prior before quoting it: measured, upper or lower
  limit, or set by the prior. Only measured parameters get a ± ([docs/limits.md](../docs/limits.md)).
- Report what the data constrain. With H I alone that is N, v and the total `b`, not `T`.

`plot_corner(result)` gives the joint view; `save_mcmc_result` (called above) wrote the
summary, samples and figures to `outputs/03/run/`.
"""),
    code('''
fig = plot_corner(result)
'''),
]

# ---------------------------------------------------------------------------------------- 04
NB04 = [
    md("""
# 04 · Non-detections and limits

When an ion is not detected the useful number is an upper limit on its column. tahr derives
it from the fit itself: the undetected ion shares the kinematics of the detected ones, and
its column is sampled with a prior that is flat in linear N. This notebook shows

1. why the LM fit cannot give a limit;
2. the in-fit limit: a linear-N prior and the 95.45th percentile;
3. that the same likelihood under the default log prior gives a "limit" that moves with the
   box floor, and is therefore not a limit;
4. the exact profile likelihood as an independent check.
"""),
    code(SETUP + '''
from tahr import (AbsorptionPipeline, LineWindowSet, ParamPrior, PriorSpec, Spectrum, CATALOG,
                  build_gaussian_lsf, build_voigt_absorber, least_squares_fit, mcmc_fit,
                  physical_summary, plot_ion_panels, save_mcmc_result)
from tahr.mcmc import build_problem
from tahr.mcmc.profile import profile_exact

OUT = Path("outputs/04")
OUT.mkdir(parents=True, exist_ok=True)
'''),
    md("""
## Data: H I detected, Si II and Si III not

One component at z = 0.1 with log N(H I) = 14.0. Si III 1206 and Si II 1260 are in the model
and in the windows, but the synthetic data contain no metal absorption. The broadening is
`turb_frac` with a physical box, so the metal lines share the H I kinematics.
"""),
    code('''
z = 0.1
LINES = ["HI_1215", "SiIII_1206", "SiII_1260"]
wave = np.concatenate([np.arange(1322.0, 1342.0, 0.01), np.arange(1382.0, 1391.0, 0.01)])
windows = LineWindowSet.uniform(tempnames=LINES, z=z, vmin=-250.0, vmax=250.0)
lsf = build_gaussian_lsf(wave, windows, fwhm_kms=18.0)

def absorber(N, floor=1e8):
    bounds = {"N_HI": (1e11, 1e17), "N_SiIII": (floor, 1e15), "N_SiII": (floor, 1e15),
              "v": (-60.0, 60.0), "T": (1e3, 1e5), "b_NT": (0.0, 30.0)}
    return build_voigt_absorber(LINES, z, {"kind": "turb_frac", "T_initial": 2e4, "b_other_initial": 10.0},
                                N_initial=N, v_initial=0.0, bounds=bounds)

truth = AbsorptionPipeline(absorbers=(absorber({"HI": 1e14, "SiIII": 1e8, "SiII": 1e8}),), continuum=None, lsf=lsf)
rng = np.random.default_rng(11)
sigma = np.full(wave.size, 0.05)
spec = Spectrum.from_arrays(wave, np.asarray(truth(jnp.asarray(wave))) + rng.normal(0.0, sigma), sigma)
'''),
    md("""
## 1. What the LM fit says

The best-fit column of an undetected ion is wherever the noise puts it. Its curvature σ is
either larger than the value itself or, when the fit stops at the lower bound, zero (the
bijector's derivative vanishes there). Neither is a limit.
"""),
    code('''
fit = least_squares_fit(AbsorptionPipeline(absorbers=(absorber({"HI": 1e13, "SiIII": 1e12, "SiII": 1e12}),),
                                           continuum=None, lsf=lsf), spec, windows)
s = physical_summary(fit)
for ion in ("HI", "SiIII", "SiII"):
    p = s[f"absorber_0_N_{ion}"]
    print(f"N({ion:5s}) = {p['value']:.3g} +- {p['sigma']:.2g} cm^-2   (lower bound {p['lo']:.0e})")
fig = plot_ion_panels(fit.pipeline, spec, windows, cols=3)
'''),
    md("""
## 2. The in-fit limit

For an undetected, optically thin line the likelihood is close to a Gaussian in linear N,
centred near zero, of width `σ_N = (Σ_pixels (∂F/∂N / σ)²)^(−1/2)`. A prior flat in N ≥ 0 turns it
into a half-Gaussian whose 95.45th percentile is 2σ_N: the one-sided 2σ upper limit. The
metal columns are therefore sampled with `ParamPrior(scale="linear")`; H I keeps the default
log prior.
"""),
    code('''
linear = PriorSpec(by_name={"absorber_0_N_SiIII": ParamPrior(scale="linear"),
                            "absorber_0_N_SiII": ParamPrior(scale="linear")})
res_lin = mcmc_fit(fit.pipeline, spec, windows, priors=linear, n_walkers=32, n_steps=4000, burn=1000,
                   seed=2, progress=False)
save_mcmc_result(res_lin, OUT / "linear_prior")
plt.close("all")                           # save_mcmc_result also draws its standard figures
print(f"max R-hat {res_lin.diagnostics['max_rhat']:.3f}, min ESS {res_lin.diagnostics['min_ess_bulk']:.0f}")

def upper_limit(result, name, q=95.45):
    N = 10.0 ** np.asarray(result.samples_physical[name]).ravel()     # samples are log10 N
    return np.log10(np.percentile(N, q))

for ion in ("SiIII", "SiII"):
    print(f"log N({ion}) < {upper_limit(res_lin, f'absorber_0_N_{ion}'):.2f}   (95.45th percentile, linear prior)")
'''),
    md("""
### Cross-checks: the Fisher width and the equivalent-width limit

`2σ_N` can be computed directly from the model: the derivative of the model flux with
respect to N at N → 0 (where the line is optically thin), summed over the window pixels. And
the classic 2σ equivalent-width limit converts to a column on the linear part of the curve of
growth, `N = 1.13×10²⁰ W_r / (f λ_r²)` (W_r, λ_r in Å). For Si III the three should agree.
"""),
    code('''
def model_flux(N_SiIII):
    p = AbsorptionPipeline(absorbers=(absorber({"HI": 1e14, "SiIII": N_SiIII, "SiII": 1e8}),), continuum=None, lsf=lsf)
    return np.asarray(p(jnp.asarray(wave)))

ref = CATALOG.lookup("SiIII_1206")
lam_obs = ref.lam0_aa * (1 + z)
in_win = np.abs(wave / lam_obs - 1) * 299792.458 < 250.0
dF_dN = (model_flux(1e10) - model_flux(1e8)) / (1e10 - 1e8)
sigma_N = 1.0 / np.sqrt(np.sum((dF_dN[in_win] / sigma[in_win]) ** 2))

core = np.abs(wave / lam_obs - 1) * 299792.458 < 60.0           # +-60 km/s integration range
sigma_W = np.sqrt(np.sum((sigma[core] * 0.01) ** 2)) / (1 + z)  # rest-frame EW error, A
N_ew = 1.13e20 * 2 * sigma_W / (ref.f * ref.lam0_aa**2)

print(f"Si III: in-fit limit {upper_limit(res_lin, 'absorber_0_N_SiIII'):.2f} | "
      f"Fisher 2 sigma_N {np.log10(2 * sigma_N):.2f} | 2-sigma EW limit over +-60 km/s {np.log10(N_ew):.2f}")
'''),
    md("""
The in-fit limit, log N(Si III) < 11.23, agrees with the Fisher estimate 2σ_N (11.25) to
0.02 dex: the sampler reproduces the half-Gaussian posterior the argument above predicts. The
equivalent-width limit is weaker by 0.27 dex because a box integration over ±60 km/s
weights every pixel equally, while the fit weights pixels by the line profile, a matched
filter. Both limits are upper limits; neither gets a ±. Si II 1260 gives log N(Si II) < 11.61.

The limits assume that the Si ions share the H I kinematics (velocity, `b_ref`, `f_turb`). A
broader line spreads the same equivalent width over more pixels and would give a somewhat
weaker limit; when an ion may sit in a different phase, give it its own component.

## 3. The same data under a log prior

With the default prior, flat in log N, the posterior below the detection threshold keeps
equal mass per decade all the way to the box floor. Its 95.45th percentile then depends on
where the floor is. The same fit with the floor at 10⁸ and at 10¹⁰ cm⁻²:
"""),
    code('''
results_log = {}
for floor in (1e8, 1e10):
    pipe = AbsorptionPipeline(absorbers=(absorber({"HI": 1e14, "SiIII": 1e11, "SiII": 1e11}, floor=floor),),
                              continuum=None, lsf=lsf)
    start = least_squares_fit(pipe, spec, windows).pipeline
    results_log[floor] = mcmc_fit(start, spec, windows, n_walkers=32, n_steps=4000, burn=1000, seed=2, progress=False)
    save_mcmc_result(results_log[floor], OUT / f"log_prior_floor{int(np.log10(floor))}")
    plt.close("all")

fig, ax = plt.subplots(figsize=(7, 3))
bins = np.linspace(7.5, 13.0, 80)
x = np.asarray(res_lin.samples_physical["absorber_0_N_SiIII"]).ravel()
ax.hist(x, bins=bins, density=True, histtype="step", color="k", label="linear prior")
for floor, r in results_log.items():
    x = np.asarray(r.samples_physical["absorber_0_N_SiIII"]).ravel()
    ax.hist(x, bins=bins, density=True, histtype="step", label=f"log prior, floor {floor:.0e}")
    print(f"log prior, floor {floor:.0e}: 95.45th percentile at log N = {upper_limit(r, 'absorber_0_N_SiIII'):.2f}")
print(f"linear prior:            95.45th percentile at log N = {upper_limit(res_lin, 'absorber_0_N_SiIII'):.2f}")
ax.set(xlabel="log N(Si III)", yticks=[])
ax.legend(fontsize=8);
'''),
    md("""
Under the log prior the posterior runs flat down to the floor, and its 95.45th percentile
moves from 10.86 to 11.08 when the floor is raised from 10⁸ to 10¹⁰ cm⁻²: it is a property of
the box, not of the data. The linear-prior limit (11.23) is not; moving its floor changes
nothing because a half-Gaussian starting at zero has no mass to lose there. The log-prior
numbers also come out *lower* than the honest limit: the log prior piles mass at small
columns and so understates what the data allow. Quote neither of them.

## 4. Profile likelihood

The profile likelihood fixes N(Si III) on a grid and re-optimises every other parameter. It
uses no prior at all, so it is an independent check of the limit. `bounds("95_upper")` returns
where the profile has fallen by Δ ln L = 1.35 (one-sided 95%, 1.64σ); `-inf` on the low side
means the data do not bound the column from below. The same level as the 95.45th percentile
(one-sided 2σ) is Δ ln L = 2, read off the curve below.
"""),
    code('''
problem = build_problem(fit.pipeline, spec, windows, priors=linear)
k = problem.param_names.index("absorber_0_N_SiIII")
grid = np.linspace(9.0, 12.6, 19)
prof = profile_exact(problem, k, grid)
lo, hi = prof.bounds("95_upper")
dlnl = prof.loglik - np.nanmax(prof.loglik)
two_sigma = float(np.interp(-2.0, dlnl[::-1], prof.grid[::-1]))      # dlnl falls monotonically here
print(f"profile maximum at log N = {prof.grid[np.nanargmax(prof.loglik)]:.1f} (the lowest grid point); failed points: {prof.n_failed()}")
print(f"one-sided 95% (dlnL = 1.35): log N(Si III) < {hi:.2f}; lower side: {lo}")
print(f"one-sided 2 sigma (dlnL = 2):  log N(Si III) < {two_sigma:.2f}   "
      f"(linear-prior 95.45th percentile: {upper_limit(res_lin, 'absorber_0_N_SiIII'):.2f})")

fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(prof.grid, dlnl, "o-")
ax.axhline(-1.3528, ls="--", color="0.5", label="one-sided 95%")
ax.axhline(-2.0, ls=":", color="0.3", label="one-sided 2σ")
ax.set(xlabel="log N(Si III)", ylabel="Δ ln L")
ax.legend(fontsize=8);
'''),
    md("""
The profile is highest at the lowest column on the grid: the data prefer no Si III at all, and
nothing bounds the column from below. Its one-sided 2σ crossing, log N < 11.16, agrees with the
linear-prior 95.45th percentile (11.23) to within 0.1 dex; the small difference is the
expected one between maximising over the other parameters and integrating over them. The
95% crossing (11.00) is lower because it is a lower confidence level (1.64σ), not a
different answer. Both methods give an upper limit, and neither depends on a box floor.

## How to report

- Sample undetected columns with a linear prior and quote the 95.45th percentile of linear N
  as an upper limit. Never give a ± for a non-detection.
- A percentile of a log-prior posterior that runs to the floor is a statement about the box.
- When the marginal and the profile disagree strongly, prior volume is doing the work; trust
  the profile.

`tahr.cloudy.from_tahr_mcmc` recognises columns sampled with a linear prior and enters them
in an ionization model as upper limits at this percentile (tutorial
[07](07_cloudy_inference.ipynb)). Reference: [docs/limits.md](../docs/limits.md).
"""),
]

# ---------------------------------------------------------------------------------------- 05
NB05 = [
    md("""
# 05 · A real HST/COS spectrum: 3C 273

This notebook fits an intervening H I Lyα absorber in the archival HST/COS G130M spectrum of
the quasar 3C 273 (z_em = 0.158), observed in 2012 (program 12038) and public in MAST. It
covers the steps a real spectrum adds to the synthetic tutorials:

1. downloading and reading a COS `x1dsum` file;
2. checking the COS lifetime position, which selects the LSF kernels;
3. normalising the continuum around the line;
4. fitting with the bundled COS LSF, and what a Gaussian LSF would have done instead;
5. a posterior: reading the convergence flag, and checking each marginal against its prior.

The absorber is the well-known Lyα line at z ≈ 0.120 (observed at 1361.6 Å), isolated from
Galactic lines. The spectrum (about 2 MB) is downloaded once into `mast_cache/`.
"""),
    code(SETUP + '''
import shutil
import urllib.request

from astropy.io import fits

from tahr import (AbsorptionPipeline, ContinuumPrior, ConvergenceConfig, LineWindowSet, Spectrum,
                  build_gaussian_lsf, build_instrument_lsf, build_voigt_absorber, least_squares_fit,
                  mcmc_fit, mosaic_from_windows, physical_samples_summary, physical_summary,
                  plot_ion_panels, save_mcmc_result)

OUT = Path("outputs/05")
OUT.mkdir(parents=True, exist_ok=True)
'''),
    md("""
## 1. Download

`lbgl31020` is one G130M association (central wavelength 1300 Å, 1192 s). The
`x1dsum` file is the calibrated, co-added 1D spectrum of both detector segments.
"""),
    code('''
DATASET = "lbgl31020"
path = Path("mast_cache") / f"{DATASET}_x1dsum.fits"
if not path.exists():
    path.parent.mkdir(exist_ok=True)
    url = f"https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:HST/product/{DATASET}_x1dsum.fits"
    with urllib.request.urlopen(url, timeout=120) as r, open(path, "wb") as fh:
        shutil.copyfileobj(r, fh)
print(path, f"{path.stat().st_size / 1e6:.1f} MB")
'''),
    md("""
## 2. Header: instrument setting and lifetime position

COS moves the FUV spectrum to a new detector position from time to time, and the LSF differs
between lifetime positions. tahr bundles kernels for lifetime positions 1 to 4; the
`LIFE_ADJ` keyword says which one the data were taken at.
"""),
    code('''
h0 = fits.getheader(path, 0)
h1 = fits.getheader(path, 1)
for key in ("TARGNAME", "INSTRUME", "OPT_ELEM", "CENWAVE", "LIFE_ADJ"):
    print(f"{key:9s} {h0[key]}")
print(f"DATE-OBS  {h1['DATE-OBS']}   EXPTIME {h1['EXPTIME']:.0f} s")
LP = int(h0["LIFE_ADJ"])
assert LP in (1, 2, 3, 4), "no bundled COS kernel for this lifetime position"
'''),
    md("""
## 3. Read and normalise

The table holds one row per detector segment (FUVA, FUVB). Pixels with `DQ_WGT = 0` are
flagged by the pipeline and dropped. The data stay at native sampling, which the bundled COS
kernels require.
"""),
    code('''
rows = fits.getdata(path, 1)
parts = []
for row in rows:
    w, f, e, dq = (np.asarray(row[k], dtype=float) for k in ("WAVELENGTH", "FLUX", "ERROR", "DQ_WGT"))
    good = (dq > 0) & np.isfinite(f) & (e > 0)
    parts.append((w[good], f[good], e[good]))
    print(f"{row['SEGMENT']}: {w[good].min():.1f}-{w[good].max():.1f} A, {good.sum()} good pixels, "
          f"median S/N per pixel {np.median(f[good] / e[good]):.1f}")
w, f, e = (np.concatenate(x) for x in zip(*parts))
order = np.argsort(w)
raw = Spectrum.from_arrays(w[order], f[order], e[order])

z = 0.12003
lam = 1215.6701 * (1 + z)
fig, ax = plt.subplots(figsize=(9, 3))
sel = np.abs(raw.wave_aa - lam) < 8
ax.step(raw.wave_aa[sel], raw.flux[sel] * 1e13, where="mid", lw=0.5, color="k")
ax.axvline(lam, color="C3", lw=0.8, ls=":", alpha=0.6)
ax.set(xlabel="observed wavelength (Å)", ylabel="flux (1e-13 erg/s/cm²/Å)");
'''),
    md("""
`normalize_around_lines` fits a quadratic to the line-free pixels within ±1200 km/s of the
line (outside ±200 km/s) and divides it out, returning only that region. A residual spline
continuum is still fitted with the line, its knot values bounded within ±15%; in the fit they
are marginalised under a 3% Gaussian prior.
"""),
    code('''
spec = raw.normalize_around_lines(["HI_1215"], z, pad_kms=1200.0, exclude_half_kms=200.0, degree=2)
windows = LineWindowSet.uniform(tempnames=["HI_1215"], z=z, vmin=-250.0, vmax=250.0)
print(f"{len(spec)} pixels kept, {int(windows.to_pixel_mask(spec.wave_aa).sum())} in the window")
'''),
    md("""
## 4. Fit with the bundled COS LSF

The LSF is built from the windows, for the lifetime position read from the header. One
component with a free total `b` (only H I is fitted, so `T` and the turbulent part cannot be
separated).
"""),
    code('''
cos_lsf = build_instrument_lsf(spec.wave_aa, windows, cos_lifetime_position=LP)

def model(lsf):
    absorber = build_voigt_absorber(["HI_1215"], z, {"kind": "per_ion_total", "b_initial": {"HI": 25.0}},
                                    N_initial={"HI": 1e13}, v_initial=0.0,
                                    bounds={"N_HI": (1e11, 1e17), "v": (-80.0, 80.0), "b_HI": (3.0, 100.0)})
    cont = mosaic_from_windows(spec, windows, n_interior_knots=2, coef_rel_bounds=(0.85, 1.15))
    return AbsorptionPipeline(absorbers=(absorber,), continuum=cont, lsf=lsf)

fit = least_squares_fit(model(cos_lsf), spec, windows, marginalize_continuum=True,
                        continuum_prior=ContinuumPrior(sigma_frac=0.03))
s = physical_summary(fit)
print(f"{fit.termination_reason}, chi2/pixel = {2 * fit.final_loss / windows.to_pixel_mask(spec.wave_aa).sum():.2f}")
print(f"COS LSF:      log N = {np.log10(s['absorber_0_N_HI']['value']):.3f}   "
      f"b = {s['absorber_0_b_HI']['value']:.1f} km/s   v = {s['absorber_0_v']['value']:+.1f} km/s")
fig = plot_ion_panels(fit.pipeline, spec, windows, vrange_kms=300.0, cols=1, width_per_col=7, height_per_row=2.6)
'''),
    md("""
### The same fit with a Gaussian LSF

A Gaussian at the nominal resolving power of G130M (R ≈ 18 000, 16.7 km/s FWHM) lacks the
broad wings of the real COS profile. With it the fit attributes part of the instrumental
broadening to the gas.
"""),
    code('''
gauss_fit = least_squares_fit(model(build_gaussian_lsf(spec.wave_aa, windows, fwhm_kms=16.7)),
                              spec, windows, marginalize_continuum=True,
                              continuum_prior=ContinuumPrior(sigma_frac=0.03))
g = physical_summary(gauss_fit)
print(f"Gaussian LSF: log N = {np.log10(g['absorber_0_N_HI']['value']):.3f}   "
      f"b = {g['absorber_0_b_HI']['value']:.1f} km/s   v = {g['absorber_0_v']['value']:+.1f} km/s   "
      f"chi2 = {2 * gauss_fit.final_loss:.1f} (COS LSF: {2 * fit.final_loss:.1f})")
'''),
    md("""
With the Gaussian LSF, `b` comes out about 3 km/s larger and χ² is worse by about 11 for the
same number of free parameters. The column moves less (0.04 dex): the line is only mildly
saturated (central optical depth about 1), so its equivalent width, which the convolution
preserves, largely fixes N. For COS data use the tabulated LSF of the right lifetime position.

## 5. Posterior

Three sampled parameters (N, v, b) with the continuum coefficients marginalised and the knot
positions held at the LM values. The default priors are flat in log N, in v and in b within
the model's bounds.
"""),
    code('''
result = mcmc_fit(fit.pipeline, spec, windows, marginalize_continuum=True,
                  continuum_prior=ContinuumPrior(sigma_frac=0.03), sample_continuum_loc=False,
                  n_walkers=32, init_jitter=0.02, n_steps="auto",
                  convergence=ConvergenceConfig(max_steps=20_000), seed=0, progress=False)
save_mcmc_result(result, OUT / "run")
plt.close("all")
ctrl = result.diagnostics["controller"]
print(f"converged={ctrl['converged']} after {ctrl['true_steps']} steps; max R-hat "
      f"{result.diagnostics['max_rhat']:.3f}, min ESS {result.diagnostics['min_ess_bulk']:.0f}")
for name, p in result.diagnostics["prior_spec"].items():
    q = physical_samples_summary(result)[name]
    print(f"{name:16s} prior {p:32s} q16 {q['q16']:7.3f}  median {q['median']:7.3f}  q84 {q['q84']:7.3f}")

fig, axes = plt.subplots(1, 3, figsize=(10, 2.6))
for ax, name, (lo, hi), is_log in zip(axes, result.free_param_names, result.free_param_bounds,
                                      result.free_param_uses_log):
    x = np.asarray(result.samples_physical[name]).ravel()
    ax.hist(x, bins=50, density=True)
    ax.set_title(f"{name}  (box {np.log10(lo) if is_log else lo:g} .. {np.log10(hi) if is_log else hi:g})", fontsize=8)
    ax.set_yticks([])
fig.tight_layout()
'''),
    md("""
**This chain did not converge, so none of its numbers may be quoted.** The controller ran
to `max_steps` and reports `converged=False` (max R-hat 1.12, min bulk ESS 122). The
histograms show why. 23 of the 24 walkers agree on one narrow solution, but one walker spent
the whole run apart from them, at log N ≈ 16.0-16.3 with `b` pressed against the 3 km/s floor
of its box. The sampler cannot bring it back: its moves step a walker by differences between
other walkers' positions, and with the other 23 in one narrow cluster those steps are far too
small to cross the gap.

That one walker holds about 4% of the samples, too few to show in the 16th-84th percentile
ranges printed above, which is why reading only those ranges would miss the problem. A check
of each marginal against its prior catches it. The tail toward high N makes the median of N
depend on the prior: flat in N instead of flat in log N would move it by more than 2 dex. The
pile-up at the `b` floor leaves `b` with no lower bound from the data. Both come from the
stranded walker.

What to do with such a run:

- read `converged` and R-hat first, before any quantile;
- plot every marginal over its full range, as above; a cluster at a box edge, or far from
  the rest, is a stranded walker or a second mode;
- rerun the chain, for example with another seed or more walkers, and check that the
  stranded walker is gone before you quote anything.

Two further points hold for a converged run on these data as well. The 16th-84th
percentile ranges include the residual continuum (marginalised under its 3% prior), but not
the choice of continuum order or of LSF, and the Gaussian-LSF comparison above shows that the
LSF alone moves `b` by about 3 km/s. A χ² per pixel of 1.27 means that either the pipeline
errors are somewhat underestimated or the model misses some structure, so the true
uncertainties are larger than the statistical ones. A single Lyα line also cannot separate
thermal from turbulent broadening, so `b` gives at most an upper limit on the temperature,
`T < m_H b² / 2k`.

Next: [06_cloudy_grids](06_cloudy_grids.ipynb). Reference for LSFs:
[docs/models.md](../docs/models.md#line-spread-functions).
"""),
]

# A smooth analytic stand-in for photoionization equilibrium, shared by 06 and 07. It is NOT
# Cloudy: ion fractions are Gaussians in log U, with Cloudy's default solar abundances.
ANALYTIC_MODEL = '''
from tahr.cloudy.abundances import CLOUDY_DEFAULT

LOG_PHI_OVER_C = -6.5          # log10(phi/c) of the ionizing background, so log U = -6.5 - log n_H
ION_FRACTIONS = {              # ion: (centre in log U, width, peak log f)
    "CII": (-3.6, 0.6, -0.3), "CIII": (-2.8, 0.6, -0.2), "CIV": (-2.0, 0.5, -0.4),
    "SiII": (-3.6, 0.6, -0.4), "SiIII": (-3.0, 0.6, -0.2), "SiIV": (-2.3, 0.5, -0.5),
    "OVI": (-1.2, 0.5, -0.6),
}
ELEMENT = {"CII": "C", "CIII": "C", "CIV": "C", "SiII": "Si", "SiIII": "Si", "SiIV": "Si", "OVI": "O"}

def analytic_cloud(logZ, lognH, logNHI):
    """log columns of H I, H II and the metal ions, plus log T, log U and log N_H (all log10)."""
    logU = LOG_PHI_OVER_C - lognH
    logNH = logNHI + 3.0 + 0.8 * (logU + 3.0)            # the neutral fraction falls with U
    out = {"HI": logNHI + 0 * logU, "HII": np.log10(10**logNH - 10**logNHI)}
    for ion, (c, w, peak) in ION_FRACTIONS.items():
        out[ion] = logNH + CLOUDY_DEFAULT[ELEMENT[ion]] - 12.0 + logZ + peak - 0.5 * ((logU - c) / w) ** 2
    return out, {"logT": 4.0 + 0.15 * (logU + 3.0), "logU": logU, "logNH_total": logNH}
'''

# ---------------------------------------------------------------------------------------- 06
NB06 = [
    md("""
# 06 · Photoionization grids

`tahr.cloudy` compares observed column densities with a grid of Cloudy models. This notebook
walks through the grid side:

1. specifying a grid (`GridSpec`) and rendering a Cloudy input;
2. running it (`run_grid`, which needs Cloudy) and checking progress (`check_grid`);
3. assembling the outputs into an `IonGrid`;
4. interpolating it, checking the interpolation error, and plotting.

So that it runs without a Cloudy installation, step 2 is replaced by a stand-in that writes
the two output files the assembler reads (`.col`, `.avr`) from a smooth analytic model of
ionization equilibrium. Everything downstream is the real code path. Treat the numbers as
illustrations, not physics.
"""),
    code(SETUP + '''
import tempfile

from tahr.cloudy import (CloudySpec, GridAxes, GridInterpolator, GridSpec, IonGrid, assemble_grid,
                         check_grid, leave_one_out_error, render_input, to_cloudy)
from tahr.cloudy.plots import plot_grid_map, plot_ion_curves

OUT = Path("outputs/06")
OUT.mkdir(parents=True, exist_ok=True)
'''),
    md("""
## 1. Specifying a grid

A `GridSpec` names the grid, its axes (log10 units except `z`) and the Cloudy settings. With
`stop="neutral"` each model stops at the neutral column given by its `logNHI` axis value;
`"total"` would use a total hydrogen column axis `logNH`. The background is the
Haardt & Madau (2012) UV background at the redshift of each point.
"""),
    code('''
spec = GridSpec(
    name="tutorial_hm12",
    axes=GridAxes.from_ranges(z=[0.1], logZ=(-2.0, 0.0, 0.5), lognH=(-4.5, -2.0, 0.5),
                              logNHI=(14.0, 17.0, 0.5)),
    cloudy=CloudySpec(uvb="HM12"),
    stop="neutral",
)
print(spec.axis_names, spec.shape, f"{spec.n_points} models")
point = next(spec.points())
print("first point:", point, "-> file prefix", spec.prefix(point))
print(render_input(spec, point))
spec.to_yaml(OUT / "spec.yaml");
'''),
    md("""
## 2. Running Cloudy

With Cloudy installed and configured (`docs/configuration.md`), the grid would be run with

```python
from tahr.cloudy import run_grid, verify_environment
verify_environment()                                   # one-zone smoke test of the install
report = run_grid(spec, grid_dir, n_workers=16)        # resumable; skips finished points
```

`run_grid` writes `input_files/`, `output_files/` and a `status.jsonl` log under `grid_dir`.
`check_grid` reports which points are finished at any time:
"""),
    code('''
grid_dir = Path(tempfile.mkdtemp(prefix="tahr_grid_"))
print(check_grid(spec, grid_dir).summary())
'''),
    md("""
**Stand-in for Cloudy.** The helper below writes, for every grid point, the `.col` (column
density of each species, Cloudy labels) and `.avr` (hydrogen-weighted temperature) files a
Cloudy run would have produced, from the analytic model defined in the next cell.
"""),
    code(ANALYTIC_MODEL + '''

def write_standin_outputs(spec, grid_dir):
    out = Path(grid_dir) / "output_files"
    out.mkdir(parents=True, exist_ok=True)
    ions = ["HI", "HII"] + list(ION_FRACTIONS)
    header = "#column density\\t" + "\\t".join(to_cloudy(ion) for ion in ions)
    for p in spec.points():
        cols, extra = analytic_cloud(p["logZ"], p["lognH"], p["logNHI"])
        values = "\\t".join(f"{10**cols[ion]:.6e}" for ion in ions)
        (out / f"{spec.prefix(p)}.col").write_text(header + "\\n" + values + "\\n")
        (out / f"{spec.prefix(p)}.avr").write_text(f"#averages\\t TEMP HYDR 1 1\\n\\t {10**extra['logT']:.6e}\\n")

write_standin_outputs(spec, grid_dir)
print(check_grid(spec, grid_dir).summary())
'''),
    md("""
## 3. Assembling

`assemble_grid` reads every point into one array of log columns plus per-cell extras.
Normally it also reads each model's `.out` log for the run status, the ionization parameter
and the solar abundances Cloudy used; the stand-in wrote no logs, so `read_out=False`, and
the ionization parameter is filled in from the analytic relation instead.
"""),
    code('''
grid = assemble_grid(spec, grid_dir, read_out=False)
print(grid.describe())
_, lognH, _ = np.meshgrid(grid.axes["logZ"], grid.axes["lognH"], grid.axes["logNHI"], indexing="ij")
grid.extras["logU"] = (LOG_PHI_OVER_C - lognH)[None]
grid.save(OUT / "grid.npz")
grid = IonGrid.load(OUT / "grid.npz")
print("species:", grid.species, " shape:", grid.shape)
'''),
    md("""
Cells that were not computed would be NaN; species Cloudy trimmed to zero are floored at
log N = −30. The grid also records its `GridSpec` and an example input in `grid.meta`.

## 4. Interpolating

`GridInterpolator` is multilinear in log space and never extrapolates: outside the grid it
returns NaN, which the likelihood turns into −∞. Fixing `z` removes the single-valued
redshift axis.
"""),
    code('''
interp = GridInterpolator(grid, fixed={"z": 0.1})
print(interp.axis_names)
at = interp.evaluate(logZ=-0.7, lognH=-3.2, logNHI=15.2)
print({ion: round(v, 2) for ion, v in at.items()})
print("outside the grid:", interp(np.array([[-0.7, -6.0, 15.2]]))[0][:3])
'''),
    md("""
**Is the grid fine enough?** `leave_one_out_error` predicts each interior node from its two
neighbours along one axis: the error a grid twice as coarse would make. Compare it with the
observational errors (typically 0.05-0.1 dex) before trusting a spacing.

In the stand-in the columns are exactly linear in `logNHI`, so only the density axis is
interesting here.
"""),
    code('''
loo = leave_one_out_error(grid, "lognH", species=["CII", "SiIII", "CIV"])
print(loo[["species", "n", "median", "p95", "max"]].round(3).to_string(index=False))
'''),
    md("""
With 0.5 dex steps in density the interpolation error is 0.35-0.5 dex, far larger than
typical measurement errors: this demonstration grid is too coarse for inference, which is
exactly what the test is for. Tutorial 07 uses 0.25 dex steps. High ions, whose columns
change fastest with density, are the most sensitive. Two standard views of a grid:
"""),
    code('''
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
plot_ion_curves(grid, x="lognH", fixed={"logZ": -0.5, "logNHI": 15.0},
                species=["HI", "CII", "CIII", "CIV", "SiII", "SiIII", "SiIV"], ax=axes[0])
plot_grid_map(grid, x="lognH", y="logZ", fixed={"logNHI": 15.0}, shade="SiIII",
              contours={"CII": 13.0, "CIII": 13.0}, ax=axes[1])
fig.tight_layout()
'''),
    md("""
Next: [07_cloudy_inference](07_cloudy_inference.ipynb) fits such a grid to the columns of a
Voigt posterior. Reference: [docs/cloudy.md](../docs/cloudy.md).
"""),
]

# ---------------------------------------------------------------------------------------- 07
NB07 = [
    md("""
# 07 · From a Voigt posterior to cloud parameters

This notebook runs the complete chain on synthetic data: a cloud of known metallicity,
density and neutral column produces the columns of a synthetic spectrum; a Voigt fit and its
posterior measure them; `tahr.cloudy` turns that posterior back into the cloud parameters.

1. an analytic ionization grid (the stand-in of tutorial [06](06_cloudy_grids.ipynb));
2. a synthetic spectrum of the cloud, fitted with `mcmc_fit`;
3. `from_tahr_mcmc`: observations from the saved Voigt posterior, detections and limits;
4. `CloudModel` and `fit_cloudy`;
5. checking each result against its prior box, and the figures.
"""),
    code(SETUP + '''
from tahr import (AbsorptionPipeline, ConvergenceConfig, LineWindowSet, ParamPrior, PriorSpec, Spectrum,
                  build_gaussian_lsf, build_voigt_absorber, least_squares_fit, mcmc_fit,
                  physical_summary, plot_ion_panels, save_mcmc_result)
from tahr.cloudy import CloudModel, GridInterpolator, IonGrid, Phase, fit_cloudy, from_tahr_mcmc, save_cloudy_result
from tahr.cloudy.plots import plot_cloudy_corner, plot_ion_ladder

OUT = Path("outputs/07")
OUT.mkdir(parents=True, exist_ok=True)
'''),
    md("""
## 1. The grid

The analytic stand-in, tabulated on a grid like a Cloudy grid would be: `logZ` from −3 to +1,
`lognH` from −5 to −1 and `logNHI` from 13 to 18, in 0.25 dex steps, at z = 0.1.
"""),
    code(ANALYTIC_MODEL + '''

axes = {"z": np.array([0.1]), "logZ": np.arange(-3.0, 1.01, 0.25),
        "lognH": np.arange(-5.0, -0.99, 0.25), "logNHI": np.arange(13.0, 18.01, 0.25)}
_, Z, nH, NHI = np.meshgrid(*axes.values(), indexing="ij")
cols, extras = analytic_cloud(Z, nH, NHI)
species = tuple(cols)
grid = IonGrid(axes, species, np.stack([cols[s] for s in species], axis=-1), extras,
               {"name": "analytic_demo", "z": 0.1})
interp_all = GridInterpolator(grid, fixed={"z": 0.1})
print(grid.describe())
'''),
    md("""
## 2. A synthetic spectrum of a known cloud

The cloud has [Z/H] = −0.5, log n_H = −3.0 (log U = −3.5) and log N(H I) = 15.0. Its columns,
read off the grid, go into one Voigt component with the cloud's temperature, observed at
18 km/s resolution and S/N ≈ 20. At this ionization parameter C IV, Si IV and O VI are far
too weak to detect.
"""),
    code('''
TRUTH = {"logZ": -0.5, "lognH": -3.0, "logNHI": 15.0}
true_cols = interp_all.evaluate(**TRUTH)
logT_true = float(analytic_cloud(TRUTH["logZ"], TRUTH["lognH"], TRUTH["logNHI"])[1]["logT"])
print({ion: round(v, 2) for ion, v in true_cols.items() if ion != "HII"}, f"log T = {logT_true:.2f}")

z = 0.1
LINES = ["HI_1215", "HI_1025", "HI_972", "CII_1334", "CIII_977", "SiII_1260", "SiIII_1206",
         "SiIV_1393", "CIV_1548", "OVI_1031"]
IONS = ["HI", "CII", "CIII", "SiII", "SiIII", "SiIV", "CIV", "OVI"]
BOUNDS = {"N_HI": (1e12, 1e18), "v": (-60.0, 60.0), "T": (1e3, 1e6), "b_other": (0.0, 40.0),
          **{f"N_{ion}": (1e8, 1e16) for ion in IONS[1:]}}

def cloud_absorber(cols, T=10**logT_true, b_other=8.0):
    return build_voigt_absorber(LINES, z, {"kind": "thermal", "T_initial": T, "b_other_initial": b_other},
                                N_initial={ion: 10**cols[ion] for ion in IONS}, v_initial=0.0, bounds=BOUNDS)

wave = np.arange(1060.0, 1710.0, 0.01)
windows = LineWindowSet.uniform(tempnames=LINES, z=z, vmin=-250.0, vmax=250.0)
keep = windows.to_pixel_mask(wave) | LineWindowSet.uniform(tempnames=LINES, z=z, vmin=-600.0, vmax=600.0).to_pixel_mask(wave)
wave = wave[keep]
lsf = build_gaussian_lsf(wave, windows, fwhm_kms=18.0)
truth = AbsorptionPipeline(absorbers=(cloud_absorber(true_cols),), continuum=None, lsf=lsf)
rng = np.random.default_rng(5)
sigma = np.full(wave.size, 0.05)
spec = Spectrum.from_arrays(wave, np.asarray(truth(jnp.asarray(wave))) + rng.normal(0.0, sigma), sigma)
print(f"{wave.size} pixels around {len(LINES)} transitions")
'''),
    md("""
### LM fit and posterior

The fit starts with every metal column at 10¹² cm⁻². In the LM fit, C IV, Si IV and O VI run to
their lower bound: they are not detected. Their columns are therefore sampled with a prior flat
in linear N (tutorial [04](04_limits.ipynb)); the detected ions keep the default prior flat in
log N, which is also what makes the Voigt posterior usable as a likelihood in the next step.
"""),
    code('''
start = cloud_absorber({"HI": 14.5, **{ion: 12.0 for ion in IONS[1:]}}, T=2e4, b_other=10.0)
fit = least_squares_fit(AbsorptionPipeline(absorbers=(start,), continuum=None, lsf=lsf), spec, windows)
s = physical_summary(fit)
print(fit.termination_reason, {ion: round(float(np.log10(s[f"absorber_0_N_{ion}"]["value"])), 2) for ion in IONS})
fig = plot_ion_panels(fit.pipeline, spec, windows, cols=5, vrange_kms=250.0)
'''),
    code('''
UNDETECTED = ["SiIV", "CIV", "OVI"]
priors = PriorSpec(by_name={f"absorber_0_N_{ion}": ParamPrior(scale="linear") for ion in UNDETECTED})
voigt = mcmc_fit(fit.pipeline, spec, windows, priors=priors, n_steps="auto",
                 convergence=ConvergenceConfig(max_steps=30_000), seed=3, progress=False)
save_mcmc_result(voigt, OUT / "voigt")
plt.close("all")
ctrl = voigt.diagnostics["controller"]
print(f"converged={ctrl['converged']} after {ctrl['true_steps']} steps; max R-hat {voigt.diagnostics['max_rhat']:.3f}, "
      f"min ESS {voigt.diagnostics['min_ess_bulk']:.0f}, {voigt.wall_s:.0f} s")
'''),
    md("""
## 3. Observations from the saved posterior

`from_tahr_mcmc` reads the two files `save_mcmc_result` wrote. For each column it decides,
from the chain and the recorded prior, how the column enters the ionization likelihood:

- a column sampled with a linear prior is a non-detection: an upper limit at its 95.45th
  percentile;
- a log-prior column whose median sits at its prior floor is also treated as an upper limit;
- every other column enters as a kernel density estimate of its posterior samples, which is
  the correct likelihood because the Voigt prior was flat in log N.

H I is a measurement here because Lyβ and Lyγ are not saturated. When only saturated Lyman
lines are available, the Voigt posterior of N(H I) reflects the prior and the line-shape model
more than the data; enter it as a flat range between the bounds the data do support, with
`ranges={"c0/HI": (lo, hi)}`.
"""),
    code('''
obs = from_tahr_mcmc(OUT / "voigt", name="synthetic", z=z, labels={0: "c0"})
print(obs.describe())
'''),
    md("""
## 4. The ionization model

One `Phase` samples `logZ`, `lognH` and `logNHI` inside the grid box, which is therefore the
prior: flat in each, over the grid's range. `fit_cloudy` first locates the best point of the
box (a Sobol scan refined by a local optimisation) and starts the walkers in a small ball
around it (`init_jitter=0.05` in the sampler's unbounded coordinates). A wide starting ball
can strand a walker in a low-probability pocket of the piecewise-linear interpolated surface;
the differential-evolution moves then cannot bring it back, and the convergence controller
reports `converged=False`. Always read that flag.
"""),
    code('''
interp = GridInterpolator(grid, species=obs.ions(), fixed={"z": z})
model = CloudModel(interp, [Phase("c0")], obs=obs)
res = fit_cloudy(model, obs, n_steps="auto", init_jitter=0.05, seed=0, progress=False)
save_cloudy_result(res, OUT / "cloudy", obs=obs)
print(f"converged={res.converged}, {res.n_walkers} walkers x {res.n_steps} steps; prior boxes:")
for name, (lo, hi) in zip(res.free_param_names, res.free_param_bounds):
    print(f"  {name:10s} uniform on [{lo:g}, {hi:g}]")
for name in list(res.free_param_names) + ["c0_logU", "c0_logT", "c0_logL_kpc"]:
    q = res.summary[name]
    print(f"{name:12s} q16 {q['q16']:7.2f}  median {q['median']:7.2f}  q84 {q['q84']:7.2f}")
print("truth:", TRUTH, f"logU = {LOG_PHI_OVER_C - TRUTH['lognH']:.2f}")
'''),
    md("""
## 5. What the data set

As with any posterior, compare each marginal with its prior box before quoting it.
"""),
    code('''
fig, axes = plt.subplots(1, 3, figsize=(10, 2.6))
for ax, name, (lo, hi) in zip(axes, res.free_param_names, res.free_param_bounds):
    ax.axvspan(lo, hi, color="0.9")
    ax.hist(res.flat(name), bins=60, range=(lo, hi), density=True)
    ax.axvline(TRUTH[name.split("_", 1)[1]], color="C3")
    ax.set_title(name, fontsize=9); ax.set_yticks([])
fig.tight_layout()
'''),
    md("""
All three sampled parameters are measured: each posterior is narrow, far from both edges of
the grid, and would not move if the grid were extended. The derived quantities computed from
them are measured as well:

| Quantity | Posterior (median, 16th-84th) | Input |
|---|---|---|
| [Z/H] (`c0_logZ`) | −0.43 ± 0.04 | −0.5 |
| log n_H (cm⁻³) | −2.98 ± 0.02 | −3.0 |
| log N(H I) (cm⁻²) | 14.95 ± 0.02 | 15.0 |
| log U (derived) | −3.52 ± 0.02 | −3.5 |
| log L (kpc, derived) | −0.97 ± 0.03 | |

The metallicity comes out 0.07 dex (2.0σ) above its input value. It follows N(H I), which
the Voigt fit measured 0.05 dex low in this noise realisation; the errors are statistical
only. With a real grid, add the interpolation error (tutorial 06) and the systematic
uncertainty of the ionizing background.

The C IV, Si IV and O VI limits enter as soft one-sided terms: they constrain the model only
where its predicted column would exceed them, which the ion ladder below shows directly.

The ion ladder compares the predicted columns (posterior draws) with the observations, ions
sorted by ionization energy; limits are arrows.
"""),
    code('''
fig = plot_ion_ladder(res, obs)
'''),
    code('''
fig = plot_cloudy_corner(res)
'''),
    md("""
## Going further

- **Relative abundances**: `Phase("c0", offsets={"C": (-1, 1)})` adds a free [C/Si]
  (`reference="Si"` by default), a constant shift of every carbon ion.
- **Several phases**: `CloudModel(..., mapping={"c0": ["cool", "warm"]})` predicts a component
  as the sum of two phases, with `ties` and `inequalities` between their parameters.
- **Cloud-size priors**: `max_length_kpc`, `total_max_length_kpc`, `jeans=True`.
- **Abundance patterns**: `Phase(abundance_pattern=...)` is the extension point for
  element-dependent patterns (`docs/cloudy.md`).
- A real grid: `IonGrid.load(...)` on the output of `assemble_grid` (tutorial 06).
"""),
]

NOTEBOOKS = {
    "01": ("01_quickstart.ipynb", NB01),
    "02": ("02_building_models.ipynb", NB02),
    "03": ("03_mcmc_and_priors.ipynb", NB03),
    "04": ("04_limits.ipynb", NB04),
    "05": ("05_real_cos_spectrum.ipynb", NB05),
    "06": ("06_cloudy_grids.ipynb", NB06),
    "07": ("07_cloudy_inference.ipynb", NB07),
}


def build(keys) -> None:
    for key in keys:
        fname, cells = NOTEBOOKS[key]
        nb = new_notebook(cells=cells, metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        })
        nbformat.validate(nb)
        nbformat.write(nb, HERE / fname)
        print("wrote", fname)


def refresh_text(keys) -> None:
    """Replace the markdown cells of executed notebooks, keeping every output.

    The quoted results in a tutorial's text come from its executed outputs, and a rerun of a
    sampler is not bit-reproducible, so the text is updated in place rather than by
    re-executing. Refuses if any code cell differs from the builder.
    """
    for key in keys:
        fname, cells = NOTEBOOKS[key]
        nb = nbformat.read(HERE / fname, as_version=4)
        if [c.cell_type for c in nb.cells] != [c.cell_type for c in cells]:
            raise SystemExit(f"{fname}: cell layout differs from the builder; rebuild and execute")
        for old, new in zip(nb.cells, cells):
            if old.cell_type == "code" and old.source != new.source:
                raise SystemExit(f"{fname}: a code cell differs from the builder; rebuild and execute")
            if old.cell_type == "markdown":
                old.source = new.source
        nbformat.write(nb, HERE / fname)
        print("updated text of", fname)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--text":
        refresh_text(args[1:] or list(NOTEBOOKS))
    else:
        build(args or list(NOTEBOOKS))
