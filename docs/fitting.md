# Least-squares fitting

`least_squares_fit` finds the maximum-likelihood parameters of a pipeline with
Levenberg-Marquardt (LM). It is the first step of every analysis: it gives a starting
point and a covariance estimate, and its fit figure is what you inspect before spending
time on a posterior.

## A complete fit

```python
import numpy as np
import jax.numpy as jnp
from tahr import (AbsorptionPipeline, LineWindowSet, Spectrum, build_gaussian_lsf,
                  build_voigt_absorber, least_squares_fit, mosaic_from_windows,
                  physical_summary, save_fit_result)

z = 0.1
wave = np.arange(1330.0, 1344.0, 0.01)
windows = LineWindowSet.uniform(tempnames=["HI_1215"], z=z, vmin=-400.0, vmax=400.0)
lsf = build_gaussian_lsf(wave, windows, fwhm_kms=18.0)

def absorber(logN, b, v):
    return build_voigt_absorber(
        ["HI_1215"], z, {"kind": "per_ion_total", "b_initial": {"HI": b}},
        N_initial={"HI": 10.0**logN}, v_initial=v,
        bounds={"N_HI": (1e11, 1e17), "v": (-150.0, 150.0), "b_HI": (2.0, 100.0)})

truth = AbsorptionPipeline(absorbers=(absorber(13.8, 25.0, -20.0),), continuum=None, lsf=lsf)
rng = np.random.default_rng(1)
sigma = np.full(wave.size, 0.03)
spec = Spectrum.from_arrays(wave, np.asarray(truth(jnp.asarray(wave))) + rng.normal(0.0, sigma), sigma)

pipe = AbsorptionPipeline(absorbers=(absorber(13.0, 15.0, 0.0),),
                          continuum=mosaic_from_windows(spec, windows, n_interior_knots=2),
                          lsf=lsf)
fit = least_squares_fit(pipe, spec, windows)
print(fit.converged, fit.termination_reason, fit.n_steps, round(fit.final_loss, 1))
```

`least_squares_fit(pipeline, spectrum, windows)` minimises
`L = ½ Σ ((data − model) / σ)²` over the window pixels with finite, positive σ. For a
`JointPipeline`, pass sequences of spectra and window sets.

## Convergence

The LM loop stops when any of three criteria fires, as in MINPACK and scipy:

| Criterion | Test | Parameters (defaults) |
|---|---|---|
| `"cauchy"` | per-element parameter and residual steps below `atol + rtol·|value|` (RMS over elements) | `rtol=1e-7`, `atol=1e-7`, `norm` |
| `"ftol"` | relative change of `L` below `ftol` on an accepted step | `ftol=1e-5` |
| `"gtol"` | max-norm of the gradient below `gtol` | `gtol=1e-7` |

`FitResult.termination_reason` says which fired, or `"max_steps"` (`max_steps=200`) with
`converged=False`. Bounded parameters make the parameter-step test slow to fire (a raw
step near a bound moves the physical value very little), which is why the relative cost
change usually ends a fit. `ftol=1e-5` is looser than scipy's default; tighten it when you
need the optimum to more digits.

A fit that ends on `max_steps`, or with a parameter at its bound, is not finished.
Look at the fit (`quicklook`, `plot_ion_panels`) before reading any number from it.

## What a fit returns

`FitResult` fields:

| Field | Meaning |
|---|---|
| `pipeline` | the model at the optimum |
| `converged`, `termination_reason`, `n_steps`, `final_loss` | convergence record; `final_loss` is `½ χ²` |
| `cov_raw` | `pinv(JᵀJ)` in raw parameter space, in flat parameter order |
| `jacobian`, `residuals` | weighted Jacobian and residuals at the optimum (pixel rows, then any prior or constraint rows) |
| `marginalized_continuum`, `continuum_coef_hat`, `continuum_coef_cov`, `continuum_coef_names` | the conditional continuum solution when `marginalize_continuum=True` |

`physical_summary(fit)` maps every free parameter to physical units:

```python
summary = physical_summary(fit)
s = summary["absorber_0_N_HI"]
print(f"log N(HI) = {np.log10(s['value']):.3f}   (sigma_N / N = {s['sigma'] / s['value']:.3f})")
print(summary["absorber_0_b_HI"])
```

Each entry is `{"value", "sigma", "lo", "hi"}`: the physical value, a 1σ propagated
from `cov_raw` through the bijector's derivative, and the bounds. Column densities and
temperatures are linear here (cm⁻², K). The σ is a curvature estimate at the optimum, not
rescaled by the reduced χ². It is useful for seeding and sanity checks; it says nothing
reliable about a parameter near its bound (where the bijector derivative vanishes), about
asymmetric or multimodal uncertainties, or about upper limits. Use the MCMC layer for
quoted uncertainties ([sampling.md](sampling.md)).

## Exact continuum marginalisation

Conditional on the knot positions, each spline piece is linear in its knot values, and the
convolution is linear too, so the model is affine in the continuum coefficients `c`:
`model = m0(θ) + M(θ) c`. With a Gaussian prior `c ~ N(μ, Σc)`, `c` can be solved for or
integrated out exactly instead of being fitted.

```python
from tahr import ContinuumPrior

fit_vp = least_squares_fit(pipe, spec, windows, marginalize_continuum=True,
                           continuum_prior=ContinuumPrior(sigma_frac=0.1))
print(fit_vp.termination_reason, fit_vp.continuum_coef_names[:2])
```

With `marginalize_continuum=True` the LM fit uses variable projection: the coefficients
leave the LM parameter vector, and at every iteration they are set to their conditional
optimum `ĉ(θ)` under the prior. The knot positions remain LM parameters. Fits with many
continuum knots converge more reliably this way. `physical_summary` reports `ĉ` with its
conditional σ under the usual `continuum_{p}_coef{k}` names.

`ContinuumPrior` sets the Gaussian: mean at the centre of each piece's coefficient box
(the local flux level for `scale="local"` pieces, 1 for normalised ones) unless `mean` is
given; width `sigma_frac · |mean|` (default 0.1), or `sigma_abs`, or `sigma_rel_box` times
the half-width of each piece's own box (use this when pieces carry boxes of different
widths). This Gaussian replaces the hard coefficient box: it is a different prior, and
choosing it is part of the model.

`mcmc_fit(..., marginalize_continuum=True)` integrates the same coefficients out of the
likelihood analytically ([sampling.md](sampling.md#continuum-marginalisation)).

## Holding parameters fixed

- `freeze=` on an absorber fixes its `v`, `N`, `T` or `b` groups.
- `filter_fn` takes a per-leaf predicate, or a boolean pytree of the pipeline's structure
  (for example from `jax.tree_util.tree_map(eqx.is_inexact_array, pipe)` patched with
  `eqx.tree_at`), to fix arbitrary leaves.
- `constraints=[ColumnRank(...), ColumnCoupling(...)]` add column-ordering constraints
  ([models.md](models.md#column-constraints)).

## Saving

```python
import tempfile

out = save_fit_result(fit, spec, windows, tempfile.mkdtemp(), extra={"note": "synthetic"})
sorted(out)
```

`save_fit_result(result, spectrum, windows, out_dir, prefix="tahr", extra=None)` writes
`<prefix>.json` (convergence record and the `physical_summary` table) and
`<prefix>_model.npz` (data, model and fit mask). [outputs.md](outputs.md) lists every key.

## Plots

```python
from tahr import plot_ion_panels, quicklook

fig = quicklook(fit.pipeline, spec, windows)                 # one panel per line
fig2 = plot_ion_panels(fit.pipeline, spec, windows, show_components=True)
```

`quicklook` is the minimal check: data, model and shaded window pixels per transition.
`plot_ion_panels` is the full figure: every (line, redshift) panel, the lines of the main
absorbers (`main_absorber_indices`) on top and all other absorbers in a separate section,
optional per-component curves (`show_components=True`), posterior model draws
(`model_draws=`, an array of model fluxes on the spectrum grid), grey shading of the pixels
the likelihood does not see, and for raw flux a division by the continuum model. Both accept `save_path`.
