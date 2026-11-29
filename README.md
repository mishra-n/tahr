<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/tahr_lockup_horizontal_dark_transparent.svg">
  <img alt="tahr" src="docs/tahr_lockup_horizontal_light_transparent.svg" width="420">
</picture>
</p>

# tahr

Differentiable Voigt-profile fitting of quasar absorption lines, with MCMC sampling and Cloudy ionization modelling.

## Status

Status: pre-release (0.x). Interfaces can change between versions.

## What it does

- **Forward model in JAX.** Voigt absorbers, a spline continuum and the instrumental
  line-spread function form one pure, differentiable, compiled function of a parameter
  pytree, in double precision.
- **Multi-ion, multi-component absorbers.** The transitions of a component share its
  kinematics; broadening is thermal plus non-thermal (one temperature, one per ion group,
  or the `(b_ref, f_turb)` parameterisation) or a free `b` per ion.
- **Continuum mosaics.** Cubic-spline pieces around each line group, fitted jointly with
  the lines, for normalised or raw flux.
- **Line-spread functions.** Bundled HST/COS FUV G130M and G160M kernels for lifetime
  positions 1-4, HST/STIS E230M and G230M, and FUSE; Gaussian LSFs, and table-driven LSFs
  for optical echelles (MIKE, HIRES, X-shooter) and COS NUV from tables you supply.
- **Levenberg-Marquardt fitting** with MINPACK-style convergence tests. The continuum
  coefficients enter the model linearly and are handled exactly: solved for at every step
  of the fit (variable projection) and integrated out of the posterior.
- **Posterior sampling with emcee**: smooth bounds, per-parameter priors, ordering against
  label switching, a convergence controller (R-hat, ESS, autocorrelation time),
  checkpoints and resumable chains, and a multi-process backend for large ensembles.
- **Nested sampling** (nautilus, with a dynesty cross-check) for evidence and
  component-count comparisons.
- **Limits and profiles**: upper limits from the fit itself under a linear column-density
  prior, and exact profile likelihoods.
- **Cloudy tools**: grid specification, a resumable runner, assembly into an interpolable
  ion grid, and MCMC inference of metallicity, density and abundance pattern from the
  Voigt posteriors.

## Installation

```bash
git clone https://github.com/mishra-n/tahr.git
cd tahr
pip install -e ".[mcmc]"
```

| Extra | Adds |
|---|---|
| `mcmc` | emcee, arviz, corner: posterior sampling and its plots |
| `nested` | nautilus-sampler, dynesty: evidence |
| `fast` | numba, psutil, threadpoolctl: faster multi-process sampling |
| `cloudy` | photoionization grids and inference |
| `notebooks` | jupyterlab, nbconvert, ipykernel: the tutorials |
| `all` | `mcmc`, `nested`, `fast` and `cloudy` |
| `dev` | everything, plus pytest, ruff, black, isort |

tahr needs Python 3.10 or newer. A CPU is all it needs. `import tahr` switches JAX to
float64, which the Voigt evaluation and the fitter require. Details:
[docs/installation.md](docs/installation.md).

## Quickstart

Fit one synthetic H I Lyα line observed at a resolution of 18 km/s:

```python
import numpy as np
import jax.numpy as jnp
from tahr import (AbsorptionPipeline, LineWindowSet, Spectrum, build_gaussian_lsf, build_voigt_absorber,
                  least_squares_fit, mosaic_from_windows, physical_summary, quicklook)

z, wave = 0.1, np.arange(1330.0, 1344.0, 0.01)                     # redshift; observed wavelengths in Å
windows = LineWindowSet.uniform(tempnames=["HI_1215"], z=z, vmin=-400.0, vmax=400.0)
lsf = build_gaussian_lsf(wave, windows, fwhm_kms=18.0)

def absorber(N, b, v):                                              # N in cm^-2, b and v in km/s
    return build_voigt_absorber(["HI_1215"], z, {"kind": "per_ion_total", "b_initial": {"HI": b}},
                                N_initial={"HI": N}, v_initial=v,
                                bounds={"N_HI": (1e11, 1e17), "v": (-150.0, 150.0), "b_HI": (2.0, 100.0)})

truth = AbsorptionPipeline(absorbers=(absorber(10**13.8, 25.0, -20.0),), continuum=None, lsf=lsf)
sigma = np.full(wave.size, 0.03)
flux = np.asarray(truth(jnp.asarray(wave))) + np.random.default_rng(1).normal(0.0, sigma)
spec = Spectrum.from_arrays(wave, flux, sigma)

model = AbsorptionPipeline(absorbers=(absorber(1e13, 15.0, 0.0),),
                           continuum=mosaic_from_windows(spec, windows, n_interior_knots=2), lsf=lsf)
fit = least_squares_fit(model, spec, windows)
s = physical_summary(fit)
print(fit.termination_reason, f"log N = {np.log10(s['absorber_0_N_HI']['value']):.2f}",
      f"b = {s['absorber_0_b_HI']['value']:.1f} km/s", f"v = {s['absorber_0_v']['value']:.1f} km/s")
quicklook(fit.pipeline, spec, windows, save_path="quickstart.png")
```

The fitted model is the starting point for posterior sampling with `mcmc_fit`; see the
tutorials.

## Tutorials

Executed notebooks in [tutorials/](tutorials/), each a few minutes on a laptop CPU:

1. [01_quickstart](tutorials/01_quickstart.ipynb): one synthetic line, the LM fit, reading the result.
2. [02_building_models](tutorials/02_building_models.ipynb): several ions and components, broadening modes, windows and masks, continuum, Gaussian and COS LSFs, constraints, saving.
3. [03_mcmc_and_priors](tutorials/03_mcmc_and_priors.ipynb): `mcmc_fit`, priors, ordering, convergence, marginalised continuum, and checking what the data constrain.
4. [04_limits](tutorials/04_limits.ipynb): non-detections as in-fit limits, why the prior matters, profile likelihood.
5. [05_real_cos_spectrum](tutorials/05_real_cos_spectrum.ipynb): an archival HST/COS G130M spectrum of 3C 273 from MAST, with the bundled LSF.
6. [06_cloudy_grids](tutorials/06_cloudy_grids.ipynb): grid specification, assembly, interpolation, without a Cloudy install.
7. [07_cloudy_inference](tutorials/07_cloudy_inference.ipynb): from a Voigt posterior to metallicity and density.

## Documentation

- [Installation](docs/installation.md)
- [Concepts](docs/concepts.md): parameters, raw and physical values, units
- [Line catalog](docs/line_catalog.md): transition names and aliases
- [Building models](docs/models.md): absorbers, broadening, windows, continuum, LSFs, joint fits
- [Least-squares fitting](docs/fitting.md)
- [Posterior sampling](docs/sampling.md): priors, ordering, convergence, backends, nested sampling, profiles
- [Limits](docs/limits.md): non-detections, and telling a measurement from a limit
- [Cloudy](docs/cloudy.md): grids and ionization inference
- [Saved outputs](docs/outputs.md)
- [Configuration](docs/configuration.md)
- [Performance](docs/performance.md)
- [API reference](docs/api.md)
- [Design notes](docs/design.md)
- [Development](docs/development.md)

## Using it with Claude or other agents

The repository carries files that help an AI coding agent use tahr well:
[AGENTS.md](AGENTS.md) (repository map, commands and the conventions an agent must follow;
[CLAUDE.md](CLAUDE.md) imports it for Claude Code) and two skills in [skills/](skills/),
`tahr-voigt-fit` (fitting absorption lines) and `tahr-cloudy` (grids and ionization
inference). To make the skills available in every Claude Code session, copy or symlink
them into your skills directory:

```bash
mkdir -p ~/.claude/skills
ln -s "$PWD/skills/tahr-voigt-fit" "$PWD/skills/tahr-cloudy" ~/.claude/skills/
```

Everything in tahr works the same without an agent: the documentation, the tutorials and
the Python API are complete on their own.

## Citation

If you use tahr, please cite Mishra et al. (2024) and Mishra et al. (2026, in prep.):

- Mishra, N., Johnson, S. D., Rudie, G. C., et al. 2024, ApJ, 976, 149. "The Cosmic Ultraviolet Baryon Survey (CUBS). IX. The enriched circumgalactic and intergalactic medium around star-forming field dwarf galaxies traced by O VI absorption." [doi:10.3847/1538-4357/ad7b0a](https://doi.org/10.3847/1538-4357/ad7b0a), [arXiv:2408.11151](https://arxiv.org/abs/2408.11151)
- Mishra, N., et al. 2026, in prep.

tahr continues the VAPORS fitting code. Citation metadata is in [CITATION.cff](CITATION.cff).

## Related

tahr fits absorption lines in quasar spectra; [markhor](https://github.com/mishra-n/markhor) fits the galaxies around those sightlines.

## License

No license has been chosen yet, so all rights are reserved for now. Contact the author if you want to use or adapt the code.
