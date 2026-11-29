# Installation

tahr is a pure-Python package on top of JAX. It needs Python 3.10 or newer and runs on a
CPU; no GPU is needed or assumed.

```bash
git clone https://github.com/mishra-n/tahr.git
cd tahr
pip install -e ".[mcmc]"
```

The core install (`pip install -e .`) gives the forward model, the line catalog, the LSFs
and the Levenberg-Marquardt fitter. Everything else is an optional extra:

| Extra | Adds | Needed for |
|---|---|---|
| `mcmc` | emcee, arviz, corner | `mcmc_fit`, convergence diagnostics, corner plots |
| `nested` | nautilus-sampler, dynesty | `nested_fit` (evidence) |
| `fast` | numba, psutil, threadpoolctl | the numba Voigt kernel and worker thread pinning of the process-pool MCMC backend |
| `cloudy` | emcee, arviz, corner, pyyaml, scikit-learn, mendeleev, roman | `tahr.cloudy`: grids, Gaussian-mixture observations, ionization inference |
| `notebooks` | jupyterlab, nbconvert, ipykernel | running the tutorials |
| `all` | `mcmc`, `nested`, `fast`, `cloudy` | everything except notebooks and dev tools |
| `dev` | `all`, `notebooks`, pytest, pytest-cov, ruff, black, isort | development |

Combine extras as usual, e.g. `pip install -e ".[all,notebooks]"`.

## What happens at import

`import tahr` switches JAX to double precision (`jax_enable_x64`). This is not optional:
the Voigt evaluation near saturated cores and the Levenberg-Marquardt convergence tests
need float64. If you use JAX in the same process for other work, it runs in float64 too.

If the environment variable `TAHR_CPU_DEVICES=N` is set before the first import, tahr
asks XLA for `N` host devices so the JAX MCMC backend can shard walkers with `pmap` (see
[performance.md](performance.md)). It has no effect once JAX has initialised.

## External programs and data

Nothing outside Python is needed to fit spectra. Two optional inputs live outside the
package and are configured as described in [configuration.md](configuration.md):

- **Cloudy** (with its data directory), only to compute new photoionization grids. Reading,
  interpolating and fitting existing grids needs no Cloudy install.
- **Instrument tables that are not bundled**: the STScI COS NUV model LSF, and
  per-setup FWHM tables for optical echelles (MIKE, HIRES, X-shooter). See
  [models.md](models.md#line-spread-functions).

## Checking the install

```bash
python -c "import tahr; print(tahr.__version__, tahr.CATALOG)"
pytest tahr/tests -q -x           # a few minutes on a laptop CPU
```

The first fit in a fresh process spends seconds to tens of seconds compiling; later fits
of the same structure reuse the compiled program ([performance.md](performance.md)).
