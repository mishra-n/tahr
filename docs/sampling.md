# Posterior sampling

`mcmc_fit` samples the posterior of a pipeline with emcee. `nested_fit` computes the
evidence with nested sampling, and `tahr.mcmc.profile` gives profile likelihoods. All three
use the same parameterisation, priors and ordering.

The examples continue the single-line fit of [fitting.md](fitting.md):

```python
import numpy as np
import jax.numpy as jnp
from tahr import (AbsorptionPipeline, LineWindowSet, Spectrum, build_gaussian_lsf,
                  build_voigt_absorber, least_squares_fit, mosaic_from_windows)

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
                          continuum=mosaic_from_windows(spec, windows, n_interior_knots=2), lsf=lsf)
fit = least_squares_fit(pipe, spec, windows, marginalize_continuum=True)
```

## Running a chain

```python
from tahr import ConvergenceConfig, ParamPrior, PriorSpec, mcmc_fit, physical_samples_summary

result = mcmc_fit(
    fit.pipeline, spec, windows,
    priors=PriorSpec(by_kind={"v": ParamPrior(bounds=(-80.0, 80.0))}),
    marginalize_continuum=True,
    n_walkers=32, n_steps=1500, burn=500, seed=0, progress=False,
)
for name, s in physical_samples_summary(result).items():
    axis = "log10" if s["is_log"] else "linear"
    print(f"{name:20s} q16={s['q16']:8.3f} median={s['median']:8.3f} q84={s['q84']:8.3f} ({axis})")
print(result.diagnostics["max_rhat"], result.diagnostics["min_ess_bulk"])
```

Start from a converged LM fit: by default walkers start around the input pipeline's values
(`init_from_pipeline=True`, scattered by `init_jitter=0.3` in the sampler's unbounded
coordinates). The sampler moves through emcee's differential-evolution and stretch moves
(`moves="de"`, 80% `DEMove` + 20% `StretchMove`; `"stretch"` restores emcee's default). emcee's
`DESnookerMove` is not used: in releases up to 3.1.6 it makes posteriors too narrow. `n_walkers` defaults to
`max(32, 2 n + 2)` for `n` sampled parameters.

### How the box is sampled

Each parameter is sampled on an axis, `x`: log10 for column densities and temperatures,
linear for everything else. Its prior support `[lo, hi]` defaults to the bounds the model
was built with. The sampler itself walks an unbounded coordinate `y` with
`x = lo + (hi − lo) · sigmoid(y)` and adds the log-Jacobian, so no walker ever hits a wall
and the prior in `x` is exactly the one requested.

## Priors

`PriorSpec` sets the prior per parameter. Each selected parameter gets a
`ParamPrior(scale=None, bounds=None)`:

- `scale="log"` (or `"jeffreys"`): flat in log10 of the value, `p(x) ∝ 1/x`. The default
  for `N` and `T`.
- `scale="linear"`: flat in the value. The default for `v`, `b`, `f_turb`, continuum
  parameters and wave offsets.
- `bounds=(lo, hi)`: a narrower support, in physical units (cm⁻², K, km/s). It is clipped to
  the model's own bounds, so widening a box means rebuilding the model with wider
  `bounds=`.

Selectors, from lowest to highest precedence:

```python
priors = PriorSpec(
    by_kind={"v": ParamPrior(bounds=(-100.0, 100.0))},          # N, v, T, b, fturb, coef, loc, dv
    by_component={1: {"b": ParamPrior(bounds=(5.0, 60.0))}},    # absorber index -> kind -> prior
    by_name={"absorber_0_N_HI": ParamPrior(scale="linear")},    # exact parameter name
)
```

The resolved priors are recorded as text in `result.diagnostics["prior_spec"]`, for example
`"Jeffreys/LogUniform(1e+11, 1e+17)"` or `"Uniform(-100, 100)"`. Read it back before
interpreting a posterior.

A log prior on a column density puts equal mass in every decade between the box edges.
When the data do not bound the column from below, the posterior follows that prior down to
the floor, and any percentile of it depends on where the floor was put. That is why
non-detections are sampled with a linear prior ([limits.md](limits.md)).

For `turb_frac` absorbers, `PriorSpec(broadening=BroadeningPrior(T=ParamPrior(bounds=...),
b_NT=ParamPrior(bounds=...)))` (or a dict keyed by absorber index) states the prior on the
derived `(T, b_NT)` while sampling stays in `(b_ref, f_turb)`. The change-of-variables
Jacobian is applied exactly, and the prior is zero outside the stated rectangle.

## Ordering and label switching

Components with the same line list are exchangeable: swapping two of them leaves the
likelihood unchanged, and an unordered chain visits both labellings. `ordering="auto"`
(default) applies a `VelocityOrder` to every group of two or more absorbers that share
redshift and velocity bounds, so `v_0 < v_1 < ...` within the group. Give an explicit list
to replace it:

```python
from tahr import ColumnOrder, VelocityOrder

ordering = [VelocityOrder([0, 1]), ColumnOrder("HI", [2, 3], direction="increasing")]
```

`GenericOrder(param_names)` orders any set of same-unit parameters, and `ordering=None`
samples unordered. Ordering is a smooth invertible transform of the sampled coordinates
with its Jacobian, not a rejection, so acceptance does not drop. Members of a group share
one `[lo, hi]` (the envelope of their boxes); give ordered components the same bounds.

## Convergence

A fixed `n_steps` with `burn` runs exactly that long. `n_steps="auto"` instead runs the
windowed convergence controller: sample in windows of `window` steps, estimate the
autocorrelation time τ, discard `2τ` as burn-in, and stop when

```text
max R-hat ≤ rhat_target   and   min bulk ESS ≥ ess_target   and   chain length > tau_factor · τ
```

or when `max_steps` (or `max_wall_s`) runs out, in which case the run reports
`converged=False`.

```python
cfg = ConvergenceConfig(window=500, rhat_target=1.01, ess_target=400, tau_factor=50,
                        max_steps=20_000)
auto = mcmc_fit(fit.pipeline, spec, windows, marginalize_continuum=True,
                n_steps="auto", convergence=cfg, progress=False)
report = auto.diagnostics["controller"]
print(report["converged"], report["stop_reason"], report["true_steps"])
```

The τ criterion matters: walkers of one ensemble are correlated, so R-hat between walkers
alone overstates convergence. `rhat_params` restricts the R-hat gate to named parameters
(for example the columns, leaving the continuum knot positions out); the excluded
parameters' worst R-hat is still reported. `thin_by` is chosen automatically to keep the
stored chain under `memory_budget_gb`. The full record, window by window, is in
`diagnostics["controller"]["history"]`.

## Continuum marginalisation

With `marginalize_continuum=True` the continuum knot values are integrated out of the
likelihood analytically under the Gaussian `continuum_prior` (a `ContinuumPrior`), so they
leave the sampled space: for many-piece fits that is most of the parameters. The knot
positions are still sampled (`sample_continuum_loc=True`) on the wavelength axis, each
piece's knots as an ordered group over its domain; `False` holds them at the input values.
`continuum_draws` (200) exact draws from the conditional posterior of the coefficients are
attached as `result.continuum_samples`.

## Backends

`backend` chooses how the batch of walker log-posteriors is evaluated each step:

| `backend` | Evaluates | Use |
|---|---|---|
| `"jax"` | `jit(vmap(log_posterior))` in one process | small ensembles; any model |
| `"pool"` | a process pool of single-threaded NumPy copies of the log-posterior (`tahr.fastlike`), `n_processes` workers (default: all cores) | large ensembles on many cores |
| `"threads"` | the same log-posterior compiled with numba, on `n_processes` threads of one process | opt-in; faster than the pool, see below |
| `"auto"` (default) | `"pool"` when `n_walkers >= 96` and the model is supported, else `"jax"` with a warning naming the reason | |

The NumPy twin is checked against the JAX log-posterior when the pool is built and refuses
models it does not represent. The pool starts workers with `fork` and falls back to
`spawn` if fork fails; with `spawn`, scripts need the usual `if __name__ == "__main__":`
guard. See [performance.md](performance.md).

`backend="threads"` evaluates the formulas of the NumPy twin, to rounding, with one exception:
it uses its own Voigt function, which follows the exact function to better than 1e-12
relative (the pool's is good to about 1e-6). It repeats a random sample of its evaluations with
the twin (and the exact Voigt function) in a separate process while the chain runs, and raises
`LikelihoodMismatch` if they ever differ by more than rounding allows, also at the starting point.
`diagnostics["likelihood_check"]` holds how many evaluations were compared and the largest
difference; its `passed` is None, not True, if nothing was compared or a difference was never settled. Models it does not cover (sampled continuum coefficients, no instrument LSF) go to
the pool with a warning, and `diagnostics["threads_refused"]` says why.

On long chains the convergence check itself takes time, because it looks at the whole chain
after every window. `ConvergenceConfig(check_spacing=20)` skips a check until the sampling time
since the last one is 20 times what that check cost. The stopping rule does not change, so a run
can stop a little later, never earlier. `check_spacing=0` looks after every window but computes
only the R-hat and bulk ESS the rule uses, so a run stops exactly where it would with `None`.
Replayed on 55 saved chains, looking less often saved about 1% of the time and made some
runs stop later. `checkpoint_every_s` sets the time between checkpoints.

## Checkpoints and resuming

With `n_steps="auto"`, `checkpoint_fn` is called after every window:

```python
def checkpoint(samples_physical, samples_raw, final_y, param_names, entry):
    # samples_physical: {name: (n_walkers, n_post)} on the sampling axis
    # final_y: (n_walkers, n_params) ensemble state; entry: this window's history record
    np.save("ensemble_state.npy", final_y)
```

A failing checkpoint is reported and never stops the run, so a long chain can be killed
and lose at most one window. To continue a chain, pass its last state back:

```python
more = mcmc_fit(fit.pipeline, spec, windows, marginalize_continuum=True,
                n_steps=500, burn=0, progress=False,
                init_y=result.final_y, init_y_names=result.free_param_names)
```

`init_y_names` guards against restarting from a different model: if the names or their
order differ, `mcmc_fit` refuses. With `n_steps="auto"`, `convergence_prefix` (the earlier
segments' post-burn samples, `{name: (n_walkers, n_stored)}`) makes the controller judge
the merged chain and stop as soon as the whole chain is converged.

## The result

`MCMCResult` fields:

| Field | Content |
|---|---|
| `samples_physical` | `{name: (n_walkers, n_post)}` on the sampling axis: log10 for N and T, linear otherwise |
| `samples_raw`, `samples_raw_named` | the same samples in the model's raw coordinates |
| `free_param_names`, `free_param_bounds`, `free_param_uses_log` | names, physical prior bounds, axis |
| `diagnostics` | `r_hat`, `ess_bulk`, `ess_tail` per parameter, `max_rhat`, `min_ess_bulk`, `accept_prob`, `prior_spec`, `ordering_notes`, `backend`, and `controller` for `n_steps="auto"` |
| `n_walkers`, `n_steps`, `burn`, `n_eval`, `wall_s` | run record |
| `continuum_samples` | conditional draws of the marginalised continuum coefficients |
| `final_y` | last ensemble state, for `init_y` |
| `init_pipeline` | the pipeline the run started from |

`physical_samples_summary(result)` gives `median`, `q16`, `q84`, `mean`, `std` and `is_log`
per parameter. `plot_corner(result)` and `plot_mcmc_diagnostics(result)` (R-hat, ESS,
traces) draw the standard figures, and `save_mcmc_result` writes everything to disk
([outputs.md](outputs.md)).

A quantile summary is a description of the samples, not a measurement. Before reporting a
number, check that the data and not the prior set it ([limits.md](limits.md)).

## Evidence with nested sampling

```python
from tahr import nested_fit

ev = nested_fit(fit.pipeline, spec, windows, nlive=200, cross_check=False, seed=0)
print(round(ev.logz, 2), ev.n_sampled, ev.notes)
```

`nested_fit` runs nautilus on the same sampling geometry as `mcmc_fit` (a uniform box on
the sampling axis, ordering by order statistics, the continuum marginalised by default
when present), and with `cross_check=True` repeats with dynesty and warns when the two
disagree by more than 1 nat. Use it to compare models, for example one versus two
components, through `logz` differences. Caveats:

- It is reliable at low dimension. Above 20 sampled parameters it warns, and recovery
  degrades; marginalise the continuum and split problems into regions.
- It supports only the default prior scales (log for N and T) and no
  `PriorSpec(broadening=...)`; it refuses rather than sample a different prior.
- Ordering by sorting inflates the prior mass of an ordered group of `k` members by `k!`.
  `logz_ordering_correction` records `Σ log k!`; subtract it when comparing models with
  different group sizes.

`maxcall` caps the likelihood calls of both samplers.

## Profile likelihood

A marginal posterior projects out the nuisance parameters, including the prior volume they
occupy. When a value of the parameter of interest is reachable only in a thin sliver of
nuisance space (a high H I column that needs a small `b`), the marginal is suppressed there
by volume alone and reads as a constraint the data never imposed. The profile likelihood,
the best likelihood at each value of the parameter, is free of that effect.

```python
from tahr.mcmc import build_problem
from tahr.mcmc.profile import profile_exact

problem = build_problem(fit.pipeline, spec, windows, marginalize_continuum=True)
i = problem.param_names.index("absorber_0_N_HI")
grid = np.linspace(13.5, 14.1, 7)                       # log10 N
prof = profile_exact(problem, i, grid)
print(prof.bounds("68"), prof.n_failed())
```

`profile_exact(problem, index, grid)` fixes the parameter at each grid value and
re-optimises every other parameter, solving outward from the peak and from several starts.
`bounds(level)` returns where the profile falls `Δ ln L` = 0.5 (`"68"`), 1.92 (`"95"`) or
1.35 (`"95_upper"`, one-sided) below its maximum, and `±inf` on a side where it never does
within the grid, which means the data do not bound that side. `multistart_ok()` and the
per-point `status` flag optimisations that did not converge; `chain_floor=` (the best
chain draw per grid point) flags points that fall below what the chain already reached.

`profile_1d(values, loglik)` builds a profile from chain draws instead. It is cheap but
biased low, and at more than a few nuisance dimensions it fails outright
(`ProfileResult.reliable()` says when). Use `profile_exact` for anything you report.
