# Design notes

How tahr is built and why. This is for contributors and for anyone who needs to know what
the code does beyond the user documentation.

## Architecture

```text
build_voigt_absorber(...)  ──► VoigtAbsorber ─┐
mosaic_from_windows(...)   ──► ContinuumMosaic ├──► AbsorptionPipeline(absorbers, continuum, lsf, wave_offsets)
build_instrument_lsf(...)  ──► InstrumentLSF  ─┘             │
                                                               ├──► least_squares_fit ──► FitResult ──► physical_summary
                                                               ├──► mcmc_fit ──────────► MCMCResult
                                                               ├──► nested_fit ────────► NestedResult
                                                               └──► mcmc.profile ───────► profile likelihoods
MCMCResult ──► cloudy.from_tahr_mcmc ──► SystemObs ──► CloudModel(GridInterpolator(IonGrid)) ──► fit_cloudy ──► CloudyResult
```

Every model component is an `equinox.Module`. Free parameters are raw (unconstrained)
array leaves; bijectors map them into their bounds inside the forward pass. Everything else
is a static field holding tuples of plain Python numbers, so modules hash, compare and
trace cleanly (equinox warns about NumPy arrays in static fields). Data and windows never
live inside the model.

## Module map

| Module | Role |
|---|---|
| `_constants`, `_units` | CGS constants as plain floats; stripping astropy quantities at construction |
| `bijectors` | `bounded`, `log_bounded`, `monotone_increasing` and inverses |
| `atomic` | `LineCatalog`, `CATALOG`: canonical names, aliases, atomic data |
| `broadening` | the five broadening modes and the `(b_ref, f_turb)` conversions |
| `absorber` | `VoigtAbsorber`; the only module that calls the Faddeeva routines |
| `continuum` | `ContinuumPiece`, `ContinuumMosaic`, mosaic builders |
| `windows` | `LineWindow`, `LineWindowSet`, `Exclude` |
| `lsf` | kernel loading, chunking, `InstrumentLSF`, the builders |
| `pipeline`, `joint`, `waveoffset` | forward models |
| `_params` | `walk_param_specs`: the single enumeration of free parameters |
| `restricted` | evaluation of the model at the likelihood pixels only |
| `linear_marginal` | the affine continuum decomposition and its exact marginal |
| `constraints` | `ColumnRank`, `ColumnCoupling` for the LM fit |
| `fit` | Levenberg-Marquardt, covariance, `physical_summary` |
| `mcmc/` | registry, priors, ordering, problem construction, emcee driver, controller, backends, nested sampling, profile likelihood |
| `fastlike/` | a NumPy implementation of the log-posterior for the process pool |
| `plotting`, `quicklook`, `io` | figures and saved outputs |
| `cloudy/` | grid specification, runner, parsing, assembly, interpolation, observations, model, inference, figures |
| `config` | site settings (standard library only) |

## The Voigt profile

`H(a, u)` is the real part of the Faddeeva function (`tahr/_faddeeva.py`, vendored from ExoJAX): the Algorithm 916 routine
in the core (`|z|² < 112`) and its asymptotic expansion outside. The core routine alone
drops the Lorentzian wings to zero beyond `u ~ 50`, which would remove the damping wings of
high-column lines; the asymptotic branch is accurate to about 1e-6. Both branches are
evaluated under `jnp.where`, and neither produces NaN, so gradients stay finite. The
NumPy twin uses an equivalent numba kernel or `scipy.special.wofz`.

## Continuum spline

Each piece is a natural (or clamped) cubic spline solved directly as the tridiagonal
second-derivative system with `jnp.linalg.solve`. The matrix is symmetric positive definite
for strictly increasing knots, which `monotone_increasing` guarantees, so gradients are
stable. `interpax.CubicSpline` was avoided because its linear solve returned NaN gradients
at some LM iterates.

The mosaic is evaluated as `(1 − Σ_p 1_p) + Σ_p s_p 1_p` (baseline and spline values
accumulated separately), never as `1 + Σ (s_p − 1)`: for raw flux densities of order
1e-15, forming a deviation about 1 would quantise the continuum to the spacing of doubles
near 1. The same decomposition, `c0 + B c`, is the affine form the continuum
marginalisation uses, so the direct and marginalised models agree exactly.

## Line-spread functions

Kernels are resampled to integer offsets on the data's pixels (stretched for STIS and FUSE,
whose tables are not on the data grid), normalised, and padded **symmetrically** to a
common odd length. `jax.scipy.signal.convolve(mode="same")` assumes the kernel is centred
at index `len // 2`; asymmetric padding shifts the convolved flux by whole pixels, a bug
that once biased column-density ratios by orders of magnitude.

`InstrumentLSF.__call__` scans over chunks with a static slice length (`max_chunk_len`).
`lax.dynamic_slice` clamps an out-of-range start, which would silently convolve the wrong
pixels for a chunk near the end of the grid, so the working array is padded by the overrun
first. The chunk tail beyond its last pixel is filled with 1 (`pad_mode="constant"`, right
for normalised flux) or with the last in-chunk value (`"edge"`, for raw flux).

## Evaluating where the likelihood reads

`AbsorptionPipeline._call_chunked` evaluates optical depth and continuum only at LSF-chunk
pixels; other pixels are set to 1 and carry zero weight. `tahr.restricted.RestrictedPlan`
goes further: optical depth only at pixels within a kernel half-width of a likelihood pixel,
one `"valid"` convolution per run of nearby likelihood pixels, and each marginal
design-matrix column from its own piece's pixels. For sorted, disjoint chunks this reduces
exactly to what the chunk scan computes at the likelihood pixels; the tests compare the
two. A plan's `fingerprint()` hashes everything it bakes into a traced program, which keys
the LM compile cache.

## The Levenberg-Marquardt loop

`optimistix.least_squares` stops only on its per-element parameter-and-residual step test.
With bijector-bounded parameters that test rarely fires: near a bound the bijector's
derivative goes to zero and a finite raw step is an infinitesimal physical one. tahr
therefore drives `optimistix.LevenbergMarquardt` steps in its own `jax.lax.while_loop` and
adds the two other MINPACK criteria, `ftol` (relative cost change) and `gtol` (gradient
max-norm). Details that matter:

- The solver state contains a Jaxpr-backed linear operator that cannot be a loop carry, so
  the state is split with `eqx.partition(state, eqx.is_array)` and recombined in the body.
- On a rejected step the solver keeps the previous residual, so `ftol` would fire on a zero
  change. `ftol` and `gtol` are gated on the accepted-step counter, and the reference loss
  is updated only on accepted steps.
- The gradient `Jᵀr` comes from the Jacobian operator the step already built.
- With x64 enabled, comparisons promote counters to int64; carries are cast to int32.
- The Jacobian is formed directly through a `custom_jvp`, by the chain rule through the
  optical depth one absorber at a time, instead of carrying the model's whole linearisation.

The covariance is `pinv(JᵀJ)` in raw space. With `marginalize_continuum=True` (variable
projection) the coefficients are re-solved at every iteration and written back at the end.

## The flat parameter order

`walk_param_specs` is the only enumeration of free parameters: per absorber the columns, the
velocity and the broadening parameters, then per continuum piece the knot positions and
values, then the wave offsets. It must match equinox's leaf flattening of the trainable
pytree, because the LM covariance, the MCMC sample vector and the NumPy twin are all indexed
by it. Each component's `param_specs` method reproduces its own part of the order.

## The MCMC layer

- **Coordinates.** `x` is the sampling axis (log10 for N and T, linear otherwise); the
  sampler moves in `y` with `x = lo + (hi − lo) sigmoid(y)` and the log-Jacobian added.
  Constraints are smooth, so acceptance does not collapse near edges and the posterior stays
  differentiable.
- **Priors.** The axis is fixed by the model's bijector; the prior shape is separate. A
  linear prior on a log axis adds `ln 10 · x`; a log prior on a linear positive axis adds
  `−ln x`.
- **Ordering.** An ordered group maps unconstrained values to a strictly increasing sequence
  in a shared `[lo, hi]` with a triangular Jacobian (each value a sigmoid fraction of the way
  from the previous one to the upper bound). The same map implements `ColumnRank` in the LM
  fit and the ordering of continuum knot positions.
- **Continuum marginalisation.** Conditional on the nonlinear parameters, the model is affine
  in the coefficients, so under a Gaussian prior the marginal likelihood and the conditional
  posterior of the coefficients are closed-form (Cholesky of `MᵀWM + Σc⁻¹`).
- **Backends.** The NumPy twin is built by freezing the pipeline into plain arrays in flat
  order (frozen parameters become constants); its log-posterior is compared with the JAX one
  when the pool is built. No module of `tahr.fastlike` imports JAX (a test scans the
  sources), so forked workers never touch the JAX runtime.
- **Convergence.** Windowed sampling with burn-in `2τ` and an R-hat, ESS and `τ` gate;
  the controller reports honestly when the budget runs out.

## The Cloudy layer

No module of `tahr.cloudy` imports JAX (enforced by a test), and the grid tools (`spec`,
`runner`, `parse`, `assemble`, `grid`, `store`, `species`, `abundances`) do not import the
tahr core, so they run in plain processes. Inference reuses the MCMC layer's move set,
default walker count, convergence controller and diagnostics, and its box transform is the
NumPy twin of the one used for Voigt fits.

Grid inputs are rendered so that a grid produced by the predecessor code's runner can be
re-rendered and compared file by file (prefix formatting, axis construction, template line
order). Grid files store log columns floored at −30 for trimmed species, NaN for points not
computed, and the solar scale parsed from the runs. Interpolation is multilinear in log
space and never extrapolates: outside the box, and next to a NaN corner, the likelihood is
−∞.

Likelihood terms are per (component, ion): split-normal detections, soft limits, flat
ranges, a tabulated kernel density of the Voigt samples, or a Gaussian mixture over several
columns. The kernel density is the right likelihood because the Voigt fit's prior is flat in
log N: the posterior density at the predicted column is the likelihood up to a constant.

Abundance patterns are a protocol (`tahr.cloudy.patterns`), called at fixed points of the
model (after interpolation and before offsets, in the prior, and in the derived
quantities), so that patterns maintained outside the package reproduce their results
exactly.

## Conventions and gotchas

- **Float64** is enabled at import and required.
- **Static fields are tuples.** Never put NumPy arrays (or astropy quantities) into static
  fields or into anything traced; strip units at construction.
- **Zero-σ pixels** get weight 0 (`mask / where(σ > 0, σ, ∞)`), not a floored σ, in both
  the LM residual and the MCMC likelihood. `Spectrum.mask` is not applied by the fitters.
- **Windows before LSFs.** The LSF builders read the windows; a line outside every window is
  not convolved.
- **Cubic-spline knots act globally.** A piece whose domain extends far beyond the pixels
  that constrain it can drive its outer knots to their bounds.
- **Names are canonical.** Lookups accept aliases, but stored names, results and tests use
  the canonical names. Rest wavelengths come from the catalog, never from a name.
- **Label switching.** The LM residual is invariant under relabelling components; the MCMC
  orders them by default. A component index in an LM result and in an MCMC result need not
  refer to the same component unless the ordering is the same.
