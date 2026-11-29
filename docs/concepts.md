# Concepts

This page explains how a tahr model is represented: what the parameters are, which space
each part of the code works in, and the units. The rest of the documentation assumes it.

## The model is a pure function

A fit is built from four kinds of object, all [equinox](https://docs.kidger.site/equinox/)
modules:

| Object | Built by | Holds |
|---|---|---|
| `VoigtAbsorber` | `build_voigt_absorber`, `build_absorber_components` | the transitions of one velocity component, its column densities (one per ion), its velocity and a `Broadening` module |
| `ContinuumMosaic` | `mosaic_from_windows`, `piece_from_spectrum` | one cubic-spline `ContinuumPiece` per line group |
| `InstrumentLSF` / `IdentityLSF` | `build_instrument_lsf`, `build_gaussian_lsf`, ... | convolution kernels per pixel chunk (no free parameters) |
| `WaveOffset` | `build_wave_offset` | an optional fitted wavelength-scale shift over a wavelength range |

`AbsorptionPipeline(absorbers, continuum, lsf, wave_offsets=())` combines them, and calling
it returns the model flux:

```text
λ_τ   = λ · Π_j (1 + dv_j/c)        wave offsets (1 outside their ranges)
τ(λ)  = Σ_i absorber_i.tau(λ_τ)
f(λ)  = LSF( exp(-τ(λ)) · continuum(λ) )
```

with the optical depth of each transition

```text
τ = N · (π e² / m_e c) · f / (√π · Δν_D) · H(a, u),
Δν_D = b ν₀ / c,   a = Γ / (4π Δν_D),   u = (ν - ν₀) / Δν_D
```

evaluated in the rest frame of the component, `λ_rest = λ / ((1 + z)(1 + v/c))`.
The Voigt-Hjerting function uses the ExoJAX Faddeeva routines (vendored in `tahr/_faddeeva.py`), switching to their
asymptotic form far from the core so that damping wings of high-column lines are kept.

The pipeline has no hidden state: the same parameters always give the same flux, and the
whole forward model can be differentiated (`jax.jacfwd`) and compiled (`jax.jit`). Data
(`Spectrum`) and fit windows (`LineWindowSet`) are kept outside it and passed to the
fitters.

## Parameters live in a pytree

Each module stores its free parameters as JAX array leaves and everything else
(transition wavelengths, f-values, bounds, redshift, kernels) as static fields. The static
fields are tuples of plain Python numbers, never NumPy arrays, so the modules hash and
trace cleanly. Modules are immutable: to change a value, build a new object or use
`equinox.tree_at`.

```python
import equinox as eqx
import jax.numpy as jnp
from tahr import AbsorptionPipeline, IdentityLSF, build_voigt_absorber

absorber = build_voigt_absorber(
    ["HI_1215"], 0.1, {"kind": "thermal", "T_initial": 2e4, "b_other_initial": 10.0},
    N_initial={"HI": 1e14}, v_initial=0.0)
pipe = AbsorptionPipeline(absorbers=(absorber,), continuum=None, lsf=IdentityLSF())

# the trainable leaves, and a copy with a different raw velocity
params, static = eqx.partition(pipe, eqx.is_inexact_array)
moved = eqx.tree_at(lambda p: p.absorbers[0].v_raw, pipe, jnp.asarray(0.01))
```

## Raw and physical values

Every free parameter has hard bounds, set when the model is built (`bounds=` in
`build_voigt_absorber`, `coef_bounds` on a continuum piece, `dv_bounds` on an offset). The
leaf stores an unconstrained **raw** value, and a bijector maps it into the box:

| Bijector | Map | Used for |
|---|---|---|
| `bounded(raw, lo, hi)` | `lo + (hi - lo) · sigmoid(raw)` | `v`, `b`, `f_turb`, continuum knot values, wave offsets |
| `log_bounded(raw, lo, hi)` | `exp(log lo + (log hi - log lo) · sigmoid(raw))` | column densities `N`, temperatures `T` |
| `monotone_increasing(raws, lo, hi)` | cumulative softplus, rescaled to `[lo, hi]` | continuum knot positions (always strictly increasing) |

The Levenberg-Marquardt fit works on the raw values, so a parameter can approach but never
cross its bound. `physical_summary` maps the result back through the bijector and turns the
raw covariance into physical 1σ values with the bijector's derivative. Near a bound that
derivative goes to zero, and the quoted σ shrinks with it: an LM σ for a parameter sitting
at its bound is meaningless, not small.

The MCMC layer samples a different coordinate: log10 for `N` and `T`, linear for everything
else, inside the same bounds (see [sampling.md](sampling.md)). The bounds you set at
construction are therefore also the default prior support of every MCMC run started from
that model.

## Parameter names and order

All fitters enumerate free parameters in one fixed order, which is also the order of the
LM covariance matrix and of the MCMC sample vector:

1. for each absorber `i`, in pipeline order: `absorber_{i}_N_{ion}` for each ion (in order
   of first appearance in the line list), then `absorber_{i}_v`, then the broadening
   parameters;
2. for each continuum piece `p`: its knot positions `continuum_{p}_loc{k}`, then its knot
   values `continuum_{p}_coef{k}`;
3. the wave offsets, under the names you gave them (they must end in `_dv`).

The broadening parameter names depend on the mode:

| `broadening_spec["kind"]` | Parameters |
|---|---|
| `"thermal"` | `absorber_{i}_T`, `absorber_{i}_b_other` |
| `"grouped_thermal"` | `absorber_{i}_T_group{k}` per group, `absorber_{i}_b_other` |
| `"turb_frac"` | `absorber_{i}_b_ref`, `absorber_{i}_f_turb` |
| `"per_ion_total"` | `absorber_{i}_b_{ion}` per ion |
| `"frozen"` | none |

Parameters frozen with `freeze=("v", "N", "T", "b")` at construction drop out of the list.

## Units

| Quantity | Unit | Notes |
|---|---|---|
| wavelength | Å, vacuum | observed frame. Convert air wavelengths of ground-based data with `air_to_vacuum` |
| column density | cm⁻² | `N_initial` and the `"N_<ion>"` bounds are **linear** (`1e14`, not `14`). Inside the model the column is log-bounded; MCMC samples and summaries report log10 N |
| velocity `v` | km/s | offset from the absorber redshift `z`, which is fixed and never fitted |
| Doppler `b`, `b_other`, `b_ref` | km/s | |
| temperature `T` | K | log-bounded, reported as log10 T by the MCMC layer |
| flux | as given | continuum-normalised, or raw with a continuum model scaled to the data (`mosaic_from_windows(scale="local")`) |

Astropy quantities are accepted where the model is built (`v_initial=10 * u.km / u.s`,
bounds) and stripped to plain floats there. Nothing inside a compiled function carries
units.

## Wavelengths are data

Absorbers and continua are functions of wavelength, so a pipeline without an instrument LSF
can be evaluated on any grid, for example an oversampled one for plotting. An
`InstrumentLSF` is different: it stores pixel indices and kernels in pixels of the
wavelength grid it was built on. Evaluate a pipeline that carries one only on that grid;
for any other grid swap the LSF out:

```python
import numpy as np
from tahr import IdentityLSF

fine = np.linspace(1335.0, 1340.0, 5000)
intrinsic = eqx.tree_at(lambda p: p.lsf, pipe, IdentityLSF())(jnp.asarray(fine))
```

The redshift of each absorber is likewise a fixed property of the model, not a parameter.
Velocity structure is described by `v`, and a component far from `z` is better given its own
redshift.

## Double precision

`import tahr` enables float64 in JAX. Keep inputs in float64 as well; `Spectrum` converts
its arrays.
