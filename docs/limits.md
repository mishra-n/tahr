# Limits, and telling a measurement from a limit

A posterior quantile is always a number, whether or not the data constrain the parameter.
This page describes how tahr turns non-detections into upper limits inside the fit, and
how to decide, parameter by parameter, whether a posterior is a measurement, a limit or
just the prior. Doing this check before quoting any number is a core practice of the
package: an interval read off a posterior that the prior shaped is not a result.

## Non-detections as in-fit limits

Put the undetected ion in the same absorber as the detected ones, so it shares their
velocity and broadening, cover its transitions with windows, and sample its column with a
prior that is **flat in linear N**:

```python
import numpy as np
import jax.numpy as jnp
from tahr import (AbsorptionPipeline, LineWindowSet, ParamPrior, PriorSpec, Spectrum,
                  build_gaussian_lsf, build_voigt_absorber, least_squares_fit, mcmc_fit)

z = 0.1
wave = np.arange(1320.0, 1345.0, 0.01)
lines = ["HI_1215", "SiIII_1206"]
windows = LineWindowSet.uniform(tempnames=lines, z=z, vmin=-300.0, vmax=300.0)
lsf = build_gaussian_lsf(wave, windows, fwhm_kms=18.0)
bounds = {"N_HI": (1e11, 1e17), "N_SiIII": (1e8, 1e15), "v": (-100.0, 100.0),
          "T": (1e3, 1e6), "b_other": (0.0, 50.0)}

def absorber(N_HI, N_SiIII, v):
    return build_voigt_absorber(lines, z, {"kind": "thermal", "T_initial": 2e4, "b_other_initial": 12.0},
                                N_initial={"HI": N_HI, "SiIII": N_SiIII}, v_initial=v, bounds=bounds)

truth = AbsorptionPipeline(absorbers=(absorber(10**14.0, 1e8, 0.0),), continuum=None, lsf=lsf)
rng = np.random.default_rng(2)
sigma = np.full(wave.size, 0.04)
spec = Spectrum.from_arrays(wave, np.asarray(truth(jnp.asarray(wave))) + rng.normal(0.0, sigma), sigma)

fit = least_squares_fit(AbsorptionPipeline(absorbers=(absorber(1e13, 1e12, 10.0),), continuum=None, lsf=lsf),
                        spec, windows)
result = mcmc_fit(fit.pipeline, spec, windows,
                  priors=PriorSpec(by_name={"absorber_0_N_SiIII": ParamPrior(scale="linear")}),
                  n_walkers=32, n_steps=2000, burn=500, seed=0, progress=False)

N = 10.0 ** result.samples_physical["absorber_0_N_SiIII"].ravel()     # samples are log10 N
print(f"log N(Si III) < {np.log10(np.percentile(N, 95.45)):.2f}  (95.45th percentile, linear prior)")
print(result.diagnostics["prior_spec"]["absorber_0_N_SiIII"])
```

Why a linear prior: for a line that is not detected, the likelihood is close to a Gaussian
in `N` centred near zero (the line is optically thin there), with width
`σ_N = (Σ (∂F/∂N / σ)²)^(−1/2)`. A prior flat in `N ≥ 0` makes the posterior a
half-Gaussian, and its 95.45th percentile is `2 σ_N`: the one-sided 2σ limit, the in-fit
counterpart of a 2σ equivalent-width limit. It does not depend on where the lower box edge
is, as long as the edge sits well below the limit. The test suite checks this
(`tahr/tests/test_linear_N_limit.py`).

With the default log prior instead, the same likelihood is multiplied by `1/N`: the
posterior keeps equal mass per decade all the way down to the floor of the box, and every
percentile moves when the floor moves. A "limit" read off it measures the box.

The limit inherits the kinematics of the detected ions. If the undetected ion may sit in a
different phase (O VI next to low ions), give it its own absorber and a prior on its `b`,
and expect the limit to depend on that prior.

When the result is passed to the ionization layer, `tahr.cloudy.from_tahr_mcmc` recognises
a column sampled with a linear prior from its recorded prior (`Uniform(...)`) and enters it
as an upper limit at the 95.45th percentile ([cloudy.md](cloudy.md#observations)).

## Classifying a posterior

Look at each marginal against its prior box before writing anything down:

| Posterior shape | Classification | Report |
|---|---|---|
| Peaked well inside the box, falling off on both sides; moves by much less than its width when a box edge moves | measured | median with 16th/84th percentiles |
| Piles against the lower edge (linear prior: peaks at zero; log prior: flat down to the floor) | upper limit | a high percentile under a linear prior, e.g. 95.45th. Never a ± |
| Rises from a data-set lower bound and continues to the upper edge (saturated lines) | lower limit | a low percentile, with the upper box edge stated; never a ± |
| Fills the box, close in shape to the prior (for example `T` in a single-ion `thermal` fit) | unconstrained by the data | nothing for this parameter; report the combination the data do constrain (here the total `b`) |
| Bounded on both sides but its shape or width changes when the box changes | shaped by the prior | widen the box until it stops changing, or report it as a limit |

Practical checks:

- **Compare with the prior.** Histogram the samples on the sampling axis with the prior
  over the same box (flat in log10 for log priors, flat in linear value for linear
  priors). A posterior that looks like its prior is not informative.
- **Move the edge.** Rebuild the model with a wider box on the suspicious side and rerun.
  A measurement does not move; a limit read from a log prior moves with the floor; a
  posterior that follows the upper edge was set by it.
- **Treat symptoms as triggers.** Strongly asymmetric 16/84 intervals, a posterior that
  spans its box, samples piled against an edge, a σ that is suspiciously small for an LM
  parameter at its bound, or an interval tighter than an equivalent-width or apparent
  optical depth estimate allows: each one is a reason to run the checks above, not
  something to explain away and report anyway.
- **Report what is constrained.** In a single-ion fit the data fix the total `b`, not its
  thermal and turbulent parts; for a saturated line they fix a lower bound on N and,
  sometimes, an upper bound from the damping wings. Derived quantities computed from the
  samples (`b` from `T` and `b_other`, a total column over components) can be measured even
  when their inputs are not.

Note that a box edge that is physical (`b_other ≥ 0`, `0 ≤ f_turb ≤ 1`) is a real
constraint; an edge that was typed in for convenience (`N ≥ 10¹¹`, `T ≤ 10⁶ K`) is not, and
a posterior that depends on it is not a measurement.

## Profile likelihood for limits

The marginal posterior of a column can be suppressed at high values by nuisance-space
volume, not by the data: for example, a hidden H I component whose high-column solutions
require a narrow `b`. The exact profile likelihood removes that effect:

```python
from tahr.mcmc import build_problem
from tahr.mcmc.profile import profile_exact

problem = build_problem(fit.pipeline, spec, windows,
                        priors=PriorSpec(by_name={"absorber_0_N_SiIII": ParamPrior(scale="linear")}))
k = problem.param_names.index("absorber_0_N_SiIII")
prof = profile_exact(problem, k, np.linspace(9.0, 12.5, 15))
print(prof.bounds("95_upper"))        # (lower, upper) in log10 N; -inf below means unbounded below
```

A profile bound and a posterior percentile answer different questions (best fit at fixed
N versus posterior mass); when they disagree strongly, the prior volume is doing the
work and the profile is the safer statement.
