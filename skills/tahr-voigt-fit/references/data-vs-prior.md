# Is it the data or the prior?

Run this for every parameter and every derived quantity before it is quoted, tabulated,
plotted or passed to another inference (for example `tahr.cloudy`). The full discussion is
in `docs/limits.md`.

## Inputs

```python
import numpy as np

prior = result.diagnostics["prior_spec"]          # {"absorber_0_N_HI": "Jeffreys/LogUniform(1e+10, 1e+18)", ...}
for name, x in result.samples_physical.items():   # log10 for N and T, linear otherwise
    x = np.asarray(x).ravel()
    print(name, prior[name], np.percentile(x, [0.5, 2.3, 16, 50, 84, 97.7, 99.5]).round(3))
```

For a log prior the sampling axis is already the prior's flat axis; for a linear prior on a
column (`Uniform(...)`) the prior is flat in `10**x`, not in `x`.

## Classification

| Kind | Signature | Report as |
|---|---|---|
| measured | peaked well inside the box on its prior's flat axis; 0.5 and 99.5 percentiles away from both edges; does not move when an edge moves | median with 16th-84th percentiles (± allowed) |
| upper | mass piled at the lower edge (linear prior: half-Gaussian from 0; log prior: flat to the floor) | 95.45th percentile under a linear prior; a log-prior chain must be rerun with a linear prior first |
| lower | rises from a data-set floor and stays up to the upper edge (saturation) | a low percentile, with the upper edge stated |
| unconstrained | close to the prior over the whole box | not reported; report the constrained combination instead |
| prior-shaped | bounded but changes shape or width when the box changes, or sits on an arbitrary edge | widen the box and rerun; if it still follows the edge, report a limit |

An edge is physical when it cannot be crossed (`b_NT ≥ 0`, `0 ≤ f_turb ≤ 1`); it is
arbitrary when it was typed in for convenience (`N ≥ 1e10`, `T ≤ 1e6 K`, a grid edge in
Cloudy). Mass against a physical edge can be a real result; mass against an arbitrary edge
never is.

## Checks

1. Histogram each marginal over its full prior box with the prior drawn on the same axis.
2. For anything near an arbitrary edge: rebuild the model with that edge moved (the
   bounds of the model are the outer limit of the prior) and rerun; compare.
3. Profile likelihood (`tahr.mcmc.profile.profile_exact`) when a marginal limit could be
   volume-suppressed (hidden components, columns traded against `b`).
4. Derived quantities (total `b`, summed columns, `T` from `turb_frac`) get the same test on
   their own samples.

## Triggers

Asymmetric 16/84 intervals, a posterior spanning its box, samples piled at an edge, an LM
parameter at its bound, an interval tighter than the equivalent-width or apparent optical
depth estimate allows, a Gaussian-looking posterior identical to a Gaussian prior. Each is a
reason to run the checks, not to explain the number.

## What to give the user

A table with, per parameter: the prior (from `prior_spec`), the kind, and the value in the
form its kind allows. Plus convergence: `max_rhat`, `min_ess_bulk`, and the controller's
`converged` flag.
