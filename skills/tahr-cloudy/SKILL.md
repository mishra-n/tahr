---
name: tahr-cloudy
description: Photoionization modelling with tahr.cloudy - specify, run and assemble Cloudy grids, interpolate them, and infer metallicity, density, neutral column and relative abundances of absorbers from tahr Voigt posteriors. Use whenever the user asks to build or run a Cloudy grid with tahr, to load or inspect an IonGrid, to turn tahr MCMC column densities into ionization-model constraints (log Z, n_H, log U, [X/Y], cloud size), to set up phases, ties or abundance patterns, or to check a Cloudy posterior against its grid edges.
---

# Cloudy grids and ionization inference with tahr

`tahr.cloudy` is NumPy only. Grids: `GridSpec` → `run_grid` (needs Cloudy) →
`assemble_grid` → `IonGrid` → `GridInterpolator`. Inference: `from_tahr_mcmc` →
`SystemObs` → `CloudModel([Phase(...)])` → `fit_cloudy` → `CloudyResult` →
`save_cloudy_result`. Documentation: `docs/cloudy.md`; examples: tutorials 06 and 07.

## Grids

1. Agree on the grid with the user: background (`CloudySpec(uvb="HM12" | "KS19" | ...)`),
   stopping criterion (`stop="neutral"` with a `logNHI` axis, or `"total"` with `logNH`),
   axis ranges and spacing, constant temperature or not. Grid edges become prior edges:
   make them wide enough that the posterior will not touch them.
2. `spec.to_yaml(...)`; check one input with `render_input(spec, point)`.
3. `verify_environment()`, then `run_grid(spec, out_dir, n_workers=...)` in the background
   (resumable; `check_grid` for progress). Cloudy location: `$CLOUDY_EXE`,
   `$CLOUDY_DATA_PATH` or the config file (`docs/configuration.md`).
4. `assemble_grid(spec, out_dir)`; read `grid.meta["report"]` for missing, failed and
   stopped-early points; `grid.save(.../grid.npz)`.
5. `leave_one_out_error(grid, axis)` to confirm the spacing is fine enough for the
   observational errors.

## Inference

1. Observations: `from_tahr_mcmc(run_dir, z=..., labels={i: "c0", ...})` on a directory
   written by `save_mcmc_result`. Columns sampled with a linear prior become upper limits
   at the 95.45th percentile; log-prior columns railed at their floor become upper limits;
   the rest enter as kernel densities (`joint="component"` or `"system"` for correlated
   columns). Saturated H I: pass `ranges={"c0/HI": (lo, hi)}` with the bracket the data
   support. Print `obs.describe()` and agree it with the user.
2. Model: `GridInterpolator(grid, species=obs.ions(), fixed={"z": z})`,
   `CloudModel(interp, [Phase("c0", offsets={...})], obs=obs, ...)`. Decide with the user:
   number of phases and their `mapping` to components, free abundance offsets and their
   reference element, `ties`, `inequalities`, cloud-size priors (`max_length_kpc`,
   `total_max_length_kpc`, `jeans`), Gaussian priors (`logU_gaussian`, `offset_gaussian`),
   any `abundance_pattern`.
3. Sample: `fit_cloudy(model, obs, n_steps="auto")` in the background when long;
   `save_cloudy_result(res, out_dir, obs=obs)`.
4. Check each parameter and derived quantity against its prior (below), then report with
   the prior table and convergence.

`references/workflow.md` has a complete script.

## Data versus prior, Cloudy edition

Grid edges are arbitrary prior edges. A `logZ`, `lognH` or offset posterior that fills its
box, piles against a grid edge, or moves when the box changes is a limit or the prior, not
a measurement: extend the grid, or report a limit. Derived quantities (`logU`, `logL_kpc`,
`[X/H]`) inherit those edges, and cloud-size priors can create apparent constraints on
density; check them against a run without the size prior. A metallicity constrained only by
an upper limit on one ion is an upper limit. Use ± only for measured quantities.

## Pitfalls

- The likelihood is −∞ outside the grid and next to NaN cells: walkers never extrapolate,
  so a posterior against an edge means the grid is too small.
- `IonGrid.select_z` refuses a redshift outside the grid's `z` axis (beyond a small
  tolerance) instead of silently using the nearest one.
- Offsets are constant dex shifts after interpolation: valid for optically thin metals only.
- Cloudy's default solar scale is its own `default.abn`; `grid.solar` records what the runs
  used. Do not mix it with another table when quoting `[X/H]`.
- `from_tahr_mcmc` needs the `prior_spec` written by `save_mcmc_result`; columns from other
  sources go in with `from_table`.
