---
name: tahr-voigt-fit
description: Fit absorption lines in a quasar (or other UV/optical) spectrum with the tahr package - Voigt-profile column densities, Doppler parameters and velocities, from a Levenberg-Marquardt fit through an emcee posterior to upper limits. Use whenever the user asks to fit, model or measure absorption lines, column densities, b-values or kinematics of an absorber with tahr, to set up a tahr model (absorbers, windows, continuum, LSF), to run or check a tahr MCMC, or to derive upper limits for non-detected ions, even if they only say "fit this system".
---

# Fitting absorption lines with tahr

tahr's model is `AbsorptionPipeline(absorbers, continuum, lsf)`; data (`Spectrum`) and fit
windows (`LineWindowSet`) stay outside it. Read `AGENTS.md` in the tahr repository for the
code conventions. The user documentation is in `docs/` and the worked examples in
`tutorials/`.

## Workflow

1. **Load the data** into `Spectrum.from_arrays(wave_aa, flux, sigma)` (vacuum Å, strictly
   increasing; `Spectrum.concatenate` to merge instruments; `air_to_vacuum` for ground-based
   data). Give bad pixels `sigma = nan`; `Spectrum.mask` is ignored by the fitters.
2. **Windows** per transition and redshift: `LineWindowSet.per_line(tempnames=..., z=...,
   default_half_kms=..., overrides={name: Exclude((v1, v2))})`. Mask blends and airglow
   here.
3. **Absorbers**: `build_voigt_absorber` / `build_absorber_components` with canonical line
   names (`HI_1215`, `CIV_1548`, ...), linear `N_initial`, and deliberate `bounds`.
4. **Continuum**: `mosaic_from_windows(spec, windows, scale="unity" | "local")`, or
   pre-normalise with `spec.normalize_around_lines(...)` and use `continuum=None`.
5. **LSF**, built from the windows: `build_instrument_lsf(spec.wave_aa, windows,
   cos_lifetime_position=..., stis_grating=...)`, `build_gaussian_lsf(..., fwhm_kms=...)`,
   or the table-driven optical builders.
6. **LM fit**: `least_squares_fit(pipe, spec, windows, marginalize_continuum=True)`. Check
   `termination_reason` (not `"max_steps"`) and that no parameter sits at a bound.
7. **Inspect**: `plot_ion_panels(fit.pipeline, spec, windows, show_components=True,
   save_path=...)`. Show the figure to the user and get agreement before any long MCMC.
8. **MCMC**: `mcmc_fit(fit.pipeline, spec, windows, marginalize_continuum=True,
   n_steps="auto", priors=..., checkpoint_fn=...)`, in the background when it will take
   more than a few minutes; `save_mcmc_result(result, out_dir)` and keep `result.final_y`.
9. **Check data versus prior** for every parameter before quoting it (below).
10. **Report** with the prior table and convergence (`max_rhat`, `min_ess_bulk`,
    `diagnostics["controller"]["converged"]`).

`references/workflow.md` has a complete script for this sequence.

## Decisions to ask the user about

Do not pick these silently; propose, explain, and ask:

- **Components**: how many, which share a line list, which ions go together (one absorber
  per phase).
- **Broadening mode**: `thermal`, `grouped_thermal`, `turb_frac` (best for sampling),
  `per_ion_total` (single ion or no thermal assumption), `frozen`.
- **LSF**: instrument and setting. COS: lifetime position from the `LIFE_ADJ` header
  keyword (bundled kernels exist for 1-4 only), G130M/G160M split; STIS: grating and
  aperture; optical: the user's FWHM table.
- **Priors**: box edges, log versus linear (non-detections: linear), any Gaussian priors,
  the continuum prior width.

## Checking data versus prior

For each parameter compare the marginal with its prior (`result.diagnostics["prior_spec"]`)
and classify it: measured (peaked inside the box, insensitive to the edges), upper limit,
lower limit, unconstrained (looks like the prior), or prior-shaped (moves when an edge
moves). Use ± only for measured parameters; give limits as limits. Non-detections: sample
the column with `PriorSpec(by_name={"absorber_i_N_<ion>": ParamPrior(scale="linear")})`
and quote the 95.45th percentile of linear N. If a box edge you chose for convenience
decides a number, widen the box and rerun, or report a limit. Details and the checks to
run: `references/data-vs-prior.md`.

## Pitfalls

See `references/pitfalls.md`. The most common:

- COS kernels are per native pixel: fit unbinned `x1d`/`x1dsum` data.
- Single-ion `thermal` fits cannot separate `T` and `b_other`; report `b`.
- A continuum piece much wider than its windows lets outer knots run to their bounds.
- LM component labels are arbitrary; MCMC orders components by velocity by default.
- `physical_summary` σ is a curvature estimate; it is meaningless at a bound and is not a
  posterior.
