# Pitfalls

## Data and LSF

- **COS sampling.** COS kernels are tabulated per native detector pixel and applied without
  resampling. Fit unbinned `x1d`/`x1dsum` data; a binned spectrum gets a kernel that is too
  broad by the binning factor.
- **COS lifetime position.** Read `LIFE_ADJ` from the primary header. Kernels exist for 1-4
  only. Do not substitute a Gaussian silently: the COS profile has broad wings.
- **COS blue modes and breakpoints.** Instruments are assigned by wavelength
  (`instrument_breakpoints_aa=(1100, 2000)`: FUSE below, COS between, STIS above). COS data
  below 1100 Å need the first breakpoint lowered. A coadd that switches from G130M to G160M
  away from 1480 Å needs `cos_grating_split_aa`.
- **STIS grating.** Pass `stis_grating`; the E230M and G230M ranges overlap and the
  fallback rule guesses from wavelength.
- **Air wavelengths.** Ground-based optical spectra are usually in air; `air_to_vacuum`
  before combining with UV data or comparing with catalog wavelengths.
- **Gaps after `normalize_around_lines`.** The returned spectrum keeps only the line
  clusters. Keep `pad_kms` larger than the window half-width plus the LSF reach, so no
  window pixel is convolved across a gap.
- **Bad pixels.** `Spectrum.mask` is not used by the fitters: set `sigma` to NaN or use
  `Exclude`.
- **InstrumentLSF and grids.** An `InstrumentLSF` is tied to its wavelength grid. To plot a
  model on a finer grid, replace the LSF with `IdentityLSF()` (intrinsic profile) or rebuild
  it on that grid.

## Model

- **Single-ion thermal fits.** `T` and `b_other` are degenerate when only one ion constrains
  them. Use `per_ion_total` or report the total `b`.
- **`turb_frac` bounds.** Give `bounds={"T": ..., "b_NT": ...}` rather than `b_ref`: a
  `b_ref` bound means a different temperature limit when the lightest ion changes.
- **Linear column inputs.** `N_initial` and `"N_<ion>"` bounds are in cm⁻², not log.
- **Redshift is fixed.** Kinematics go in `v`; a component far from `z` (hundreds of km/s)
  should get its own redshift and its own velocity box.
- **Lines outside every window** are not convolved and do not enter the likelihood; an
  interloper that affects a window must be modelled and its pixels covered.

## Fitting

- **Continuum knots.** A piece wider than the pixels constraining it lets outer knots run to
  their bounds. Match domains to windows; `init="local_upper"` near strong lines.
- **Convergence.** `termination_reason == "max_steps"` means not converged. Parameters at a
  bound mean the box or the model is wrong.
- **LM errors.** `physical_summary` σ is a curvature estimate in linear units for N and T,
  not rescaled by χ²; zero-width at a bound. Not for quoting.
- **Component labels.** LM labels are arbitrary (relabelling leaves χ² unchanged); the MCMC
  orders components by velocity by default (`ordering="auto"`). Match components by
  velocity, not by index, when comparing.

## Sampling

- **Prior boxes are the model's bounds.** `PriorSpec` can narrow a box but not widen it;
  rebuild the model with wider `bounds` to widen.
- **Log priors on undetected columns** produce "limits" that depend on the floor. Sample
  non-detections with a linear prior.
- **Nested sampling** refuses non-default prior scales and derived broadening priors, and
  degrades above about 20 sampled parameters.
- **Pool backend with spawn** needs an `if __name__ == "__main__":` guard in scripts.
- **Saving.** `save_mcmc_result` does not store `final_y`; save it separately to continue a
  chain.
