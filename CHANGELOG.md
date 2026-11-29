# Changelog

tahr follows semantic versioning in spirit: while the version is 0.x, interfaces can change
between minor versions. Changes that break existing scripts are listed under "Changed".

## 0.2.0 (unreleased)

First public release preparation.

### Added

- Site configuration (`tahr.config`): the Cloudy executable and data directory, the grid
  store, protected directories and the COS NUV LSF table are resolved from function
  arguments, environment variables or `~/.config/tahr/config.ini`, with errors that name
  every way to set a missing value.
- Bundled package data: the line catalog, alias tables, and the COS FUV (lifetime positions
  1-4), STIS E230M/G230M and FUSE LSF kernels ship with the package. Optical-echelle LSFs
  (MIKE, HIRES, X-shooter) and the COS NUV LSF read user-supplied tables (`table=`).
- Line aliases: Greek Lyman names (`LyA`, `LyB`, `LyG`, `LyD`, ...) resolve to canonical
  names; `LineCatalog.canonical` and `LineCatalog.extend`.
- Cloudy abundance-pattern extension point: `Phase(abundance_pattern=...)` with the
  `tahr.cloudy.patterns.AbundancePattern` protocol.
- Packaging extras: `mcmc`, `nested`, `fast`, `cloudy`, `notebooks`, `all`, `dev`.
- Documentation (`docs/`), executed tutorials (`tutorials/`), and agent files (`AGENTS.md`,
  `CLAUDE.md`, `skills/`).

### Changed

- Line names are now `<Ion>_<wavelength>` everywhere (`HI_1215`, `CIV_1548`, `NI_1200.7`),
  replacing the earlier mixed scheme; see [docs/line_catalog.md](docs/line_catalog.md). In
  the earlier scheme the Greek names `LyD` and `LyG` were swapped (`LyD` was 972 Å); as
  aliases they now follow the standard convention (`LyG` = `HI_972`, `LyD` = `HI_949`).
- Site-specific paths are no longer built into the package; see the configuration above.
- The Faddeeva routines used by the Voigt profile are vendored from ExoJAX 1.1.3
  (`tahr/_faddeeva.py`, MIT), so ExoJAX is no longer a dependency; later ExoJAX releases
  removed `rewofzs2`. Results are unchanged.
- `save_mcmc_result` also writes `<prefix>_mcmc_state.npz` (raw samples, the final ensemble
  state for resuming, log-probabilities and continuum draws).
- `fit_cloudy`'s default `init_jitter` is 0.05 (was 0.3): a wide initial ball could strand
  a walker far below the others and stall convergence.
- `mcmc_fit(seed=...)` and `fit_cloudy(seed=...)` now also seed emcee's proposals, so a chain
  is reproducible from its seed. Prior bounds clipped to the model's hard bounds now warn.
- The MCMC diagnostics figure is titled "MCMC diagnostics" (it said "NUTS diagnostics").

### Deprecated

- `plot_nuts_diagnostics`: use `plot_mcmc_diagnostics`. The old name still works and emits a
  `DeprecationWarning`.

## 0.1.0

Development version, not released: JAX Voigt forward model, Levenberg-Marquardt fitting, emcee
sampling, nested sampling, profile likelihoods and the Cloudy layer.
