# tahr documentation

Start with [installation](installation.md) and [concepts](concepts.md), then work through
the [tutorials](../tutorials/). The pages below are references, one topic each.

| Page | Covers |
|---|---|
| [installation.md](installation.md) | requirements, extras, what happens at import |
| [concepts.md](concepts.md) | the model as a pure function, the parameter pytree, raw and physical values, names, units |
| [line_catalog.md](line_catalog.md) | transition names, Lyman aliases, adding lines, the bundled transitions |
| [models.md](models.md) | absorbers, broadening modes, windows, continuum, line-spread functions, joint fits, wavelength offsets, column constraints |
| [fitting.md](fitting.md) | Levenberg-Marquardt, convergence, `FitResult`, `physical_summary`, continuum marginalisation, saving, plots |
| [sampling.md](sampling.md) | `mcmc_fit`, priors, ordering, convergence controller, backends, checkpoints, nested sampling, profile likelihood |
| [limits.md](limits.md) | non-detections as in-fit limits; telling a measurement from a limit |
| [cloudy.md](cloudy.md) | Cloudy grids, observations from Voigt posteriors, phases, inference, the abundance-pattern extension point |
| [outputs.md](outputs.md) | every file the save functions write |
| [configuration.md](configuration.md) | config file, environment variables, external tables |
| [performance.md](performance.md) | compilation, restricted evaluation, MCMC throughput, threads, macOS |
| [api.md](api.md) | every public name with a one-line description |
| [design.md](design.md) | architecture, numerical choices, conventions and gotchas |
| [development.md](development.md) | tests, style, regenerating docs and tutorials, release conventions |
