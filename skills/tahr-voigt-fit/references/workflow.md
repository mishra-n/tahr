# A complete fitting script

A template for a two-component fit of H I and metal lines in a COS G130M spectrum. Replace
the loader, redshift, lines, bounds and LSF settings with the user's choices; every value
below that matters scientifically is a placeholder to discuss, not a default to keep.

```python
import json
from pathlib import Path

import numpy as np
from astropy.io import fits

from tahr import (AbsorptionPipeline, Exclude, LineWindowSet, Spectrum, build_absorber_components,
                  build_instrument_lsf, least_squares_fit, mcmc_fit, mosaic_from_windows,
                  plot_ion_panels, save_fit_result, save_mcmc_result, ConvergenceConfig,
                  ParamPrior, PriorSpec)

OUT = Path("fit_output")
Z = 0.1                                               # absorber redshift (fixed)
LINES = ["HI_1215", "HI_1025", "SiIII_1206", "SiII_1260", "OVI_1031", "OVI_1037"]

# 1. data: one COS x1dsum, both segments, good pixels only, native sampling
rows = fits.getdata("lxxxxxxxx_x1dsum.fits", 1)
w, f, e = (np.concatenate([np.asarray(r[k], float)[np.asarray(r["DQ_WGT"]) > 0] for r in rows])
           for k in ("WAVELENGTH", "FLUX", "ERROR"))
order = np.argsort(w)
lp = fits.getheader("lxxxxxxxx_x1dsum.fits", 0)["LIFE_ADJ"]      # COS lifetime position
raw = Spectrum.from_arrays(w[order], f[order], e[order])
spec = raw.normalize_around_lines(LINES, Z, pad_kms=600.0, exclude_half_kms=250.0)

# 2. windows (mask blends here)
windows = LineWindowSet.per_line(tempnames=LINES, z=Z, default_half_kms=300.0,
                                 overrides={"OVI_1037": Exclude((80.0, 160.0))})

# 3. absorbers: one line list, two velocity components
broadening = {"kind": "turb_frac", "b_ref_initial": 25.0, "f_turb_initial": 0.5}
bounds = {"v": (-200.0, 200.0), "T": (1e3, 1e6), "b_NT": (0.0, 60.0)}
components = build_absorber_components(LINES, Z, v_initials=(-40.0, 30.0), broadening_spec=broadening,
                                       N_bounds_default=(1e10, 1e18), bounds=bounds)

# 4.-5. continuum (residual, data already normalised) and LSF from the windows
continuum = mosaic_from_windows(spec, windows, n_interior_knots=2, coef_rel_bounds=(0.9, 1.1))
lsf = build_instrument_lsf(spec.wave_aa, windows, cos_lifetime_position=lp)
pipe = AbsorptionPipeline(absorbers=components, continuum=continuum, lsf=lsf)

# 6. LM
fit = least_squares_fit(pipe, spec, windows, marginalize_continuum=True)
print(fit.termination_reason, fit.n_steps)
save_fit_result(fit, spec, windows, OUT / "lm")

# 7. inspect -- show this figure to the user before continuing
plot_ion_panels(fit.pipeline, spec, windows, main_absorber_indices=(0, 1), show_components=True,
                save_path=str(OUT / "lm" / "panels.png"))

# 8. MCMC (run in the background when long); checkpoint every window
def checkpoint(samples_physical, samples_raw, final_y, names, entry):
    np.save(OUT / "mcmc" / "final_y.npy", final_y)
    (OUT / "mcmc" / "progress.json").write_text(json.dumps(entry, default=float))

(OUT / "mcmc").mkdir(parents=True, exist_ok=True)
result = mcmc_fit(fit.pipeline, spec, windows, marginalize_continuum=True,
                  priors=PriorSpec(by_kind={"v": ParamPrior(bounds=(-150.0, 150.0))}),
                  n_steps="auto", convergence=ConvergenceConfig(max_steps=50_000),
                  checkpoint_fn=checkpoint)
save_mcmc_result(result, OUT / "mcmc")
np.save(OUT / "mcmc" / "final_y.npy", result.final_y)
print(result.diagnostics["controller"]["converged"], result.diagnostics["max_rhat"],
      result.diagnostics["min_ess_bulk"])
```

Then classify every parameter (see `data-vs-prior.md`) before writing any number down.

Notes on the choices above:

- `normalize_around_lines` fits a low-order polynomial outside the line cores; the
  residual mosaic then corrects it inside the fit. For raw flux, skip the normalisation and
  use `mosaic_from_windows(raw, windows, scale="local")` with LSFs built with
  `pad_mode="edge"`.
- With `turb_frac` and physical `T`/`b_NT` bounds, add
  `PriorSpec(broadening=BroadeningPrior(T=ParamPrior(bounds=(1e3, 1e6)),
  b_NT=ParamPrior(bounds=(0.0, 60.0))))` if the user wants a log-uniform `T` and uniform
  `b_NT` prior rather than a flat one in `(b_ref, f_turb)`.
- The default ordering (`ordering="auto"`) orders the two components by velocity.
- To continue a chain: `mcmc_fit(..., init_y=np.load(".../final_y.npy"),
  init_y_names=result.free_param_names)`.
