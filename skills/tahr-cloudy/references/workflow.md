# A complete Cloudy workflow

Placeholders throughout: grid ranges, redshift, labels, offsets and priors are decisions to
make with the user.

## Compute a grid (needs Cloudy)

```python
from tahr.cloudy import (CloudySpec, GridAxes, GridSpec, assemble_grid, check_grid, render_input,
                         run_grid, verify_environment)

spec = GridSpec(
    name="hm12_z0p1",
    axes=GridAxes.from_ranges(z=[0.1], logZ=(-3.0, 1.0, 0.25), lognH=(-5.0, -1.0, 0.25),
                              logNHI=(13.0, 19.0, 0.25)),
    cloudy=CloudySpec(uvb="HM12"),
    stop="neutral",
)
out = "/scratch/grids/hm12_z0p1"
spec.to_yaml(f"{out}/spec.yaml")
print(spec.n_points, render_input(spec, next(spec.points())))

verify_environment()
report = run_grid(spec, out, n_workers=32)          # resumable; rerun after an interruption
print(report.summary(), check_grid(spec, out).summary())

grid = assemble_grid(spec, out)
print(grid.meta["report"])
grid.save(f"{out}/grid.npz")
```

Command-line equivalent for long runs: `python -m tahr.cloudy.runner spec.yaml --out <dir>
--workers 32`.

## Infer cloud parameters from a Voigt posterior

```python
from tahr.cloudy import CloudModel, GridInterpolator, IonGrid, Phase, fit_cloudy, from_tahr_mcmc, save_cloudy_result
from tahr.cloudy.plots import plot_ion_ladder, plot_cloudy_corner

z = 0.1
obs = from_tahr_mcmc("fit_output/mcmc", z=z, labels={0: "c0", 1: "c1"},
                     ranges={"c0/HI": (15.0, 16.5)})              # only if H I is saturated
print(obs.describe())

grid = IonGrid.load("/scratch/grids/hm12_z0p1/grid.npz")
interp = GridInterpolator(grid, species=obs.ions(), fixed={"z": z})
phases = [Phase("c0", offsets={"C": (-1.0, 1.0)}), Phase("c1")]
model = CloudModel(interp, phases, obs=obs, total_max_length_kpc=100.0)

res = fit_cloudy(model, obs, n_steps="auto")
save_cloudy_result(res, "fit_output/cloudy", obs=obs)
print(res.diagnostics["controller"]["converged"])
for name in res.free_param_names:
    print(name, res.summary[name])
```

Then, for every sampled parameter and derived quantity (`res.derived`), compare the
posterior with its box (`res.free_param_bounds`, the grid edges) and classify it as
measured, upper, lower, unconstrained or prior-shaped before reporting. Repeat without
`total_max_length_kpc` to see what the size prior contributes.
