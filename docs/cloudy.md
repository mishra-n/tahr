# Photoionization modelling with Cloudy

`tahr.cloudy` turns the column densities of a Voigt fit into physical cloud parameters
(metallicity, density, neutral column, relative abundances) by comparing them with a grid
of Cloudy models. It has two halves:

- **grids**: `GridSpec` → `run_grid` → `assemble_grid` → `IonGrid` → `GridInterpolator`;
- **inference**: observations from a Voigt posterior → `CloudModel` of one or more
  `Phase`s → `fit_cloudy` → `CloudyResult`.

A Cloudy installation is needed only to compute new grids (`run_grid`). Reading,
interpolating and fitting existing grids is pure NumPy/scipy, and no module of
`tahr.cloudy` imports JAX. Install with `pip install -e ".[cloudy]"`.

Tutorials [06](../tutorials/06_cloudy_grids.ipynb) and
[07](../tutorials/07_cloudy_inference.ipynb) run the whole chain on an analytic grid.

## Grids

### Specifying a grid

A `GridSpec` is the complete, serialisable description of a grid: axes in log10 units
(`z` linear), the stopping criterion and the physics switches.

```python
from tahr.cloudy import CloudySpec, GridAxes, GridSpec, render_input

spec = GridSpec(
    name="demo_hm12",
    axes=GridAxes.from_ranges(z=[0.1], logZ=(-2.0, 0.0, 0.5), lognH=(-4.0, -2.0, 0.5),
                              logNHI=(14.0, 16.0, 0.5)),
    cloudy=CloudySpec(uvb="HM12"),
    stop="neutral",                      # stop at the logNHI axis value; "total" uses a logNH axis
)
print(spec.axis_names, spec.shape, spec.n_points)
print(render_input(spec, next(spec.points())))
```

- Axes: `z`, `logZ` (scaled-solar metallicity), `lognH` (cm⁻³), and either `logNHI`
  (`stop="neutral"`) or `logNH` (`stop="total"`), optionally `logT` for constant-temperature
  grids. Ranges are inclusive `(start, stop, step)` tuples, lists or dicts.
- `CloudySpec`: the background (`uvb="HM12"`, `"HM05"`, `"KS19"` with `ks19_q`, `None` for
  CIE; `uvb_z` to fix the background redshift; `uvb_command` for a custom `table` line),
  `include_cmb`, `temperature_floor_logK`, `cie`, `stop_column_guard_log` (caps the total
  column of `stop neutral column` runs), `save_averages`, `save_heating_cooling` and
  `extra_commands`.
- `spec.to_yaml(path)` / `GridSpec.from_yaml(path)` store it next to the grid.

### Running Cloudy

```python
from tahr.cloudy import run_grid, verify_environment
```

<!-- illustrative -->
```python
verify_environment()                                   # one-zone smoke model
report = run_grid(spec, "/scratch/grids/demo_hm12", n_workers=16)
print(report.summary())
```

`run_grid(spec, out_dir, ...)` writes `input_files/`, `output_files/` and `status.jsonl`
under `out_dir`, and runs `n_workers` Cloudy processes at a time from a thread pool, each
with a wall-clock timeout and `CLOUDY_DATA_PATH` set explicitly. It is resumable: points
whose `.col` file exists are skipped, and failed points are retried. Each 300-450 kB `.out`
log is reduced to a `.outdigest` (version, background, composition, ionization parameter,
stop reason, warnings) unless `out_policy="full"`; failed runs keep the full log. The
same is available as `python -m tahr.cloudy.runner spec.yaml --out <dir> --workers 48`.
`check_grid(spec, out_dir)` reports which points are done, missing or failed. Where the
Cloudy executable and data live is configured once ([configuration.md](configuration.md)).

### Assembling and storing

```python
from tahr.cloudy import assemble_grid, IonGrid
```

<!-- illustrative -->
```python
grid = assemble_grid(spec, "/scratch/grids/demo_hm12")    # -> IonGrid
grid.save("/scratch/grids/demo_hm12/grid.npz")
print(grid.describe())
```

`assemble_grid` reads every point's `.col` (columns), `.avr` (hydrogen-weighted
temperature) and `.out` (status, `U` at 1 Ryd, the solar composition actually used) into an
`IonGrid`:

- `logN`: log10 column of each species on the grid, shape `(*axes, n_species)`.
  `species="atomic"` keeps every atomic ion of the default elements; a list selects.
- `extras`: per-cell `logT`, `logU`, `logNH_total`, `logNHI` (achieved), `exec_time_s`,
  `n_zones`, `stop_code`, `ok`, `stop_ok`.
- `meta`: the `GridSpec`, the Cloudy version, the SHA-256 of the background table, the solar
  abundance table parsed from the outputs, an example input and the assembly report.

Cells that were never computed are NaN. Species Cloudy trimmed to zero are floored at
`floor_log=-30`, so they interpolate and read as "no column". A point whose achieved
stopping column differs from its axis value (Cloudy stopped early) did not compute the
cloud the axis names: it becomes NaN by default (`stop_mismatch="nan"`).

The solar scale matters when grid columns are turned into ion fractions. Cloudy 22's
default abundance set is its own `default.abn` mix, not Asplund et al. (2009); the
assembler records the set the runs used, and `IonGrid.ion_fraction(ion)` uses it.

`IonGrid.slice(**fixed)` and `select_z(z)` remove axes by fixing them (interpolating
between nodes, never extrapolating, and recording the change in `meta["sliced"]`).
`IonGrid.from_legacy_dat(path)` reads grids stored as whitespace tables of linear
columns. `grid_root`, `list_grids` and `resolve_grid(name)` find grids in the configured
grid store.

### Interpolating

```python
import numpy as np
from tahr.cloudy import GridInterpolator, IonGrid
from tahr.cloudy.abundances import CLOUDY_DEFAULT

# a smooth analytic stand-in for a Cloudy grid: Gaussian ion fractions in log U
IONS = {"HI": (-4.0, 1.2, 0.0), "CII": (-3.6, 0.6, -0.3), "CIII": (-2.8, 0.6, -0.2),
        "CIV": (-2.0, 0.5, -0.4), "SiII": (-3.6, 0.6, -0.4), "SiIII": (-3.0, 0.6, -0.2),
        "SiIV": (-2.3, 0.5, -0.5), "OVI": (-1.2, 0.5, -0.6)}
axes = {"z": np.array([0.1]), "logZ": np.arange(-3.0, 1.01, 0.25),
        "lognH": np.arange(-5.0, -0.99, 0.25), "logNHI": np.arange(13.0, 18.01, 0.25)}
_, Z, nH, NHI = np.meshgrid(*axes.values(), indexing="ij")
logU = -1.5 - nH
logNH = NHI + 3.0 + 0.8 * (logU + 3.0)
element = {"HI": "H", "CII": "C", "CIII": "C", "CIV": "C", "SiII": "Si", "SiIII": "Si",
           "SiIV": "Si", "OVI": "O"}
cols = [NHI if ion == "HI" else
        logNH + CLOUDY_DEFAULT[element[ion]] - 12.0 + Z + peak - 0.5 * ((logU - c) / w) ** 2
        for ion, (c, w, peak) in IONS.items()]
grid = IonGrid(axes, tuple(IONS), np.stack(cols, axis=-1),
               {"logT": 4.0 + 0.15 * (logU + 3.0), "logNH_total": logNH, "logU": logU},
               {"name": "analytic", "z": 0.1})

interp = GridInterpolator(grid, fixed={"z": 0.1})
print(interp.axis_names, interp.evaluate(logZ=-1.0, lognH=-3.0, logNHI=15.5)["SiIII"])
```

`GridInterpolator` is multilinear in log space. Points outside the grid return NaN (the
likelihood turns them into −∞), and a NaN corner poisons the cells around it: there is no
silent extrapolation. `fixed` removes axes before interpolating (`{"z": ...}` uses
`select_z`), `species` restricts the output. `leave_one_out_error(grid, axis)` predicts each
interior node from its neighbours, the error a grid twice as coarse would make; use it to
choose axis spacings.

## Inference

### Observations

The data side is a `SystemObs` of `ComponentObs`, one per Voigt component, each mapping
ions to a likelihood term:

| Term | Meaning |
|---|---|
| `Detection(logN, sig_lo, sig_hi=None)` | split-normal in log N |
| `UpperLimit(logN, sigma_dex=0.1)`, `LowerLimit(...)` | soft one-sided limit, `log Φ((limit − model)/σ)` |
| `Range(lo, hi, sigma_dex=0.05)` | flat in log N between soft edges, for a column bracketed but not measured (a saturated H I between its apparent-optical-depth lower limit and a damping-wing upper limit) |
| `SampleObs(samples)` | a kernel density estimate of the Voigt posterior samples of log N |
| `JointSampleObs(samples, keys)` | a Gaussian mixture over several columns at once (`ComponentObs.joint` or `SystemObs.joint`), for columns the Voigt posterior correlates (saturated lines sharing `b`, blended components) |
| `Predicted()` | no data; the column is only predicted |

`SampleObs` is the natural choice when a chain exists: with a flat prior on log N in the
Voigt fit, the Voigt posterior density at the predicted column is the likelihood the
ionization model needs.

`from_tahr_mcmc(run_dir, z=..., labels={0: "c0"}, ...)` builds a `SystemObs` from a directory
written by `save_mcmc_result` (`tahr_mcmc.json` + `tahr_mcmc_samples.npz`). It
classifies each column from its own chain and recorded prior:

- a column sampled with a linear prior (`Uniform(...)`, a non-detection by construction)
  becomes an `UpperLimit` at its 95.45th percentile (`linear_limit_quantile`);
- a column sampled with a log prior whose median lies within `floor_dex` (0.3 dex) of the
  prior floor becomes an `UpperLimit` at its 95th percentile (`limit_quantile`);
- everything else enters as a `SampleObs`, or in a Gaussian mixture with `joint="component"`
  or `joint="system"`.

`exclude_ions`, `ceiling_ions` (the phase may not exceed the observed column) and
`ranges` (enter a column as a `Range` instead of its posterior) adjust this per ion or per
`"<label>/<ion>"`. `from_table(csv)` reads a long-format table instead.

### The model

A `Phase` is one Cloudy cloud. By default it samples `logZ`, `lognH` and `logNHI` inside the
grid box; `CloudModel` combines phases and maps observed components to them.

```python
from tahr.cloudy import CloudModel, ComponentObs, Detection, Phase, SystemObs, UpperLimit, fit_cloudy

truth = interp.evaluate(logZ=-1.0, lognH=-3.0, logNHI=15.5)
ions = {ion: Detection(truth[ion], 0.08) for ion in ("HI", "CII", "CIII", "SiII", "SiIII", "SiIV")}
ions["OVI"] = UpperLimit(truth["OVI"] + 0.5)
obs = SystemObs("synthetic", 0.1, [ComponentObs("c0", ions)])

model = CloudModel(interp, [Phase("c0")], obs=obs)
res = fit_cloudy(model, obs, n_walkers=32, n_steps=1500, seed=1, progress=False)
print(res.free_param_names, sorted(res.derived)[:4])
```

`Phase(label, ...)` options:

| Argument | Effect |
|---|---|
| `free=("logZ", "lognH", "logNHI")` | sampled grid axes; every other axis must be in `fixed` |
| `bounds={"lognH": (-4, -2)}` | a narrower box than the grid |
| `fixed={"logT": 4.3}` | axes held fixed |
| `offsets={"C": (-1, 1)}` | a free relative abundance `[C/Si]` in dex, sampled as `{label}_[C/Si]` |
| `fixed_offsets`, `offset_gaussian` | constant offsets, Gaussian priors on free offsets |
| `reference="Si"` | the element offsets are relative to |
| `logU_gaussian=(mu, sigma)` | a Gaussian prior on `log U = log(φ/c) − log n_H` at the model redshift |
| `abundance_pattern=` | an element-dependent abundance pattern, see below |

Offsets follow the scaled-solar convention: an offset is a constant shift of every ion of
that element after interpolation, which is valid while the metals do not change the
ionization structure (optically thin gas).

`CloudModel(interp, phases, obs=..., ...)`:

- `mapping={"c0": ["cool", "warm"]}` predicts an observed component as the linear sum of
  several phases (default: one phase per component, same label).
- `ties={"warm_logZ": "cool_logZ"}` samples one parameter and copies it to another.
- `inequalities=["cool_lognH > warm_lognH"]` restricts the box.
- `max_length_kpc`, `total_max_length_kpc` and `jeans=True` add priors on the cloud size
  `L = N_H/n_H` (per phase, summed, or below the Jeans length).
- `predict_ions=[...]` adds predicted columns for ions without data.

`model.predict(theta)`, `log_prior(theta)` and `derived(theta)` work on batches. Derived
quantities per phase are `{label}_logT`, `_logU`, `_logNH`, `_logNHI`, `_logL_kpc`,
`_logM_msun`, `_logP_k` and `[X/H]` for every modelled element, plus totals.

### Sampling

`fit_cloudy(model, obs, n_steps="auto")` samples with emcee's differential-evolution moves
in the same unbounded box coordinates as `mcmc_fit`, and with `n_steps="auto"` uses the
same convergence controller (`convergence=ConvergenceConfig(...)`). Walkers start around
the best of `n_start` Sobol points refined by a local optimisation, or from
`init_y=previous.last_state()`. An integer `n_steps` runs a fixed chain with `burn`
(default `n_steps // 4`) discarded.

`CloudyResult` mirrors `MCMCResult` (so `plot_corner` and `physical_samples_summary` work)
and adds `derived`, `predicted` (`"c0/CIV"` keys), `summary` and the model, observation and
grid specifications. `save_cloudy_result(res, out_dir, obs=obs)` writes it
([outputs.md](outputs.md)); `load_cloudy_result` reads it back without the model.

All the posterior checks of [limits.md](limits.md) apply here with more force: metallicity,
density and abundance offsets routinely run into the grid edges or are bounded on one side
only. A `logZ` posterior that fills the grid box or follows its edge is not a measurement;
extend the grid or report a limit.

### Figures

`tahr.cloudy.plots` covers grids and posteriors: `plot_grid_map` (a species over two axes
with contours at the observed columns and cloud-size contours), `plot_grid_map_panels`,
`plot_ion_curves`, `plot_ratio_map`, `plot_fion_vs_T`, `plot_exclusion_map`,
`plot_ion_ladder` (predicted versus observed columns by ionization energy),
`plot_cloudy_corner`, `plot_posterior_predictive` and `plot_temperature_check`.

## Abundance patterns: the extension point

An element-dependent abundance pattern attaches to a phase as
`Phase(abundance_pattern=pattern)`. Examples are a group of elements whose abundances move
together, a nucleosynthetic template, or a depletion sequence whose amplitude is fitted. A
pattern can shift the interpolated columns of each element, add its own sampled parameters,
prior terms and derived quantities, and change the reference element of the phase. tahr
ships no patterns. The hook is two protocols in `tahr.cloudy.patterns` (`AbundancePattern`
and `BoundPattern`, also exported from `tahr.cloudy`); any object with the right attributes
and methods works, and nothing needs to inherit from them.

The pattern itself is attached to the phase. Make it immutable (a frozen dataclass works
well): a `Phase` is frozen and can be shared between models.

| Member | Called | Returns |
|---|---|---|
| `reference` | first, when the `Phase` is built | an element that replaces `Phase.reference`, or `None` |
| `validate(phase)` | next, before the phase's own checks | raises `ValueError` for an inconsistent phase |
| `offset_name(label, element)` | when naming the phase's free offsets | a parameter name, or `None` for the default `{label}_[X/ref]` |
| `spec_entries()` | in `Phase.to_dict()` | JSON-serialisable entries merged into the saved phase specification |
| `bind(phase, interp, *, offset_index, first_index)` | when the `CloudModel` is built | a bound pattern |

The bound pattern is compiled against one phase and one interpolator (species order, solar
scale). `full` is always the model's full `(B, n_full)` parameter matrix with ties applied;
`offset_index` maps each element with a free offset to its column, and the pattern's own
parameters are the columns from `first_index` on.

| Member | Role, and where it runs |
|---|---|
| `param_names`, `param_bounds` | the pattern's parameters, sampled as `{label}_{name}` right after the phase's axes and free offsets; may be empty |
| `apply(vals, full)` | in `predict`: returns new columns from the interpolated `vals` `(B, n_species)`, before the phase's free and fixed offsets are added and before phases are summed |
| `log_prior_terms(full)` | in `log_prior`: yields `(B,)` arrays, added after the box, inequality, offset and log U priors and before the length priors |
| `derived(full, logZ)` | in `derived` (grids with a `logZ` axis): an ordered dict that takes the place of the phase's default `[X/H]` entries, or `None` to keep them |
| `prior_notes()` | in `prior_spec()`: `{full parameter name: note}`, appended to that parameter's entry (start the note with `" x "`) |

Saved results store `spec_entries()` as plain data; tahr never rebuilds a pattern from a
saved result, so code that needs the pattern again must construct it.

A pattern that shifts a group of elements by one sampled amount, with a Gaussian prior:

```python
from dataclasses import dataclass

from tahr.cloudy import AbundancePattern, Phase
from tahr.cloudy.species import element_of

@dataclass(frozen=True)
class SharedShift:
    """One sampled dex shift `{label}_shift` shared by `elements`, with a Gaussian prior."""
    elements: tuple = ("C", "O")
    bounds: tuple = (-1.0, 1.0)
    mu: float = 0.0
    sigma: float = 0.5
    reference: str | None = None

    def validate(self, phase):
        if any(el in phase.offsets or el in phase.fixed_offsets for el in self.elements):
            raise ValueError("an element of the group also has its own offset")

    def offset_name(self, label, element):
        return None

    def spec_entries(self):
        return {"shared_shift": {"elements": list(self.elements), "bounds": list(self.bounds)}}

    def bind(self, phase, interp, *, offset_index, first_index):
        return _BoundSharedShift(self, phase.label, interp, first_index)

class _BoundSharedShift:
    param_names = ("shift",)

    def __init__(self, pattern, label, interp, column):
        self.pattern, self.label, self.j = pattern, label, column
        self.param_bounds = (pattern.bounds,)
        self.mask = np.array([float(element_of(ion) in pattern.elements) for ion in interp.species])

    def apply(self, vals, full):
        return vals + full[:, self.j][:, None] * self.mask[None, :]

    def log_prior_terms(self, full):
        yield -0.5 * ((full[:, self.j] - self.pattern.mu) / self.pattern.sigma) ** 2

    def derived(self, full, logZ):
        return None                                  # keep the default [X/H] entries

    def prior_notes(self):
        return {f"{self.label}_shift": f" x Normal({self.pattern.mu:g}, {self.pattern.sigma:g})"}

shifted = CloudModel(interp, [Phase("c0", abundance_pattern=SharedShift())], obs=obs)
print(isinstance(SharedShift(), AbundancePattern), shifted.param_names)
print(shifted.prior_spec()["c0_shift"])
```

A pattern with its own data or parameters can live in a separate module; `tahr.cloudy`
needs no changes to use it.
