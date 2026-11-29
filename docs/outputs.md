# Saved outputs

Three functions write results to disk. All create `out_dir` if needed and overwrite files
of the same name. JSON files are written with sorted keys. Non-finite numbers appear as
Python's `NaN`/`Infinity` tokens in the Voigt-fit JSON files (read them back with Python's
`json`), and as `null` in the Cloudy result JSON.

## `save_fit_result` (Levenberg-Marquardt)

`save_fit_result(result, spectrum, windows, out_dir, prefix="tahr", extra=None)` returns
the JSON dictionary and writes:

**`<prefix>.json`**

| Key | Content |
|---|---|
| `n_free_params` | number of LM parameters (continuum coefficients excluded under `marginalize_continuum=True`) |
| `n_pixels_in_mask` | window pixels, summed over datasets |
| `converged`, `termination_reason`, `n_steps`, `final_loss` | convergence record (`final_loss` = ½ χ²) |
| `params` | `{name: {"value", "sigma"}}` from `physical_summary`: physical value and curvature 1σ; N and T linear |
| `datasets` | joint fits only: `{label: {"n_pixels_in_mask"}}` |
| anything in `extra` | merged in at the top level |

**`<prefix>_model.npz`** (one `<prefix>_<label>_model.npz` per dataset for a
`JointPipeline`)

| Array | Content |
|---|---|
| `wave`, `flux`, `sigma` | the spectrum |
| `model` | the fitted model on the spectrum grid |
| `mask` | boolean window mask |

## `save_mcmc_result` (emcee)

`save_mcmc_result(mcmc_result, out_dir, prefix="tahr")` returns the JSON dictionary and
writes:

**`<prefix>_mcmc.json`**

| Key | Content |
|---|---|
| `sampler`, `n_walkers`, `n_steps`, `burn`, `wall_s` | run record (`n_steps` and `burn` as used, also under `n_steps="auto"`) |
| `diagnostics` | `r_hat`, `ess_bulk`, `ess_tail` per parameter, `max_rhat`, `min_ess_bulk`, `accept_prob`, `prior_spec` (the resolved prior of every parameter as text), `ordering_notes`, `backend`, and `controller` (the convergence controller's report, window by window) |
| `params` | `{name: {"median", "q16", "q84", "mean", "std", "is_log"}}` on the sampling axis (log10 for N and T) |

**`<prefix>_mcmc_samples.npz`**: one array per parameter name, shape
`(n_walkers, n_post)`, on the sampling axis, post burn-in.

**`<prefix>_corner.png`** and **`<prefix>_mcmc_diagnostics.png`**, when `corner` and
`arviz` are installed.

**`<prefix>_mcmc_state.npz`**: what is needed to continue or re-analyse the chain:
`free_param_names`, `samples_raw` (shape `(n_walkers, n_post, n_params)`, the pipeline's raw
coordinates), and, when the result has them, `final_y` (the last ensemble state; pass it as
`mcmc_fit(init_y=..., init_y_names=...)` to continue), `log_prob`, and one
`continuum__<name>` array per marginalised continuum coefficient. The
`prior_spec` entry is what tells a later reader which prior each posterior was drawn
under; `tahr.cloudy.from_tahr_mcmc` reads both files and relies on it.

## `save_cloudy_result` (ionization inference)

`save_cloudy_result(result, out_dir, prefix="cloudy", plots=True, formats=("png",),
obs=None)` returns the JSON dictionary and writes:

**`<prefix>_result.json`**

| Key | Content |
|---|---|
| `schema`, `created` | format version, timestamp |
| `sampler`, `n_walkers`, `n_steps`, `burn`, `n_eval`, `wall_s`, `derived_thin`, `converged` | run record |
| `diagnostics` | as for `save_mcmc_result` |
| `param_names`, `bounds` | sampled parameters and their boxes |
| `summary` | quantiles of every parameter, derived quantity and predicted column |
| `model`, `obs`, `grid` | the model specification (phases, mapping, ties, inequalities, length priors), the observation set and the grid metadata, enough to rebuild the model |

**`<prefix>_samples.npz`**

| Array | Content |
|---|---|
| `raw` | the chain in the sampler's unbounded coordinates |
| `param/<name>` | each sampled parameter |
| `derived/<name>` | each derived quantity (thinned by `derived_thin`) |
| `pred/<component>/<ion>` | each predicted column |
| `log_prob` | log posterior, when stored |

**`<prefix>_report.txt`**: median and 16th-84th percentile tables.

**Figures** (`plots=True`): `<prefix>_ladder`, `<prefix>_corner`, `<prefix>_ppc` in each of
`formats`.

`load_cloudy_result(out_dir, prefix="cloudy")` rebuilds a `CloudyResult` without the model
object.

## Grid files

`IonGrid.save(path)` writes one compressed `.npz`: `axis_names`, `axis_<name>` for each
axis, `species`, `logN` (`(*axes, n_species)`), `extra_names`, `extra_<name>` per extra,
`meta_json` (the metadata as JSON) and `schema`. `IonGrid.load(path)` reads it. A grid
directory made by `run_grid` additionally holds `spec.yaml` (when written with
`GridSpec.to_yaml`), `input_files/`, `output_files/` and `status.jsonl`, one JSON line per
finished point.
