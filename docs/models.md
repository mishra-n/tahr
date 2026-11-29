# Building models

This page covers each model component in turn: absorbers and their broadening, fit
windows, the continuum, line-spread functions, joint fits over several datasets, fitted
wavelength offsets and column constraints. [concepts.md](concepts.md) explains the
parameter conventions used throughout.

The examples share this setup:

```python
import numpy as np
import jax.numpy as jnp
from tahr import (AbsorptionPipeline, Exclude, IdentityLSF, LineWindowSet, Spectrum,
                  build_absorber_components, build_gaussian_lsf, build_instrument_lsf,
                  build_voigt_absorber, mosaic_from_windows)

z = 0.1
wave = np.arange(1125.0, 1470.0, 0.00997)      # COS G130M native sampling, Å
sigma = np.full(wave.size, 0.05)
spec = Spectrum.from_arrays(wave, np.ones(wave.size), sigma)
```

## Absorbers

A `VoigtAbsorber` is one velocity component at a fixed redshift. All of its transitions
share one velocity and one broadening model; all transitions of the same ion share one
column density.

```python
absorber = build_voigt_absorber(
    ["HI_1215", "HI_1025", "SiIII_1206", "OVI_1031", "OVI_1037"],
    z,
    {"kind": "thermal", "T_initial": 2e4, "b_other_initial": 10.0},
    N_initial={"HI": 1e14, "SiIII": 1e12, "OVI": 3e13},
    v_initial=0.0,
    bounds={"N_HI": (1e11, 1e18), "v": (-150.0, 150.0), "T": (1e3, 1e6), "b_other": (0.0, 60.0)},
)
absorber.distinct_ions          # ('HI', 'SiIII', 'OVI')
```

- `N_initial` is a dict keyed by ion, or one number for every ion, in linear cm⁻².
- `bounds` keys: `"N_<ion>"` (cm⁻²), `"v"` (km/s), and the broadening keys below.
  Unset keys get wide defaults: N in (1e8, 1e22) cm⁻², v in (−500, 500) km/s,
  b in (0.1, 500) km/s, T in (10, 1e8) K. Set them deliberately: they are the edges the
  LM fit cannot cross and the default prior support of a later MCMC run.
- `freeze=("v", "b")` holds those groups fixed (`"v"`, `"N"`, `"T"`, `"b"`).

Several components with the same line list are made in one call:

```python
components = build_absorber_components(
    ["HI_1215", "SiIII_1206"], z, v_initials=(-40.0, 25.0),
    broadening_spec={"kind": "thermal", "T_initial": 2e4, "b_other_initial": 10.0},
    N_bounds_default=(1e10, 1e17), bounds={"v": (-150.0, 150.0)})
len(components)                 # 2 independent absorbers
```

Different phases (for example low ions and O VI) are separate absorbers with different
line lists; concatenate the tuples into `AbsorptionPipeline(absorbers=...)`.

### Broadening

`broadening_spec` chooses how the total Doppler parameter of each line is built:

| `kind` | Free parameters | `b` of a line of mass m | Spec keys | Bounds keys |
|---|---|---|---|---|
| `thermal` | `T`, `b_other` | `sqrt(2kT/m + b_other²)` | `T_initial`, `b_other_initial` | `T`, `b_other` |
| `grouped_thermal` | one `T` per group, `b_other` | as above with the group's `T` | `groups={name: [ions]}`, `T_initial={name: T}`, `b_other_initial` | `T_<name>`, `b_other` |
| `turb_frac` | `b_ref`, `f_turb` | `b_ref² (f_turb + (1 - f_turb) m_ref/m)` | `b_ref_initial`, `f_turb_initial` (or `T_initial`, `b_other_initial`), `ref_mass_amu` | `b_ref`, or `T` and `b_NT` together |
| `per_ion_total` | one `b` per ion | that ion's `b` | `b_initial={ion: b}` | `b_<ion>` |
| `frozen` | none | fixed | `b_kms` | |

Choosing a mode is a physical decision:

- `thermal` assumes every ion of the component sits in gas of one temperature with one
  turbulent velocity. With a single ion, `T` and `b_other` are degenerate: only
  `b² = 2kT/m + b_other²` is constrained, and a posterior on `T` alone will fill its box.
  Use `per_ion_total` for single-ion fits, or report `b` instead of `T`.
- `grouped_thermal` gives ion groups separate temperatures (for example H I with low ions
  versus O VI) while keeping one non-thermal term.
- `turb_frac` is the same physics as `thermal` in coordinates that sample better:
  `b_ref` is the total `b` of a reference mass (by default the lightest ion in the
  absorber) and `f_turb = b_NT² / b_ref²`. The data constrain `b_ref` directly and
  `f_turb` stays a bounded, well-behaved direction. Give the box physically,
  `bounds={"T": (1e3, 1e6), "b_NT": (0.0, 30.0)}`, and tahr derives the enclosing
  `(b_ref, f_turb)` box at the reference mass. A `b_ref` bound given directly changes its
  meaning when the ion list changes (adding H I to a metal-line fit changes the reference
  mass), the physical form does not. Note that a flat prior in `(b_ref, f_turb)` is not
  flat in `(log T, b_NT)`; `PriorSpec(broadening=BroadeningPrior(...))` imposes the
  physical prior exactly ([sampling.md](sampling.md#priors)).
  `pipeline_to_turbfrac` converts a fitted `thermal` pipeline into this form to seed a
  sampler, and `turbfrac_to_T`, `turbfrac_to_b_turb` convert samples back.
- `per_ion_total` makes no thermal assumption: each ion has its own `b`.

## Fit windows

A `LineWindowSet` lists the velocity ranges, per transition and redshift, whose pixels
enter the likelihood. Windows are data selection, separate from the model: an absorber can
contain lines that no window covers, and a window can cover a line no absorber models
(the data there are then fitted by the continuum alone).

```python
windows = LineWindowSet.per_line(
    tempnames=["HI_1215", "HI_1025", "SiIII_1206", "OVI_1031", "OVI_1037"],
    z=z,
    default_half_kms=300.0,
    overrides={
        "HI_1215": 500.0,                          # wider symmetric window
        "OVI_1037": Exclude((60.0, 140.0)),        # drop a blend inside the window
        "SiIII_1206": [(-300.0, -80.0), (-20.0, 300.0)],   # explicit disjoint ranges
    },
)
mask = windows.to_pixel_mask(spec.wave_aa)        # pixels that enter the fit
```

`LineWindowSet.uniform(tempnames=..., z=..., vmin=..., vmax=...)` gives every line the same
range; sets combine with `+` or `LineWindowSet.merge`. An `Exclude` keeps the default
symmetric window and removes the listed velocity ranges, which is how to mask a blend or a
saturated core without retyping the window.

Pixels with `sigma` that is zero, negative or not finite get zero weight inside every
window. `Spectrum.mask` is **not** applied by the fitters: to drop bad pixels, set their
`sigma` to NaN or exclude their velocity range.

Build the windows before the LSF: `build_instrument_lsf` reads the windows to decide which
pixels need a kernel.

## Continuum

The continuum is a `ContinuumMosaic` of cubic-spline pieces, each defined over a velocity
domain around one line (or a group of lines whose windows overlap). The mosaic is 1 outside
every piece, and each piece's knot positions and values are fitted with the lines.

```python
continuum = mosaic_from_windows(spec, windows, n_interior_knots=3, coef_rel_bounds=(0.9, 1.1))
len(continuum.pieces)
```

- `scale="unity"` (default) is for continuum-normalised data: knot values start near 1 and
  are bounded by `coef_rel_bounds`.
- `scale="local"` is for raw flux: each piece's level `f_ref` is estimated from the data
  (`level="p90"`, `"mean"` or `"auto"`) and the knot box becomes
  `coef_rel_bounds · f_ref`. At low S/N per pixel the 90th percentile is biased high by the
  noise; `level="mean"` (outside the line cores, `level_core_kms`) is unbiased there.
- `n_interior_knots` and `coef_rel_bounds` accept a dict keyed by tempname (with a
  `"default"` key) to give one window more freedom than its neighbours.
- `domain_pad_kms` (150 km/s) extends each piece beyond its windows so that pixels within
  the LSF reach of a window see the right continuum.

`piece_from_spectrum(spec, rest_wavelength_aa=..., z=..., velocity_domain_kms=...,
n_interior_knots=...)` builds a single piece by hand; `ContinuumMosaic(pieces=(...))`
combines pieces.

Every knot of a cubic spline influences the whole piece. A domain much wider than the
pixels that constrain it leaves its outer knots free to run to their bounds; match the
domain to the windows. Seed knots with `init="local_upper"` (the default, a local 90th
percentile) when strong absorption sits near a knot. For data that were normalised
beforehand, `Spectrum.normalize_around_lines(tempnames, z)` and
`fit_polynomial_continuum` fit a polynomial outside the line cores instead, and the fit
then needs no continuum model (`continuum=None`).

The continuum knot values enter the model linearly, so both fitters can integrate them out
exactly instead of fitting them ([fitting.md](fitting.md#exact-continuum-marginalisation)).

## Line-spread functions

The LSF is a fixed convolution applied to the model on the data's pixel grid. It is built
from the spectrum's wavelengths and the windows: line positions are grouped (lines within
2.5 × `grouping_delta_aa`, 25 Å by default, share a group), each group gets one kernel and
a pixel chunk around it, and only those chunks are convolved. Pixels outside every chunk
pass through, and the fitters evaluate the optical depth only where it is needed.

### Bundled instruments

`build_instrument_lsf(wave, windows, ...)` picks the instrument by the observed wavelength
of each line group: below `instrument_breakpoints_aa[0]` (1100 Å) FUSE, between the two
breakpoints COS, above `instrument_breakpoints_aa[1]` (2000 Å) STIS.

| Instrument | Data | Kernel choice | Notes |
|---|---|---|---|
| HST/COS FUV G130M, G160M | STScI LSF tables for lifetime positions 1, 2, 3 and 4 | `cos_lifetime_position=1..4`; G130M below `cos_grating_split_aa` (1480 Å), G160M above; within a lifetime position, the tabulated cenwave and wavelength column nearest the line group | kernels are tabulated per native detector pixel and applied without resampling: fit unbinned `x1d`/`x1dsum` data. LP2 also has the G130M 1055 and 1096 blue modes |
| HST/STIS E230M, G230M | STScI LSF tables, apertures E230M `0.1x0.03`, `0.2x0.06`, `0.2x0.2`, `6x0.2`; G230M `0.1`, `0.2`, `0.5`, `2.0` | `stis_grating=` (one grating per dataset) and `stis_aperture_e230m=` / `stis_aperture_g230m=` | kernels are stretched to the data's pixel scale using a bundled E230M pixel-scale reference; pass the STIS-only wavelengths as `stis_observed_wave_aa` when the grid is a COS+STIS merge |
| FUSE | one kernel on native detector pixels (6.7 mÅ/px) | | resampled to the data's dispersion, so binned CalFUSE products get the right width |

```python
cos_lsf = build_instrument_lsf(spec.wave_aa, windows, cos_lifetime_position=4)
```

Check the lifetime position of COS data in the primary header (`LIFE_ADJ`). Kernels exist
only for lifetime positions 1 to 4; for data taken at a later lifetime position there is no
bundled kernel, and a Gaussian is a poor substitute for the COS profile, whose wings carry
a large fraction of the power. Data from the COS G130M blue modes (below 1100 Å) need
`instrument_breakpoints_aa=(lower, 2000.0)` so they are not assigned the FUSE kernel. When
a coadd hands over from G130M to G160M somewhere other than 1480 Å, pass
`cos_grating_split_aa`. Without `stis_grating`, STIS kernels fall back to an old
wavelength rule and a warning is logged; the two gratings overlap in wavelength, so state
the grating.

### Gaussian and table-driven LSFs

```python
gauss_lsf = build_gaussian_lsf(spec.wave_aa, windows, fwhm_kms=18.0)
```

`build_gaussian_lsf` builds a Gaussian of constant velocity width (FWHM in km/s, or a
callable of wavelength) per line group, with the pixel width taken from the local sampling,
so it is correct on merged grids. It is the right model for slit-limited echelle data and a
convenient approximation for tests.

Optical echelle resolution depends on slit, binning and night, so tahr bundles no optical
tables. Supply your own:

| Builder | Table columns | Selects |
|---|---|---|
| `build_mike_lsf(wave, windows, table=...)` | `arm,wave_min_aa,wave_max_aa,fwhm_kms,resolution` | the row whose wavelength range contains the line group |
| `build_hires_lsf(wave, windows, setup=..., table=...)` | `setup,wave_min_aa,wave_max_aa,fwhm_kms` (extra columns ignored) | rows of that `setup`, then by wavelength |
| `build_xshooter_lsf(wave, windows, setup=..., table=...)` | same as HIRES | same |
| `build_cos_nuv_lsf(wave, windows, table=...)` | the STScI COS NUV model LSF (header row of wavelengths, one row per native pixel) | interpolated in wavelength, resampled to the data's pixels |

A line between two table rows takes the nearest row's width. `fwhm_scale` (HIRES,
X-shooter) multiplies the tabulated width for LSF-systematics runs. A table placed at
`tahr/data/lsf/<instrument>/<instrument>_lsf.csv` becomes that instrument's default; the
COS NUV table can also be set in the configuration ([configuration.md](configuration.md)).
`build_optical_lsf("hires", wave, windows, setup=...)` dispatches by name. Ground-based
wavelengths are usually in air: convert with `air_to_vacuum` before building anything.

### Several instruments on one grid

A merged UV + optical spectrum gets one LSF per instrument, each built from the windows of
that instrument's lines, combined with `combine_instrument_lsfs(lsf_a, lsf_b)` (the parts
must be built on the same grid). `build_joint_lsf` does this for COS + MIKE in one call.
`IdentityLSF()` is a no-op for data already at the intrinsic resolution and for tests.

For raw (un-normalised) flux, build LSFs with `pad_mode="edge"` so chunk edges are padded
with the local flux instead of 1.

## Joint fits over several datasets

When the same wavelengths are observed more than once with different detectors, zero
points or resolutions (the FUSE LiF channels, for example), coadding resamples the pixels
and mixes resolutions. A `JointPipeline` instead fits all datasets with one set of
absorbers, each dataset keeping its own continuum, LSF and optional wavelength offset:

```python
from tahr import make_joint_pipeline

joint = make_joint_pipeline(
    components,
    labels=("lif1a", "lif2b"),
    continua=(None, None),
    lsfs=(gauss_lsf, gauss_lsf),
)
joint.view(0)                   # dataset 0 as an ordinary AbsorptionPipeline
```

Pass sequences of spectra and window sets (one per dataset, in label order) wherever a
single spectrum and window set is accepted: `least_squares_fit`, `mcmc_fit`,
`save_fit_result`. The log-likelihood is the sum over datasets.

## Fitted wavelength offsets

A `WaveOffset` makes a wavelength-calibration error a parameter: inside its wavelength
range the optical depth is evaluated at `λ (1 + dv/c)`, while the continuum and LSF stay on
the observed wavelengths.

```python
from tahr import build_wave_offset

offset = build_wave_offset("fuse_dv", 1000.0, 1100.0, dv_bounds=(-30.0, 30.0))
pipe = AbsorptionPipeline(absorbers=(absorber,), continuum=None, lsf=IdentityLSF(),
                          wave_offsets=(offset,))
```

An offset whose range contains every transition of an absorber is exactly degenerate with
that absorber's `v`. It is identified only when some lines fall outside it, for example a
FUSE-only offset in a joint FUSE + COS fit, where the COS lines fix the velocity. Names
must end in `_dv`. In a `JointPipeline`, `offsets_by_dataset` assigns offsets to datasets by
name; leave one dataset without an offset as the velocity reference.

## Column constraints

The least-squares residual is invariant under relabelling components, and some physical
statements ("the component with more Na I also has more H I") are not expressed by the
model at all. `least_squares_fit(..., constraints=[...])` accepts:

- `ColumnRank(ions=("NaI", "HI"), components=(0, 1))`: a reparameterisation that makes the
  listed ions rank identically across the listed components, in ascending order of
  `components`. It is exact (an out-of-order state is unreachable) and has nothing to tune.
  All listed components must share the ion's N bounds.
- `ColumnCoupling(ion_a, ion_b, direction="same", strength=3.0)`: a soft penalty row that
  pushes two ions to rank the same (or opposite) way. A penalty smaller than the residual
  change the LM can resolve is invisible to it; prefer `ColumnRank`, or set
  `relative=True` so `strength` scales with the dataset.

The MCMC layer uses ordering transforms instead (`VelocityOrder`, `ColumnOrder`; see
[sampling.md](sampling.md#ordering-and-label-switching)).
