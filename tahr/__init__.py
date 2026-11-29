"""tahr: differentiable Voigt-profile fitting for UV quasar spectra."""

from __future__ import annotations

# CPU data-parallelism: set TAHR_CPU_DEVICES=N (before importing tahr) to expose N
# host CPU devices, so the MCMC layer can shard walkers across cores via pmap. The
# device count is an XLA flag that must be set before JAX initializes its backend, so
# it is applied here ahead of `import jax`. No effect if unset or on GPU/TPU.
import os as _os

_n_cpu_devices = _os.environ.get("TAHR_CPU_DEVICES")
if _n_cpu_devices:
    _flags = _os.environ.get("XLA_FLAGS", "")
    if "xla_force_host_platform_device_count" not in _flags:
        _os.environ["XLA_FLAGS"] = (
            f"{_flags} --xla_force_host_platform_device_count={int(_n_cpu_devices)}"
        ).strip()

# Float64 is mandatory — LM conditioning at rtol=1e-8 and the frequency-space
# Voigt formulation both need it.
import jax as _jax

_jax.config.update("jax_enable_x64", True)

from ._version import __version__
from ._constants import (
    C_AS,
    C_KMS,
    PREFACTOR_TAU_CM2_HZ,
    SQRT_PI,
    THERMAL_B_COEF,
)
from .absorber import VoigtAbsorber, build_absorber_components, build_voigt_absorber
from .atomic import CATALOG, LineCatalog, LineRef
from .bijectors import (
    bounded,
    bounded_inv,
    log_bounded,
    log_bounded_inv,
    monotone_increasing,
)
from .constraints import ColumnCoupling, ColumnRank
from .broadening import (
    Broadening,
    FrozenBroadening,
    GroupedThermalBroadening,
    PerIonTotalBroadening,
    ThermalBroadening,
    TurbFractionBroadening,
    turbfrac_to_b_turb,
    turbfrac_to_T,
    physical_to_turbfrac_box,
    pipeline_to_turbfrac,
)
from .continuum import (
    ContinuumMosaic,
    ContinuumPiece,
    mosaic_from_windows,
    piece_from_spectrum,
)
from .fit import FitResult, least_squares_fit, physical_summary
from .linear_marginal import ContinuumPrior
from .io import save_fit_result, save_mcmc_result
from .lsf import (
    IdentityLSF,
    InstrumentLSF,
    build_gaussian_lsf,
    build_instrument_lsf,
    build_cos_nuv_lsf,
    build_hires_lsf,
    build_joint_lsf,
    build_mike_lsf,
    build_optical_lsf,
    build_xshooter_lsf,
    combine_instrument_lsfs,
)
from .mcmc import (
    ColumnOrder,
    ConvergenceConfig,
    GenericOrder,
    MCMCResult,
    BroadeningPrior,
    ParamPrior,
    PriorSpec,
    VelocityOrder,
    mcmc_fit,
    nested_fit,
    physical_samples_summary,
)
from .pipeline import AbsorptionPipeline
from .joint import JointPipeline, make_joint_pipeline
from .waveoffset import WaveOffset, build_wave_offset
from .plotting import (plot_corner, plot_ion_panels, plot_joint_line_panels,
                       plot_nuts_diagnostics)

plot_mcmc_diagnostics = plot_nuts_diagnostics  # going-forward name (alias)
from .quicklook import quicklook
from .spectrum import Spectrum, air_to_vacuum, fit_polynomial_continuum, vacuum_to_air
from .windows import Exclude, LineWindow, LineWindowSet

__all__ = [
    "__version__",
    "C_AS",
    "C_KMS",
    "PREFACTOR_TAU_CM2_HZ",
    "SQRT_PI",
    "THERMAL_B_COEF",
    "CATALOG",
    "LineCatalog",
    "LineRef",
    "bounded",
    "bounded_inv",
    "log_bounded",
    "log_bounded_inv",
    "monotone_increasing",
    "Broadening",
    "ThermalBroadening",
    "GroupedThermalBroadening",
    "TurbFractionBroadening",
    "PerIonTotalBroadening",
    "FrozenBroadening",
    "turbfrac_to_T",
    "physical_to_turbfrac_box",
    "pipeline_to_turbfrac",
    "ColumnCoupling",
    "ColumnRank",
    "turbfrac_to_b_turb",
    "VoigtAbsorber",
    "build_voigt_absorber",
    "build_absorber_components",
    "ContinuumPiece",
    "ContinuumMosaic",
    "piece_from_spectrum",
    "mosaic_from_windows",
    "Exclude",
    "LineWindow",
    "LineWindowSet",
    "InstrumentLSF",
    "IdentityLSF",
    "build_instrument_lsf",
    "build_gaussian_lsf",
    "build_mike_lsf",
    "build_hires_lsf",
    "build_xshooter_lsf",
    "build_optical_lsf",
    "build_cos_nuv_lsf",
    "combine_instrument_lsfs",
    "build_joint_lsf",
    "Spectrum",
    "air_to_vacuum",
    "vacuum_to_air",
    "fit_polynomial_continuum",
    "AbsorptionPipeline",
    "JointPipeline",
    "make_joint_pipeline",
    "WaveOffset",
    "build_wave_offset",
    "least_squares_fit",
    "FitResult",
    "ContinuumPrior",
    "physical_summary",
    "save_fit_result",
    "save_mcmc_result",
    "quicklook",
    "plot_ion_panels",
    "plot_joint_line_panels",
    "plot_corner",
    "plot_nuts_diagnostics",
    "plot_mcmc_diagnostics",
    "mcmc_fit",
    "nested_fit",
    "MCMCResult",
    "ConvergenceConfig",
    "physical_samples_summary",
    "PriorSpec",
    "ParamPrior",
    "BroadeningPrior",
    "VelocityOrder",
    "ColumnOrder",
    "GenericOrder",
]
