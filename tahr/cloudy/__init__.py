"""Photoionization (Cloudy) modelling layer for tahr.

Pipeline: :class:`GridSpec` describes a Cloudy grid -> :func:`run_grid` runs ``cloudy.exe``
over its points -> :func:`assemble_grid` collects the outputs into an :class:`IonGrid` ->
:class:`GridInterpolator` evaluates ionic columns anywhere inside the grid -> a
:class:`CloudModel` turns (log Z, log n_H, log N_HI, abundance offsets) per phase into
predicted columns that are compared with tahr's Voigt posteriors by :func:`fit_cloudy`.
An :class:`AbundancePattern` plugs an element-dependent shift (with its own parameters,
priors and derived quantities) into a phase; see :mod:`tahr.cloudy.patterns`.

No module here imports JAX; everything is NumPy/scipy so the grid tools stay light and the
likelihood can run inside plain processes.
"""

from __future__ import annotations

from .abundances import ASPLUND09, CLOUDY_DEFAULT, SolarAbundances, log_ion_fraction
from .assemble import AssemblyReport, assemble_grid
from .derived import log_jeans_length_kpc, log_length_kpc, log_mass_msun, log_pressure_k, rvir_bryan_norman_kpc
from .grid import IonGrid
from .inference import CloudyProblem, CloudyResult, fit_cloudy, summarize
from .interp import GridInterpolator, MultilinearInterpolator, leave_one_out_error
from .io import load_cloudy_result, save_cloudy_result
from .likelihood import LikelihoodTerms
from .model import CloudModel, Phase
from .observations import (
    ComponentObs,
    Detection,
    JointSampleObs,
    LowerLimit,
    Predicted,
    SampleObs,
    SystemObs,
    UpperLimit,
    from_table,
    from_tahr_mcmc,
)
from .parse import OutSummary, read_averages, read_out_summary, read_species_columns
from .patterns import AbundancePattern, BoundPattern
from .runner import check_grid, run_grid, verify_environment
from .species import (
    DEFAULT_ELEMENTS,
    creation_energy_ev,
    element_of,
    from_cloudy,
    ion_name,
    parse_ion,
    sort_by_creation_energy,
    to_cloudy,
)
from .spec import (
    CloudySpec,
    GridAxes,
    GridSpec,
    custom_arange,
    point_from_prefix,
    point_prefix,
    render_input,
)
from .store import grid_root, list_grids, resolve_grid

__all__ = [
    "ASPLUND09", "CLOUDY_DEFAULT", "SolarAbundances", "log_ion_fraction",
    "AssemblyReport", "assemble_grid",
    "log_jeans_length_kpc", "log_length_kpc", "log_mass_msun", "log_pressure_k", "rvir_bryan_norman_kpc",
    "IonGrid",
    "CloudyProblem", "CloudyResult", "fit_cloudy", "summarize",
    "GridInterpolator", "MultilinearInterpolator", "leave_one_out_error",
    "load_cloudy_result", "save_cloudy_result",
    "LikelihoodTerms",
    "CloudModel", "Phase",
    "ComponentObs", "Detection", "JointSampleObs", "LowerLimit", "Predicted", "SampleObs", "SystemObs",
    "UpperLimit", "from_table", "from_tahr_mcmc",
    "OutSummary", "read_averages", "read_out_summary", "read_species_columns",
    "AbundancePattern", "BoundPattern",
    "check_grid", "run_grid", "verify_environment",
    "DEFAULT_ELEMENTS", "creation_energy_ev", "element_of", "from_cloudy", "ion_name", "parse_ion",
    "sort_by_creation_energy", "to_cloudy",
    "CloudySpec", "GridAxes", "GridSpec", "custom_arange", "point_from_prefix", "point_prefix", "render_input",
    "grid_root", "list_grids", "resolve_grid",
]
