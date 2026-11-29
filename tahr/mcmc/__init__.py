"""tahr MCMC layer: gradient-free (emcee) posterior sampling with smooth
bounds, per-parameter priors, and ordering constraints; nested-sampling evidence;
and profile-likelihood bounds from a chain."""

from __future__ import annotations

from .api import mcmc_fit
from .controller import ConvergenceConfig
from .nested import NestedResult, nested_fit
from .ordering import ColumnOrder, GenericOrder, OrderedGroup, VelocityOrder
from .parameters import ParamRegistry, build_registry
from .priors import BroadeningPrior, ParamPrior, PriorSpec
from .problem import SamplingProblem, build_problem
from .profile import (
    ExactProfileResult, ProfileResult, SumProfileResult, profile_1d, profile_exact,
    profile_sum,
)
from .result import MCMCResult, physical_samples_summary

__all__ = [
    "mcmc_fit", "MCMCResult", "physical_samples_summary",
    "nested_fit", "NestedResult",
    "build_problem", "SamplingProblem",
    "PriorSpec", "ParamPrior", "BroadeningPrior", "ConvergenceConfig",
    "VelocityOrder", "ColumnOrder", "GenericOrder", "OrderedGroup",
    "build_registry", "ParamRegistry",
    "profile_1d", "ProfileResult", "profile_exact", "ExactProfileResult",
    "profile_sum", "SumProfileResult",
]
