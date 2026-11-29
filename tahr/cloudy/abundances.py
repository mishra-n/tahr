"""Solar reference abundances and abundance-ratio helpers.

Cloudy's ``metals X log`` command scales every element heavier than helium by ``10**X``
relative to the abundance set in force, so to turn a grid column density into an
ionization fraction one needs *that* abundance set. Cloudy 22.02's default is its own
``data/abundances/default.abn`` mix (Grevesse & Sauval 2001 with Allende Prieto 2001/2002
C and O and Holweger 2001 N, Ne, Mg, Si, Fe: C 8.39, N 7.93, O 8.69, Ne 8.00, Si 7.54,
Fe 7.45) -- not GASS10 and not Asplund et al. (2009), which the predecessor scripts used
for the same purpose. The assembler therefore parses the "Gas Phase Chemical Composition"
block that every ``.out`` file prints and stores the recovered solar table in the grid
metadata; the tables below are fallbacks and references only.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Mapping

__all__ = [
    "CLOUDY_DEFAULT_LINEAR",
    "CLOUDY_DEFAULT",
    "ASPLUND09",
    "SolarAbundances",
    "parse_composition_block",
    "log_ion_fraction",
    "log_element_column",
]

#: Number abundances relative to hydrogen from Cloudy 22.02 ``data/abundances/default.abn``.
CLOUDY_DEFAULT_LINEAR: Mapping[str, float] = {
    "H": 1.0, "He": 0.100, "Li": 2.04e-9, "Be": 2.63e-11, "B": 6.17e-10, "C": 2.45e-4,
    "N": 8.51e-5, "O": 4.90e-4, "F": 3.02e-8, "Ne": 1.00e-4, "Na": 2.14e-6, "Mg": 3.47e-5,
    "Al": 2.95e-6, "Si": 3.47e-5, "P": 3.20e-7, "S": 1.84e-5, "Cl": 1.91e-7, "Ar": 2.51e-6,
    "K": 1.32e-7, "Ca": 2.29e-6, "Sc": 1.48e-9, "Ti": 1.05e-7, "V": 1.00e-8, "Cr": 4.68e-7,
    "Mn": 2.88e-7, "Fe": 2.82e-5, "Co": 8.32e-8, "Ni": 1.78e-6, "Cu": 1.62e-8, "Zn": 3.98e-8,
}

#: The same table as ``12 + log10(X/H)``.
CLOUDY_DEFAULT: Mapping[str, float] = {
    el: 12.0 + math.log10(v) for el, v in CLOUDY_DEFAULT_LINEAR.items()
}

#: Asplund, Grevesse, Sauval & Scott (2009) photospheric values, ``12 + log10(X/H)``.
ASPLUND09: Mapping[str, float] = {
    "H": 12.00, "He": 10.93, "Li": 1.05, "Be": 1.38, "B": 2.70, "C": 8.43, "N": 7.83,
    "O": 8.69, "F": 4.56, "Ne": 7.93, "Na": 6.24, "Mg": 7.60, "Al": 6.45, "Si": 7.51,
    "P": 5.41, "S": 7.12, "Cl": 5.50, "Ar": 6.40, "K": 5.03, "Ca": 6.34, "Sc": 3.15,
    "Ti": 4.95, "V": 3.93, "Cr": 5.64, "Mn": 5.43, "Fe": 7.50, "Co": 4.99, "Ni": 6.22,
    "Cu": 4.19, "Zn": 4.56,
}

_PAIR_RE = re.compile(r"\b([A-Z][a-z]?)\s*:\s*(-?\d+\.\d+)")
_BLOCK_HEADER = "Gas Phase Chemical Composition"


@dataclass(frozen=True)
class SolarAbundances:
    """A reference abundance table, ``log_eps[el] = 12 + log10(X/H)``."""

    log_eps: Mapping[str, float]
    name: str = "custom"

    def __post_init__(self) -> None:
        object.__setattr__(self, "log_eps", {str(k): float(v) for k, v in dict(self.log_eps).items()})
        if "H" not in self.log_eps:
            raise ValueError("a SolarAbundances table must include H")

    @classmethod
    def cloudy_default(cls) -> "SolarAbundances":
        return cls(CLOUDY_DEFAULT, name="cloudy_default")

    @classmethod
    def asplund09(cls) -> "SolarAbundances":
        return cls(ASPLUND09, name="asplund09")

    @classmethod
    def from_out_text(cls, text: str, *, metals_log: float = 0.0, name: str = "cloudy_out") -> "SolarAbundances":
        """Recover the solar table from a ``.out`` composition block printed at ``metals_log``."""
        block = parse_composition_block(text)
        if not block:
            raise ValueError("no 'Gas Phase Chemical Composition' block found")
        log_eps = {}
        for el, log_x_h in block.items():
            offset = 0.0 if el in ("H", "He") else float(metals_log)
            log_eps[el] = 12.0 + log_x_h - offset
        return cls(log_eps, name=name)

    @property
    def elements(self) -> tuple[str, ...]:
        return tuple(self.log_eps)

    def log_x_over_h(self, element: str) -> float:
        """``log10(X/H)`` for the solar mixture."""
        return self.log_eps[element] - 12.0

    def to_dict(self) -> dict:
        return {"name": self.name, "log_eps": dict(self.log_eps)}

    @classmethod
    def from_dict(cls, d: Mapping) -> "SolarAbundances":
        return cls(d["log_eps"], name=str(d.get("name", "custom")))


def parse_composition_block(text: str) -> dict[str, float]:
    """Parse the ``log10(X/H)`` values Cloudy prints under "Gas Phase Chemical Composition".

    Cloudy prints the abundances *after* the ``metals`` scaling, so the caller subtracts the
    run's metallicity to recover the solar reference (see ``SolarAbundances.from_out_text``).
    Returns an empty dict when the block is absent.
    """
    pos = text.find(_BLOCK_HEADER)
    if pos < 0:
        return {}
    lines = text[pos + len(_BLOCK_HEADER):].splitlines()
    values: dict[str, float] = {}
    started = False
    for line in lines:
        if not line.strip():
            if started:
                break
            continue
        pairs = _PAIR_RE.findall(line)
        if not pairs:
            if started:
                break
            continue
        started = True
        for el, val in pairs:
            values[el] = float(val)
    return values


def log_element_column(
    logNH_total: float, logZ: float, element: str, solar: SolarAbundances
) -> float:
    """``log N(X)`` for a scaled-solar mixture: ``log N_H + log(X/H)_sun + [Z]`` (He, H unscaled)."""
    offset = 0.0 if element in ("H", "He") else logZ
    return logNH_total + solar.log_x_over_h(element) + offset


def log_ion_fraction(
    logN_ion: float, logNH_total: float, logZ: float, element: str, solar: SolarAbundances
) -> float:
    """``log f_ion = log N_ion - log N(X)``; works elementwise on arrays."""
    return logN_ion - log_element_column(logNH_total, logZ, element, solar)
