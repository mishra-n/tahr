"""Ion naming for the Cloudy layer.

tahr names ions the spectroscopic way (``"HI"``, ``"CIV"``, ``"NeVIII"``), matching
``tahr/data/lines.csv``. Cloudy's ``save species column density`` labels are element plus
charge (``"H"``, ``"C+3"``, ``"Ne+7"``) and also include molecules (``"CH+"``, ``"H2"``,
``"^13CO"``) and negative ions (``"H-"``), which have no tahr counterpart. This module converts
between the two conventions and orders ions by the energy needed to create them, which is
what the ion "ladder" plots sort by.

Pure Python; ``mendeleev`` is imported lazily because it opens a SQLite database.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterable, Mapping, Sequence

import roman

__all__ = [
    "DEFAULT_ELEMENTS",
    "ELEMENT_Z",
    "parse_ion",
    "ion_name",
    "element_of",
    "stage_of",
    "charge_of",
    "to_cloudy",
    "from_cloudy",
    "is_atomic_ion",
    "atomic_species",
    "creation_energy_ev",
    "sort_by_creation_energy",
]

#: Elements kept by default when assembling a grid (the ones with UV absorption lines).
DEFAULT_ELEMENTS: tuple[str, ...] = (
    "H", "He", "C", "N", "O", "Ne", "Mg", "Al", "Si", "S", "Ar", "Ca", "Fe", "Ni",
)

#: Atomic numbers of the 30 elements Cloudy carries (H to Zn).
ELEMENT_Z: Mapping[str, int] = {
    "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10,
    "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Ar": 18, "K": 19,
    "Ca": 20, "Sc": 21, "Ti": 22, "V": 23, "Cr": 24, "Mn": 25, "Fe": 26, "Co": 27, "Ni": 28,
    "Cu": 29, "Zn": 30,
}

_ION_RE = re.compile(r"^([A-Z][a-z]?)([IVXLC]+)$")
_CLOUDY_RE = re.compile(r"^([A-Z][a-z]?)(?:\+(\d*))?$")


def parse_ion(name: str) -> tuple[str, int]:
    """``"CIV"`` -> ``("C", 4)``. Raises ``ValueError`` for anything that is not ``ElementROMAN``."""
    m = _ION_RE.match(str(name).strip())
    if m is None:
        raise ValueError(f"not a tahr ion name: {name!r} (expected e.g. 'HI', 'CIV', 'NeVIII')")
    element, numeral = m.group(1), m.group(2)
    if element not in ELEMENT_Z:
        raise ValueError(f"unknown element {element!r} in ion name {name!r}")
    try:
        stage = int(roman.fromRoman(numeral))
    except roman.InvalidRomanNumeralError as exc:  # pragma: no cover - regex already filters
        raise ValueError(f"bad ionization stage {numeral!r} in {name!r}") from exc
    if stage < 1 or stage > ELEMENT_Z[element] + 1:
        raise ValueError(f"ionization stage {stage} impossible for {element} in {name!r}")
    return element, stage


def ion_name(element: str, stage: int) -> str:
    """``("C", 4)`` -> ``"CIV"``."""
    if element not in ELEMENT_Z:
        raise ValueError(f"unknown element {element!r}")
    if stage < 1 or stage > ELEMENT_Z[element] + 1:
        raise ValueError(f"ionization stage {stage} impossible for {element}")
    return f"{element}{roman.toRoman(int(stage))}"


def element_of(ion: str) -> str:
    """Element symbol of an ion name: ``"SiIII"`` -> ``"Si"``.

    Parameters
    ----------
    ion : str
        Element plus Roman-numeral stage, e.g. ``"HI"``, ``"CIV"``.

    Returns
    -------
    str
        The element symbol.

    Raises
    ------
    ValueError
        If ``ion`` is not an ion name of that form (see :func:`parse_ion`).
    """
    return parse_ion(ion)[0]


def stage_of(ion: str) -> int:
    """Spectroscopic stage: 1 for neutral (``HI``), 4 for ``CIV``."""
    return parse_ion(ion)[1]


def charge_of(ion: str) -> int:
    """Net charge: 0 for ``HI``, 3 for ``CIV``."""
    return parse_ion(ion)[1] - 1


def to_cloudy(ion: str) -> str:
    """tahr ion name -> Cloudy species label (``"CIV"`` -> ``"C+3"``, ``"CII"`` -> ``"C+"``)."""
    element, stage = parse_ion(ion)
    charge = stage - 1
    if charge == 0:
        return element
    if charge == 1:
        return f"{element}+"
    return f"{element}+{charge}"


def from_cloudy(label: str) -> str | None:
    """Cloudy species label -> tahr ion name, or ``None`` for molecules and negative ions.

    ``"H"`` -> ``"HI"``, ``"H+"`` -> ``"HII"``, ``"Ne+7"`` -> ``"NeVIII"``; ``"H2"``, ``"CH+"``,
    ``"H-"``, ``"^13CO"`` -> ``None``.
    """
    m = _CLOUDY_RE.match(str(label).strip())
    if m is None:
        return None
    element, charge = m.group(1), m.group(2)
    if element not in ELEMENT_Z:
        return None
    if charge is None:
        stage = 1
    elif charge == "":
        stage = 2
    else:
        stage = int(charge) + 1
    if stage > ELEMENT_Z[element] + 1:
        return None
    return ion_name(element, stage)


def is_atomic_ion(label: str) -> bool:
    """True when a Cloudy species label is a bare atom or atomic ion."""
    return from_cloudy(label) is not None


def atomic_species(
    labels: Iterable[str], elements: Sequence[str] = DEFAULT_ELEMENTS
) -> dict[str, str]:
    """Map tahr ion name -> Cloudy label for every atomic ion of ``elements`` in ``labels``.

    The result is ordered by the position of the element in ``elements`` and then by stage,
    which is the species order used in assembled grids.
    """
    order = {el: i for i, el in enumerate(elements)}
    found: dict[str, str] = {}
    for label in labels:
        ion = from_cloudy(label)
        if ion is None:
            continue
        element, _ = parse_ion(ion)
        if element in order:
            found[ion] = label
    return dict(sorted(found.items(), key=lambda kv: (order[parse_ion(kv[0])[0]], parse_ion(kv[0])[1])))


@lru_cache(maxsize=None)
def creation_energy_ev(ion: str) -> float:
    """Energy (eV) needed to create the ion from the previous stage; 0 for neutrals.

    Used to order ions (:func:`sort_by_creation_energy`). Values come from
    :mod:`mendeleev`, imported on first use; results are cached.

    Parameters
    ----------
    ion : str
        Ion name, e.g. ``"CIV"``.

    Returns
    -------
    float
        The ionization energy of stage ``k - 1`` for an ion of stage ``k`` (C III -> C IV
        for ``"CIV"``), in eV; 0.0 for a neutral.

    Raises
    ------
    ValueError
        If ``ion`` is not an ion name (see :func:`parse_ion`).
    KeyError
        If mendeleev has no ionization energy for that stage.

    Notes
    -----
    ``mendeleev.element(el).ionenergies`` is keyed by 1-based stage, so the energy to make
    stage ``k`` (charge ``k-1``) from stage ``k-1`` is ``ionenergies[k-1]``.
    """
    element, stage = parse_ion(ion)
    if stage == 1:
        return 0.0
    from mendeleev import element as _element  # lazy: opens the mendeleev SQLite database

    energies = _element(element).ionenergies
    key = stage - 1
    if key not in energies:
        raise KeyError(f"mendeleev has no ionization energy for {ion} (stage {stage})")
    return float(energies[key])


def sort_by_creation_energy(ions: Iterable[str]) -> list[str]:
    """Sort ion names by creation energy (neutral hydrogen first), ties broken alphabetically."""
    return sorted(ions, key=lambda ion: (creation_energy_ev(ion), ion))
