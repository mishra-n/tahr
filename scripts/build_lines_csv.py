"""Build ``tahr/data/lines.csv`` and ``tahr/data/aliases/greek_lyman.csv``.

Run this at package preparation time; :mod:`tahr.atomic` loads the two files at import.

Rows are taken from ``tahr/data/atom.npy``, selected by the explicit ``(ion, wavelength)``
list :data:`LINES` in catalog order. A few rows do not come from atom.npy as stored:
:data:`OVERRIDES` gives the values that replace them.

Line names
----------
Every line is named ``<Ion>_<wavelength>``: the rest wavelength in Angstrom truncated to an
integer (``HI_1215``, ``CIV_1548``, ``OVI_1031``). Where two lines of the same ion would
get the same name, each of them carries the shortest decimal expansion that separates them,
truncated rather than rounded (``HI_915.8`` and ``HI_915.3``); two decimals are used where
one is not enough.

Published names never change. The names already in ``lines.csv`` are kept for the rows that
are still selected, and the rule is applied only to new rows: a new row that collides with
an existing name takes the decimals, and the existing row keeps its name. Pass
``--rename-all`` to recompute every name from the rule instead.

Element masses (``mass_amu``) are frozen in :data:`MASS_AMU` so that a rebuild never changes
them.

The Greek-letter names of the Lyman series (``LyA`` = Ly-alpha = ``HI_1215``, ``LyB``,
``LyG`` = Ly-gamma = ``HI_972``, ``LyD`` = Ly-delta = ``HI_949``, ...) are written to
``tahr/data/aliases/greek_lyman.csv``.
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from decimal import ROUND_DOWN, Decimal
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
ATOM_NPY = REPO_ROOT / "tahr" / "data" / "atom.npy"
LINES_CSV = REPO_ROOT / "tahr" / "data" / "lines.csv"
GREEK_CSV = REPO_ROOT / "tahr" / "data" / "aliases" / "greek_lyman.csv"

FIELDS = ["tempname", "ion", "element_symbol", "lam0_aa", "gamma_hz", "f", "mass_amu"]
ALIAS_FIELDS = ["alias", "tempname", "status", "note"]

# (ion, rest wavelengths as written in lines.csv), in catalog order. Each wavelength selects
# the atom.npy row of that ion within MATCH_TOL_AA of it.
LINES = [
    ("HI", (
        "1215.6701", "1025.7223", "972.5368", "949.7431", "937.8035", "930.7483", "926.2257",
        "923.1504", "920.9631", "919.3514", "918.1294", "917.1806", "916.429", "915.824",
        "915.329",)),
    ("HeI", ("584.334",)),
    ("CIII", ("977.0201",)),
    ("SiIII", ("1206.5",)),
    ("NIII", ("989.799",)),
    ("PII", ("1532.533",)),
    ("FeIII", ("1214.562",)),
    ("OI", ("1355.5977", "1302.1685", "1039.2304")),
    ("OII", ("539.0861", "539.5489", "539.8544")),
    ("OIII", ("832.927", "702.332")),
    ("OIV", ("553.329", "554.076")),
    ("OVI", ("1031.9261", "1037.6167")),
    ("CII", ("1334.5323", "1036.3367", "903.9616", "903.6235")),
    ("CIV", ("1548.2049", "1550.77845")),
    ("SI", ("1807.3113", "1473.9943")),
    ("SII", ("1259.519", "1253.811", "1250.584", "912.735", "910.484")),
    ("SIII", ("1190.203", "1012.495")),
    ("SIV", ("1062.664", "809.659", "748.397")),
    ("SV", ("786.48",)),
    ("SiII", (
        "2335.123", "1808.01288", "1526.70698", "1304.3702", "1260.4221", "1193.2897",
        "1190.4158",)),
    ("SiIV", ("1393.76018", "1402.77291")),
    ("NI", ("1200.7098", "1200.2233", "1199.5496")),
    ("NII", ("1083.9937", "915.6131")),
    ("NIV", ("765.147", "569.045")),
    ("NV", ("1238.821", "1242.804")),
    ("NeVIII", ("780.324", "770.409")),
    ("NiII", (
        "1751.9157", "1741.5531", "1709.6042", "1454.842", "1393.324", "1370.132", "1317.217",)),
    ("FeII", (
        "2600.1724835", "2586.6495659", "2382.7641781", "2374.4603294", "2367.5895925",
        "2344.2129601", "2260.7805", "2234.4472", "2249.8768", "1901.773", "1611.20034",
        "1608.45085", "1588.6876", "1260.533", "1144.9379", "1143.226", "1142.3656", "1133.6654",
        "1127.0984", "1125.4477", "1121.9748", "1112.048", "1106.3596", "1096.8769", "1083.4204",
        "1081.8748", "1063.9718", "1063.1764", "1062.1517", "1055.2617",)),
    ("AlII", ("1670.7886",)),
    ("NaI", ("5891.5833", "5897.5581")),
    ("CaII", ("3934.775", "3969.5901")),
    ("MgII", ("1239.9253", "1240.3947")),
    ("TiII", ("3384.7304",)),
    ("CaI", ("4227.9179",)),
    ("MgII", ("2796.35427", "2803.53149")),
    ("MgI", ("2852.96328",)),
    ("MnII", ("2576.877", "2594.499", "2606.462")),
    ("TiII", ("3073.8633", "3242.9184")),
    ("NaI", ("3303.369", "3303.978")),
    ("FeI", ("3720.9928",)),
]
MATCH_TOL_AA = 1e-3

# Values that replace the atom.npy ones for a selected row, keyed like LINES.
OVERRIDES = {
    ("CaI", "4227.9179"): {"lam0_aa": 4227.9179, "f": 1.75, "gamma_hz": 218000000.0},
    ("MgII", "2796.35427"): {"lam0_aa": 2796.35427},
    ("MgII", "2803.53149"): {"lam0_aa": 2803.53149},
}

# Standard atomic weights (amu), frozen.
MASS_AMU = {
    "H": 1.008, "He": 4.002602, "C": 12.011, "N": 14.007, "O": 15.999, "Ne": 20.1797,
    "Na": 22.98976928, "Mg": 24.305, "Al": 26.9815385, "Si": 28.085, "P": 30.973761998,
    "S": 32.06, "Ca": 40.078, "Ti": 47.867, "Mn": 54.938044, "Fe": 55.845, "Ni": 58.6934,
}

# Lyman series, longest wavelength first: alias letter and Greek name of each transition.
GREEK_LYMAN = [
    ("A", "alpha"), ("B", "beta"), ("G", "gamma"), ("D", "delta"), ("E", "epsilon"),
    ("Z", "zeta"), ("H", "eta"), ("T", "theta"), ("I", "iota"), ("K", "kappa"),
    ("L", "lambda"), ("M", "mu"), ("N", "nu"), ("X", "xi"), ("O", "omicron"),
]

MAX_DECIMALS = 2


def split_element_symbol(ion_name: str) -> str:
    """Element symbol of an ion name: ``"HI"`` -> ``"H"``, ``"SiIV"`` -> ``"Si"``."""
    match = re.match(r"^([A-Z][a-z]?)([IVX]+)$", ion_name)
    if not match:
        raise ValueError(f"Cannot parse element from ion name {ion_name!r}")
    return match.group(1)


def truncate(wavelength: str, decimals: int) -> str:
    """``wavelength`` (a decimal string) truncated, not rounded, to ``decimals`` places."""
    return str(Decimal(wavelength).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_DOWN))


def assign_names(rows, frozen=None) -> list[str]:
    """Line names for ``rows`` (dicts with ``ion`` and ``lam0_aa`` decimal strings).

    ``frozen`` maps ``(ion, lam0_aa)`` to a name that must be kept. The other rows are named
    ``<Ion>_<int(wavelength)>``; where several lines of one ion share that integer, every
    row that is not frozen takes the fewest decimals (truncated) that make the group's
    wavelengths distinct.
    """
    frozen = dict(frozen or {})
    groups: dict[tuple, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        groups[(r["ion"], truncate(r["lam0_aa"], 0))].append(i)
    names = [""] * len(rows)
    for (ion, whole), idx in groups.items():
        decimals = 0
        if len(idx) > 1:
            for decimals in range(1, MAX_DECIMALS + 1):
                cut = [truncate(rows[i]["lam0_aa"], decimals) for i in idx]
                if len(set(cut)) == len(cut):
                    break
            else:
                raise ValueError(f"{ion} lines {[rows[i]['lam0_aa'] for i in idx]} need more "
                                 f"than {MAX_DECIMALS} decimals to be told apart")
        for i in idx:
            key = (ion, rows[i]["lam0_aa"])
            names[i] = frozen.get(key) or f"{ion}_{truncate(rows[i]['lam0_aa'], decimals)}"
    dups = sorted({n for n in names if names.count(n) > 1})
    if dups:
        raise ValueError(f"line names are not unique: {dups}")
    return names


def _fmt(value: float) -> str:
    return repr(float(value))


def build_rows(atom_npy: Path = ATOM_NPY) -> list[dict]:
    """Catalog rows (without names) in :data:`LINES` order, values as written to the CSV."""
    arr = np.load(atom_npy, allow_pickle=True)
    ions = np.array([n.decode("ascii") if isinstance(n, bytes) else str(n) for n in arr["name"]])
    rows: list[dict] = []
    for ion, wavelengths in LINES:
        ion_rows = arr[ions == ion]
        if not len(ion_rows):
            raise KeyError(f"{ion!r} not present in {atom_npy.name}")
        element = split_element_symbol(ion)
        for lam in wavelengths:
            hit = np.flatnonzero(np.abs(ion_rows["wave"] - float(lam)) < MATCH_TOL_AA)
            if len(hit) != 1:
                raise ValueError(f"{ion} {lam}: {len(hit)} rows of {atom_npy.name} match")
            src = ion_rows[hit[0]]
            vals = {"lam0_aa": float(src["wave"]), "gamma_hz": float(src["Gamma"]),
                    "f": float(src["f"])}
            vals.update(OVERRIDES.get((ion, lam), {}))
            rows.append({"ion": ion, "element_symbol": element,
                         "lam0_aa": _fmt(vals["lam0_aa"]), "gamma_hz": _fmt(vals["gamma_hz"]),
                         "f": _fmt(vals["f"]), "mass_amu": _fmt(MASS_AMU[element])})
    return rows


def read_existing_names(path: Path = LINES_CSV) -> dict[tuple, str]:
    """``(ion, lam0_aa) -> tempname`` from a committed catalog, or ``{}`` if there is none."""
    if not path.exists():
        return {}
    with open(path, newline="") as fh:
        return {(r["ion"], r["lam0_aa"]): r["tempname"] for r in csv.DictReader(fh)}


def greek_rows(catalog_rows: list[dict]) -> list[dict]:
    """``greek_lyman.csv`` rows: Greek-letter alias -> canonical H I name, in physical order."""
    hi = sorted((r for r in catalog_rows if r["ion"] == "HI"),
                key=lambda r: Decimal(r["lam0_aa"]), reverse=True)
    if len(hi) < len(GREEK_LYMAN):
        raise ValueError(f"catalog has {len(hi)} H I lines, the Greek names need {len(GREEK_LYMAN)}")
    out = []
    for n, ((letter, greek), row) in enumerate(zip(GREEK_LYMAN, hi), start=2):
        out.append({"alias": f"Ly{letter}", "tempname": row["tempname"], "status": "ok",
                    "note": f"Lyman {greek} (n={n}-1)"})
    return out


def write_csv(rows: list[dict], path: Path, fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build(*, rename_all: bool = False, existing: Path = LINES_CSV) -> tuple[list[dict], list[dict]]:
    """The catalog rows and the Greek alias rows, without writing anything."""
    rows = build_rows()
    frozen = {} if rename_all else read_existing_names(existing)
    for row, name in zip(rows, assign_names(rows, frozen)):
        row["tempname"] = name
    return rows, greek_rows(rows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rename-all", action="store_true",
                    help="recompute every name from the rule instead of keeping published names")
    ap.add_argument("--lines-out", type=Path, default=LINES_CSV)
    ap.add_argument("--greek-out", type=Path, default=GREEK_CSV)
    args = ap.parse_args(argv)
    rows, greek = build(rename_all=args.rename_all)
    write_csv(rows, args.lines_out, FIELDS)
    write_csv(greek, args.greek_out, ALIAS_FIELDS)
    print(f"Wrote {len(rows)} rows to {args.lines_out} and {len(greek)} to {args.greek_out}")


if __name__ == "__main__":
    main()
