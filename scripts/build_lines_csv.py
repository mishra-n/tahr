"""Build tahr/data/lines.csv from tahr/data/atom.npy.

Run this once at package preparation time. The resulting CSV is shipped with the
package and loaded at import time by :mod:`tahr.atomic`. atom.npy itself remains
on disk only for users who want to regenerate or extend the table.

The temp-name → atom.npy mapping is:

- HI Lyman series (15 transitions): LyA..LyO map to HI[0]..HI[14] (decreasing
  wavelength order, which is how atom.npy stores them).
- Singletons (HeI, CIII, SiIII, NIII, PII, FeIII): just the ion name, mapped to
  the first row for that ion. AlII appears in the spec as "AlII_1" with the
  suffix; we emit both that and the plain "AlII" alias so user code can use
  either.
- All other species (with multiple usable transitions): "<Ion>_N" where N is
  the 1-based index into atom.npy's rows for that ion.

Element symbol is extracted from the ion name by stripping the trailing
Roman-numeral suffix. Element mass is looked up via :mod:`mendeleev`.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np
from mendeleev import element

REPO_ROOT = Path(__file__).resolve().parent.parent
ATOM_NPY = REPO_ROOT / "tahr" / "data" / "atom.npy"
LINES_CSV = REPO_ROOT / "tahr" / "data" / "lines.csv"

# Per the spec §6.2: the catalog of tempnames the legacy package shipped.
# (ion_name_in_atom_npy, count, suffix_pattern)
#   suffix_pattern = "_N" means emit "<ion>_1", "<ion>_2", ... up to count
#   suffix_pattern = "" means single name, no suffix
TEMPNAME_TABLE = [
    # Special: HI Lyman series → LyA..LyO
    ("HI", 15, "Ly"),
    # Singletons
    ("HeI", 1, ""),
    ("CIII", 1, ""),
    ("SiIII", 1, ""),
    ("NIII", 1, ""),
    ("PII", 1, ""),
    ("FeIII", 1, ""),
    # Multiplets
    ("OI", 3, "_N"),
    ("OII", 3, "_N"),
    ("OIII", 2, "_N"),
    ("OIV", 2, "_N"),
    ("OVI", 2, "_N"),
    ("CII", 4, "_N"),
    ("CIV", 2, "_N"),
    ("SI", 2, "_N"),
    ("SII", 5, "_N"),
    ("SIII", 2, "_N"),
    ("SIV", 3, "_N"),
    ("SV", 1, "_N"),
    ("SiII", 7, "_N"),
    ("SiIV", 2, "_N"),
    ("NI", 3, "_N"),
    ("NII", 2, "_N"),
    ("NIV", 2, "_N"),
    ("NV", 2, "_N"),
    ("NeVIII", 2, "_N"),
    ("NiII", 3, "_N"),
    # FeII: all 30 transitions in atom.npy. The FUV multiplet (FeII_12 = 1608.45 Å,
    # FeII_15 = 1144.94 Å) is needed by low-redshift neutral-gas fits; the legacy
    # package only shipped the NUV nine, so earlier lines.csv stopped at FeII_9.
    ("FeII", 30, "_N"),
    ("AlII", 1, "_N"),
    # Optical resonance doublets — Na I D and Ca II H&K — for joint UV+optical fits.
    ("NaI", 2, "_N"),
    ("CaII", 2, "_N"),
]

# Lyman-series tempname suffixes match the legacy convention exactly.
# CAUTION: positions 3 and 4 (the 3rd and 4th transitions) are labeled "D" and "G"
# respectively in the legacy — NOT in Greek-alphabet order. So:
#   LyD → 972.54 Å (physically gamma, the 3rd transition)
#   LyG → 949.74 Å (physically delta, the 4th transition)
# Everything else follows the standard Greek-letter initial: A=α, B=β, E=ε, Z=ζ,
# H=η, T=θ, I=ι, K=κ, L=λ, M=μ, N=ν, X=ξ, O=ο. See data/line_info.py in the
# legacy package for confirmation.
LYMAN_LETTERS = "ABDGEZHTIKLMNXO"


def split_element_symbol(ion_name: str) -> str:
    """Extract element symbol by stripping the Roman-numeral suffix from an ion name.

    Examples: "HI" → "H", "OVI" → "O", "SiIV" → "Si", "NeVIII" → "Ne".
    """
    match = re.match(r"^([A-Z][a-z]?)([IVX]+)$", ion_name)
    if not match:
        raise ValueError(f"Cannot parse element from ion name {ion_name!r}")
    return match.group(1)


def build_rows() -> list[dict]:
    arr = np.load(ATOM_NPY, allow_pickle=True)
    by_ion: dict[str, np.ndarray] = {}
    rows: list[dict] = []

    for ion_bytes in arr["name"]:
        ion_str = (
            ion_bytes.decode("ascii") if isinstance(ion_bytes, (bytes, np.bytes_)) else str(ion_bytes)
        )
        if ion_str not in by_ion:
            by_ion[ion_str] = arr[arr["name"] == ion_bytes]

    for ion_name, count, suffix_pattern in TEMPNAME_TABLE:
        if ion_name not in by_ion:
            raise KeyError(f"{ion_name!r} not present in atom.npy")
        ion_rows = by_ion[ion_name]
        if len(ion_rows) < count:
            raise ValueError(
                f"atom.npy has only {len(ion_rows)} rows for {ion_name!r} but {count} requested"
            )
        elem_symbol = split_element_symbol(ion_name)
        mass_amu = float(element(elem_symbol).atomic_weight)

        for i in range(count):
            row = ion_rows[i]
            if suffix_pattern == "Ly":
                tempname = "Ly" + LYMAN_LETTERS[i]
            elif suffix_pattern == "_N":
                tempname = f"{ion_name}_{i + 1}"
            elif suffix_pattern == "":
                tempname = ion_name
            else:
                raise ValueError(f"unknown suffix pattern {suffix_pattern!r}")

            rows.append(
                {
                    "tempname": tempname,
                    "ion": ion_name,
                    "element_symbol": elem_symbol,
                    "lam0_aa": float(row["wave"]),
                    "gamma_hz": float(row["Gamma"]),
                    "f": float(row["f"]),
                    "mass_amu": mass_amu,
                }
            )
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["tempname", "ion", "element_symbol", "lam0_aa", "gamma_hz", "f", "mass_amu"]
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    rows = build_rows()
    write_csv(rows, LINES_CSV)
    print(f"Wrote {len(rows)} rows to {LINES_CSV}")
    # Sanity print
    by_tempname = {r["tempname"]: r for r in rows}
    for sample in ["LyA", "LyB", "OVI_1", "OVI_2", "CIV_1", "CIII", "FeII_1", "FeII_9", "AlII_1"]:
        if sample in by_tempname:
            r = by_tempname[sample]
            print(
                f"  {sample}: ion={r['ion']:6s} wave={r['lam0_aa']:9.4f} "
                f"f={r['f']:7.4f} gamma={r['gamma_hz']:.3e} m={r['mass_amu']:.3f}"
            )


if __name__ == "__main__":
    main()
