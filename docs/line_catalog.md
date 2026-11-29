# Line catalog

Every transition tahr can model comes from one table, `tahr/data/lines.csv`, loaded at
import as `tahr.CATALOG`. Models, windows and LSFs refer to transitions by name.

## Names

A transition's name is `<Ion>_<wavelength>`: the ion in spectroscopic notation without a
space, and the vacuum rest wavelength in Å **truncated** (not rounded) to an integer, for
example `HI_1215`, `CIV_1548`, `SiII_1260`, `OVI_1031`, `MgII_2796`. When two lines of the
same ion would get the same name, both carry the shortest decimal expansion that separates
them, again truncated: `NI_1200.7` and `NI_1200.2`, `HI_915.8` and `HI_915.3`. Once
published a name does not change: a line added later that collides with an existing one
takes the decimals, and the existing name stays.

```python
from tahr import CATALOG

ref = CATALOG.lookup("CIV_1548")
ref.ion, ref.lam0_aa, ref.f, ref.gamma_hz, ref.mass_amu
"OVI_1031" in CATALOG              # True
CATALOG.canonical("LyB")           # 'HI_1025'
CATALOG.df.head()                  # the whole table as a pandas DataFrame
```

`lookup` returns a `LineRef` (`tempname`, `ion`, `element_symbol`, `lam0_aa`, `gamma_hz`,
`f`, `mass_amu`); an unknown name raises a `KeyError` that lists similar names.
`LineRef.tempname` is always the canonical name, whatever name was looked up.

## Lyman-series aliases

The Greek names of the H I Lyman series are accepted as aliases everywhere a name is
(absorbers, windows, LSFs, plots), and resolve to the canonical names:

| Alias | Canonical | Alias | Canonical | Alias | Canonical |
|---|---|---|---|---|---|
| `LyA` (α) | `HI_1215` | `LyZ` (ζ) | `HI_930` | `LyL` (λ) | `HI_918` |
| `LyB` (β) | `HI_1025` | `LyH` (η) | `HI_926` | `LyM` (μ) | `HI_917` |
| `LyG` (γ) | `HI_972` | `LyT` (θ) | `HI_923` | `LyN` (ν) | `HI_916` |
| `LyD` (δ) | `HI_949` | `LyI` (ι) | `HI_920` | `LyX` (ξ) | `HI_915.8` |
| `LyE` (ε) | `HI_937` | `LyK` (κ) | `HI_919` | `LyO` (ο) | `HI_915.3` |

Code and saved configurations should use the canonical names; results always report them.
`CATALOG.aliases` lists every alias with its canonical name. The aliases come from the
tables in `tahr/data/aliases/` (columns `alias,tempname,status,note`).

## Adding transitions

```python
CATALOG.extend([{"tempname": "ArI_1048", "ion": "ArI", "element_symbol": "Ar",
                 "lam0_aa": 1048.2199, "gamma_hz": 4.94e8, "f": 0.263, "mass_amu": 39.948}])
```

`LineCatalog.extend(rows)` adds your own transitions to the catalog in place; `rows` is a
DataFrame or a list of mappings with the columns of `lines.csv`. Follow the naming rule
above. A row that repeats an existing transition under its own name is skipped, and a name
that already denotes a different transition is an error. Everything built from `CATALOG`
afterwards sees the new lines. `build_voigt_absorber`, `LineWindowSet` and the
LSF builders take a `catalog=` argument when you keep a separate catalog. The catalog's
atomic data (wavelengths, oscillator strengths, damping constants) are those of the bundled
table; check the values that matter for your analysis against your preferred compilation.

## The bundled transitions

| Name | Ion | λ₀ (Å, vacuum) | f | Γ (s⁻¹) |
|---|---|---|---|---|
| `HI_1215` | HI | 1215.6701 | 0.4164 | 6.26e+08 |
| `HI_1025` | HI | 1025.7223 | 0.07912 | 1.9e+08 |
| `HI_972` | HI | 972.5368 | 0.029 | 8.13e+07 |
| `HI_949` | HI | 949.7431 | 0.01394 | 4.2e+07 |
| `HI_937` | HI | 937.8035 | 0.007799 | 2.45e+07 |
| `HI_930` | HI | 930.7483 | 0.004814 | 1.24e+07 |
| `HI_926` | HI | 926.2257 | 0.003183 | 8.26e+06 |
| `HI_923` | HI | 923.1504 | 0.002216 | 5.78e+06 |
| `HI_920` | HI | 920.9631 | 0.001605 | 4.21e+06 |
| `HI_919` | HI | 919.3514 | 0.0012 | 3.16e+06 |
| `HI_918` | HI | 918.1294 | 0.000921 | 2.43e+06 |
| `HI_917` | HI | 917.1806 | 0.0007226 | 1.91e+06 |
| `HI_916` | HI | 916.4290 | 0.000577 | 1.53e+06 |
| `HI_915.8` | HI | 915.8240 | 0.000469 | 1.24e+06 |
| `HI_915.3` | HI | 915.3290 | 0.000386 | 1.02e+06 |
| `HeI_584` | HeI | 584.3340 | 0.276 | 2e+08 |
| `CIII_977` | CIII | 977.0201 | 0.757 | 1.76e+09 |
| `SiIII_1206` | SiIII | 1206.5000 | 1.63 | 2.48e+09 |
| `NIII_989` | NIII | 989.7990 | 0.123 | 5e+08 |
| `PII_1532` | PII | 1532.5330 | 0.00303 | 4.77e+06 |
| `FeIII_1214` | FeIII | 1214.5620 | 0.000239 | 1.39e+06 |
| `OI_1355` | OI | 1355.5977 | 1.16e-06 | 5.56e+03 |
| `OI_1302` | OI | 1302.1685 | 0.048 | 5.65e+08 |
| `OI_1039` | OI | 1039.2304 | 0.00907 | 1.87e+08 |
| `OII_539.0` | OII | 539.0861 | 0.0642 | 1e+08 |
| `OII_539.5` | OII | 539.5489 | 0.0428 | 1e+08 |
| `OII_539.8` | OII | 539.8544 | 0.0214 | 1e+08 |
| `OIII_832` | OIII | 832.9270 | 0.107 | 2e+08 |
| `OIII_702` | OIII | 702.3320 | 0.137 | 2e+08 |
| `OIV_553` | OIV | 553.3290 | 0.112 | 1e+08 |
| `OIV_554` | OIV | 554.0760 | 0.224 | 1e+08 |
| `OVI_1031` | OVI | 1031.9261 | 0.1325 | 4.15e+08 |
| `OVI_1037` | OVI | 1037.6167 | 0.0658 | 4.08e+08 |
| `CII_1334` | CII | 1334.5323 | 0.1278 | 2.88e+08 |
| `CII_1036` | CII | 1036.3367 | 0.118 | 2.2e+09 |
| `CII_903.9` | CII | 903.9616 | 0.336 | 1e+08 |
| `CII_903.6` | CII | 903.6235 | 0.168 | 1e+08 |
| `CIV_1548` | CIV | 1548.2049 | 0.1899 | 2.64e+08 |
| `CIV_1550` | CIV | 1550.7785 | 0.09475 | 2.63e+08 |
| `SI_1807` | SI | 1807.3113 | 0.0905 | 5.33e+08 |
| `SI_1473` | SI | 1473.9943 | 0.0828 | 1.82e+08 |
| `SII_1259` | SII | 1259.5190 | 0.0166 | 4.65e+07 |
| `SII_1253` | SII | 1253.8110 | 0.0109 | 4.62e+07 |
| `SII_1250` | SII | 1250.5840 | 0.00543 | 4.63e+07 |
| `SII_912` | SII | 912.7350 | 0.0653 | 1e+08 |
| `SII_910` | SII | 910.4840 | 0.132 | 1e+08 |
| `SIII_1190` | SIII | 1190.2030 | 0.0237 | 6.65e+07 |
| `SIII_1012` | SIII | 1012.4950 | 0.0438 | 2.81e+08 |
| `SIV_1062` | SIV | 1062.6640 | 0.0494 | 1.69e+08 |
| `SIV_809` | SIV | 809.6590 | 0.118 | 1e+08 |
| `SIV_748` | SIV | 748.3970 | 0.459 | 1e+08 |
| `SV_786` | SV | 786.4800 | 1.36 | 1e+08 |
| `SiII_2335` | SiII | 2335.1230 | 4.25e-06 | 9.61e+03 |
| `SiII_1808` | SiII | 1808.0129 | 0.00208 | 2.38e+06 |
| `SiII_1526` | SiII | 1526.7070 | 0.133 | 1.13e+09 |
| `SiII_1304` | SiII | 1304.3702 | 0.0863 | 1.01e+09 |
| `SiII_1260` | SiII | 1260.4221 | 1.18 | 2.95e+09 |
| `SiII_1193` | SiII | 1193.2897 | 0.582 | 4.07e+09 |
| `SiII_1190` | SiII | 1190.4158 | 0.292 | 4.08e+09 |
| `SiIV_1393` | SiIV | 1393.7602 | 0.513 | 8.8e+08 |
| `SiIV_1402` | SiIV | 1402.7729 | 0.254 | 8.62e+08 |
| `NI_1200.7` | NI | 1200.7098 | 0.0432 | 4e+08 |
| `NI_1200.2` | NI | 1200.2233 | 0.0869 | 4.02e+08 |
| `NI_1199` | NI | 1199.5496 | 0.132 | 4.07e+08 |
| `NII_1083` | NII | 1083.9937 | 0.111 | 3.74e+08 |
| `NII_915` | NII | 915.6131 | 0.159 | 1.27e+09 |
| `NIV_765` | NIV | 765.1470 | 0.611 | 1e+08 |
| `NIV_569` | NIV | 569.0450 | 0.114 | 1e+08 |
| `NV_1238` | NV | 1238.8210 | 0.156 | 3.39e+08 |
| `NV_1242` | NV | 1242.8040 | 0.077 | 3.36e+08 |
| `NeVIII_780` | NeVIII | 780.3240 | 0.0505 | 1e+08 |
| `NeVIII_770` | NeVIII | 770.4090 | 0.103 | 1e+08 |
| `NiII_1751` | NiII | 1751.9157 | 0.0277 | 3.7e+08 |
| `NiII_1741` | NiII | 1741.5531 | 0.0427 | 5e+08 |
| `NiII_1709` | NiII | 1709.6042 | 0.0324 | 4.35e+08 |
| `NiII_1454` | NiII | 1454.8420 | 0.0323 | 1.02e+08 |
| `NiII_1393` | NiII | 1393.3240 | 0.02222 | 3.47e+07 |
| `NiII_1370` | NiII | 1370.1320 | 0.0769 | 4.1e+08 |
| `NiII_1317` | NiII | 1317.2170 | 0.146 | 4.2e+08 |
| `FeII_2600` | FeII | 2600.1725 | 0.2394 | 2.7e+08 |
| `FeII_2586` | FeII | 2586.6496 | 0.06913 | 2.72e+08 |
| `FeII_2382` | FeII | 2382.7642 | 0.32 | 3.13e+08 |
| `FeII_2374` | FeII | 2374.4603 | 0.0313 | 3.09e+08 |
| `FeII_2367` | FeII | 2367.5896 | 2.16e-05 | 3.07e+08 |
| `FeII_2344` | FeII | 2344.2130 | 0.1142 | 2.68e+08 |
| `FeII_2260` | FeII | 2260.7805 | 0.00244 | 2.58e+08 |
| `FeII_2234` | FeII | 2234.4472 | 2.52e-05 | 2.75e+08 |
| `FeII_2249` | FeII | 2249.8768 | 0.001821 | 3.31e+08 |
| `FeII_1901` | FeII | 1901.7730 | 7e-05 | 1.61e+05 |
| `FeII_1611` | FeII | 1611.2003 | 0.00138 | 2.86e+08 |
| `FeII_1608` | FeII | 1608.4508 | 0.0577 | 2.74e+08 |
| `FeII_1588` | FeII | 1588.6876 | 0.000148 | 4.89e+05 |
| `FeII_1260` | FeII | 1260.5330 | 0.024 | 1.26e+08 |
| `FeII_1144` | FeII | 1144.9379 | 0.083 | 3.52e+08 |
| `FeII_1143` | FeII | 1143.2260 | 0.0192 | 9.81e+07 |
| `FeII_1142` | FeII | 1142.3656 | 0.00401 | 2.56e+07 |
| `FeII_1133` | FeII | 1133.6654 | 0.00472 | 3.06e+07 |
| `FeII_1127` | FeII | 1127.0984 | 0.00112 | 5.89e+06 |
| `FeII_1125` | FeII | 1125.4477 | 0.016 | 1.03e+08 |
| `FeII_1121` | FeII | 1121.9748 | 0.0202 | 1.92e+08 |
| `FeII_1112` | FeII | 1112.0480 | 0.00446 | 2e+07 |
| `FeII_1106` | FeII | 1106.3596 | 0.000394 | 2.15e+06 |
| `FeII_1096` | FeII | 1096.8769 | 0.0327 | 2.26e+08 |
| `FeII_1083` | FeII | 1083.4204 | 0.0028 | 2e+08 |
| `FeII_1081` | FeII | 1081.8748 | 0.0126 | 2e+08 |
| `FeII_1063.9` | FeII | 1063.9718 | 0.00475 | 3.5e+07 |
| `FeII_1063.1` | FeII | 1063.1764 | 0.0547 | 3.23e+08 |
| `FeII_1062` | FeII | 1062.1517 | 0.00291 | 1.72e+07 |
| `FeII_1055` | FeII | 1055.2617 | 0.00615 | 4.61e+07 |
| `AlII_1670` | AlII | 1670.7886 | 1.74 | 1.39e+09 |
| `NaI_5891` | NaI | 5891.5833 | 0.6408 | 6.16e+07 |
| `NaI_5897` | NaI | 5897.5581 | 0.3201 | 6.14e+07 |
| `CaII_3934` | CaII | 3934.7750 | 0.6267 | 1.44e+08 |
| `CaII_3969` | CaII | 3969.5901 | 0.3116 | 1.41e+08 |
| `MgII_1239` | MgII | 1239.9253 | 0.000632 | 1.37e+06 |
| `MgII_1240` | MgII | 1240.3947 | 0.000356 | 1.54e+06 |
| `TiII_3384` | TiII | 3384.7304 | 0.358 | 1.75e+08 |
| `CaI_4227` | CaI | 4227.9179 | 1.75 | 2.18e+08 |
| `MgII_2796` | MgII | 2796.3543 | 0.6155 | 2.68e+08 |
| `MgII_2803` | MgII | 2803.5315 | 0.3058 | 2.66e+08 |
| `MgI_2852` | MgI | 2852.9633 | 1.83 | 5e+08 |
| `MnII_2576` | MnII | 2576.8770 | 0.361 | 2.82e+08 |
| `MnII_2594` | MnII | 2594.4990 | 0.28 | 2.78e+08 |
| `MnII_2606` | MnII | 2606.4620 | 0.198 | 2.72e+08 |
| `TiII_3073` | TiII | 3073.8633 | 0.121 | 2.56e+08 |
| `TiII_3242` | TiII | 3242.9184 | 0.232 | 2.44e+08 |
| `NaI_3303.3` | NaI | 3303.3690 | 0.0092 | 9.64e+06 |
| `NaI_3303.9` | NaI | 3303.9780 | 0.0046 | 9.64e+06 |
| `FeI_3720` | FeI | 3720.9928 | 0.0411 | 1.63e+07 |

