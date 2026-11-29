"""Tests for tahr.windows."""

import numpy as np
from astropy import units as u

from tahr._constants import C_KMS
from tahr.atomic import CATALOG
from tahr.windows import Exclude, LineWindow, LineWindowSet, _resolve_window_spec


def test_from_mask_dict_legacy_quantity_format():
    mask_dict = {
        "redshifts": [
            {
                "label": "Main",
                "z": 0.5,
                "lines": ["HI_1215"],
                "vrange": {"HI_1215": [(-500 * u.km / u.s, 500 * u.km / u.s)]},
            }
        ]
    }
    ws = LineWindowSet.from_mask_dict(mask_dict)
    assert len(ws) == 1
    w = ws.windows[0]
    assert w.tempname == "HI_1215"
    assert w.z == 0.5
    assert w.label == "Main"
    assert w.velocity_ranges_kms == ((-500.0, 500.0),)


def test_from_mask_dict_plain_float_format():
    mask_dict = {
        "redshifts": [
            {"label": None, "z": 0.5, "lines": ["HI_1215"], "vrange": {"HI_1215": [(-400.0, 400.0)]}}
        ]
    }
    ws = LineWindowSet.from_mask_dict(mask_dict)
    assert ws.windows[0].velocity_ranges_kms == ((-400.0, 400.0),)


def test_uniform_constructor():
    ws = LineWindowSet.uniform(tempnames=["HI_1215", "HI_1025"], z=0.5, vmin=-200.0, vmax=200.0)
    assert len(ws) == 2
    assert ws.windows[0].tempname == "HI_1215"
    assert ws.windows[1].tempname == "HI_1025"
    assert ws.windows[0].velocity_ranges_kms == ((-200.0, 200.0),)


def test_to_pixel_mask_single_line():
    ws = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-100.0, vmax=100.0)
    lam0 = CATALOG.lookup("HI_1215").lam0_aa
    wave = np.array([lam0 - 1.0, lam0, lam0 + 1.0, lam0 + 100.0])
    mask = ws.to_pixel_mask(wave)
    # at lam0, v=0 → inside
    assert mask[1]
    # lam0 - 1 Å in vel: v ≈ -1/lam0 * C_KMS ≈ -246 km/s — outside
    assert not mask[0]
    # lam0 + 1 Å in vel: v ≈ +246 km/s — outside
    assert not mask[2]
    # lam0 + 100 Å is far away
    assert not mask[3]


def test_to_pixel_mask_multiple_ranges():
    ws = LineWindowSet(
        windows=(
            LineWindow("HI_1215", 0.0, ((-500.0, -100.0), (100.0, 500.0))),
        )
    )
    lam0 = CATALOG.lookup("HI_1215").lam0_aa
    # At v=0, both ranges exclude → not masked
    assert not ws.to_pixel_mask(np.array([lam0]))[0]
    # At v=-300 km/s, in first range
    wave_neg = lam0 * (1.0 + -300.0 / C_KMS)
    assert ws.to_pixel_mask(np.array([wave_neg]))[0]


def test_complement_mask_is_symmetric():
    ws = LineWindowSet.uniform(tempnames=["HI_1215"], z=0.0, vmin=-100.0, vmax=100.0)
    lam0 = CATALOG.lookup("HI_1215").lam0_aa
    wave = np.linspace(lam0 - 5.0, lam0 + 5.0, 200)
    inside = ws.to_pixel_mask(wave)
    outside = ws.complement_mask(wave, within_window_vrange_kms=(-1000.0, 1000.0))
    # Within the wide veto range, inside and outside partition cleanly
    assert not np.any(inside & outside)


def test_continuum_node_veto_merging():
    # Two overlapping windows on the same line at the same z should merge.
    ws = LineWindowSet(
        windows=(
            LineWindow("HI_1215", 0.5, ((-300.0, 100.0),)),
            LineWindow("HI_1215", 0.5, ((-100.0, 200.0),)),
        )
    )
    intervals = ws.continuum_node_veto_aa()
    # Merged into one
    assert len(intervals) == 1


def test_continuum_node_veto_no_merging():
    ws = LineWindowSet(
        windows=(
            LineWindow("HI_1215", 0.5, ((-300.0, -200.0),)),
            LineWindow("HI_1215", 0.5, ((+100.0, +200.0),)),
        )
    )
    intervals = ws.continuum_node_veto_aa()
    assert len(intervals) == 2


def test_add_window_helper():
    ws = LineWindowSet()
    ws2 = ws.add_window("HI_1215", 0.5, [(-500.0, 500.0)], label="test")
    assert len(ws) == 0
    assert len(ws2) == 1
    assert ws2.windows[0].label == "test"


def test_add_window_with_quantity():
    ws = LineWindowSet()
    ws2 = ws.add_window("HI_1215", 0.5, [(-500 * u.km / u.s, 500 * u.km / u.s)])
    assert ws2.windows[0].velocity_ranges_kms == ((-500.0, 500.0),)


def test_multiple_lines_multiple_redshifts():
    mask_dict = {
        "redshifts": [
            {"label": "Main", "z": 0.5, "lines": ["HI_1215", "HI_1025"], "vrange": {}},
            {"label": "LLS", "z": 0.6, "lines": ["HI_1215"], "vrange": {"HI_1215": [(-100.0, 100.0)]}},
        ]
    }
    ws = LineWindowSet.from_mask_dict(mask_dict)
    assert len(ws) == 3
    labels = {w.label for w in ws.windows}
    assert labels == {"Main", "LLS"}


# --- per_line builder, Exclude, merge/__add__ ---


def test_resolve_window_spec_none_and_float():
    assert _resolve_window_spec(None, 400.0) == ((-400.0, 400.0),)
    assert _resolve_window_spec(250.0, 400.0) == ((-250.0, 250.0),)


def test_resolve_window_spec_explicit_ranges_passthrough():
    spec = ((-300.0, 60.0), (200.0, 300.0))
    assert _resolve_window_spec(spec, 400.0) == spec


def test_resolve_window_spec_exclude_subrange():
    assert _resolve_window_spec(Exclude((60.0, 200.0)), 400.0) == (
        (-400.0, 60.0),
        (200.0, 400.0),
    )


def test_resolve_window_spec_exclude_full_window_empty():
    assert _resolve_window_spec(Exclude((-500.0, 500.0)), 400.0) == ()


def test_resolve_window_spec_overlapping_excludes_merge():
    out = _resolve_window_spec(Exclude((50.0, 150.0), (100.0, 200.0)), 400.0)
    assert out == ((-400.0, 50.0), (200.0, 400.0))


def test_per_line_builder_with_override():
    ws = LineWindowSet.per_line(
        tempnames=["SiII_1526", "OI_1302"],
        z=0.0173,
        default_half_kms=400.0,
        overrides={"SiII_1526": Exclude((60.0, 200.0))},
        label="UV",
    )
    assert len(ws) == 2
    assert ws.windows[0].velocity_ranges_kms == ((-400.0, 60.0), (200.0, 400.0))
    assert ws.windows[1].velocity_ranges_kms == ((-400.0, 400.0),)
    assert ws.windows[0].label == "UV"


def test_per_line_pixel_mask_drops_masked_subrange():
    z = 0.0173
    ws = LineWindowSet.per_line(
        tempnames=["SiII_1526"],
        z=z,
        default_half_kms=400.0,
        overrides={"SiII_1526": Exclude((60.0, 200.0))},
    )
    lam = CATALOG.lookup("SiII_1526").lam0_aa * (1.0 + z)
    grid = lam * (1.0 + np.array([-100.0, 120.0, 300.0]) / C_KMS)
    # -100 inside wing, +120 inside the masked sub-range (dropped), +300 inside wing
    assert ws.to_pixel_mask(grid).tolist() == [True, False, True]


def test_merge_and_add_concatenate_sets():
    a = LineWindowSet.per_line(tempnames=["SiII_1526"], z=0.0, default_half_kms=400.0)
    b = LineWindowSet.per_line(tempnames=["NaI_5891", "NaI_5897"], z=0.0, default_half_kms=300.0)
    assert len(a + b) == 3
    merged = LineWindowSet.merge(a, b)
    assert len(merged) == 3
    assert {w.tempname for w in merged.windows} == {"SiII_1526", "NaI_5891", "NaI_5897"}
    assert merged.catalog is a.catalog
