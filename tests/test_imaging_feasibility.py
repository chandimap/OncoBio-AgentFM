"""Check the released aggregate, without accessing clinical records or DICOM files."""

import json

import pytest
from jsonschema import Draft202012Validator

from oncobio_agentfm.cohort_sources import unique_object
from oncobio_agentfm.preprocessing import CONFIG, ROOT, implementation, policy


@pytest.fixture
def report():
    path = ROOT / "docs/evidence/imaging_feasibility.json"
    return json.loads(path.read_bytes(), object_pairs_hook=unique_object)


def test_aggregate_scope(report):
    path = ROOT / "schemas/imaging_feasibility.schema.json"
    spec = json.loads(path.read_bytes(), object_pairs_hook=unique_object)
    Draft202012Validator.check_schema(spec)
    validator = Draft202012Validator(spec)
    validator.validate(report)
    assert report["config"] == CONFIG and report["code"] == implementation()
    assert report["source_lock"] == policy()["source_lock_sha256"]
    assert report["geometry_tolerance_mm"] == policy()["geometry_mm"] == 0.001

    for extra in ({"records": []}, {"eligible_patients": 0}, {"clinical_validation": "passed"}):
        assert not validator.is_valid(report | extra)
    report["PT"]["plane_conversion"]["instance_list"] = []
    assert not validator.is_valid(report)


def test_observed_stack_rejections(report):
    ct, pt = report["CT"], report["PT"]
    assert (ct["instances"], pt["instances"]) == (242, 257)
    for key in ("instances", "stacks_examined", "stacks_accepted"):
        assert report[key] == ct[key] + pt[key]

    tol = report["geometry_tolerance_mm"]
    c, p = ct["geometry_mm"], pt["geometry_mm"]
    assert c["gap_min"] == c["gap_mean"] == c["gap_max"] == 1.25
    assert c["max_increment_residual"] == c["max_position_residual"] == 0
    assert c["spacing_between_slices"] - c["gap_mean"] == c["absolute_spacing_disagreement"]
    assert c["absolute_spacing_disagreement"] == 3.75 > tol
    assert ct["first_rejection"] == "spacing_conflict"

    assert p["spacing_between_slices"] is p["absolute_spacing_disagreement"] is None
    assert p["gap_min"] == 3.22998046875
    assert p["gap_mean"] == 3.26999992504713
    assert p["gap_max"] == 3.3299865722599975
    worst = max(p["gap_mean"] - p["gap_min"], p["gap_max"] - p["gap_mean"])
    assert p["max_increment_residual"] == worst > tol
    assert p["max_position_residual"] == 0.04003753140784738 > tol
    assert pt["first_rejection"] == "irregular_grid"


def test_observed_plane_arithmetic(report):
    for kind, pixels, slopes, unit, error in (
        ("CT", 63_438_848, 1, "HU", 0.0),
        ("PT", 4_210_688, 257, "Bq/mL", 0.01560000004246831),
    ):
        data = report[kind]["plane_conversion"]
        assert data["pixels"] == data["valid_pixels"] == pixels
        assert data["distinct_slopes"] == slopes
        assert data["unit"] == unit and data["max_abs_error_vs_float64"] == error
        assert data["validity_masks_match"] and data["mismatches_after_float32_rounding"] == 0
    assert report["PT"]["suv_mapping_attempted"] is False
    assert report["limitations"]["real_suvbw"] == "not_computed"
