from __future__ import annotations

import copy
import json
from dataclasses import replace
from datetime import timedelta

import pytest
import torch
from jsonschema import Draft202012Validator, ValidationError

from oncobio_agentfm.clinical_baseline import FEATURE_NAMES
from oncobio_agentfm.cohort_validation import (
    synthetic_bundle,
    synthetic_linked_cases,
    write_synthetic_reviews,
)
from oncobio_agentfm.preprocessing import ROOT, canonical, digest
from oncobio_agentfm.preprocessing.dicom import snapshot
from oncobio_agentfm.preprocessing.features import clinical, fit, molecular, restore, vector
from oncobio_agentfm.preprocessing.phantoms import HELD, TRAIN, cohort, images
from oncobio_agentfm.preprocessing.representation import build
from oncobio_agentfm.preprocessing.review import Expression, authorize, open_sources, technical_rna
from oncobio_agentfm.preprocessing.validation import check, corrupt, run
from oncobio_agentfm.prognosis import AvailabilityBasis, ProtocolViolation, StageBasis
from oncobio_agentfm.research_protocol import FeatureKind, PredictionSetting
from oncobio_agentfm.splitting import split_patient_ids


def schema(name):
    spec = json.loads((ROOT / f"schemas/{name}.schema.json").read_bytes())
    Draft202012Validator.check_schema(spec)
    return Draft202012Validator(spec)


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    return cohort(tmp_path_factory.mktemp("study"))


def training(rows):
    return tuple(rows[i] for i in TRAIN)


def frozen(rows):
    return fit(training(rows), ajcc=9, rna=True)


def test_fit_authority(study):
    assigned = split_patient_ids(r.patient for r in study.values())
    assert assigned.validation == (study[12].patient,) and assigned.test == (study[36].patient,)
    for n in HELD:
        with pytest.raises(ProtocolViolation, match="nontraining_patient"):
            fit((study[n],), ajcc=9)
    with pytest.raises(ValueError, match="unique"):
        fit((study[0], study[0]), ajcc=9)
    with pytest.raises(ProtocolViolation, match="reviewed_rows_only"):
        fit(({"age_years": 60, "event": 1},), ajcc=9)
    with pytest.raises(TypeError, match="gate"):
        replace(study[0], patient=study[1].patient)
    with pytest.raises(ValueError, match="stage version"):
        fit(training(study), ajcc=8)


def test_clinical_support_and_age(study, tmp_path):
    b = frozen(study)
    row = study[0]
    x, mask, info = clinical(row, b)
    assert x.dtype == torch.float64 and len(x) == len(FEATURE_NAMES) == 12 and x[0] == -2
    assert x[-1] == 1 and mask.tolist() == [True, True, False] and info["edition"] == 9
    assert clinical(row, fit((row,), ajcc=9))[0][0] == 0
    changed = cohort(tmp_path / "shift", "clinical")
    alt = frozen(changed)
    assert b.identity == alt.identity
    for i in HELD:
        v, m, details = clinical(changed[i], alt)
        assert v[6] == 1 and v[11] == 0 and m.all()
        assert details["outside_age_range"] and details["unseen"] == ["stage_IV", "ecog_0"]


@pytest.mark.parametrize("value", [True, 60.5, float("inf"), 17, 121, "60 years"])
def test_typed_age(study, value):
    with pytest.raises(ValueError, match="age_years"):
        replace(study[0].predictors.baseline, age_years=value)


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        ("late", "paired_ct_not_available_at_index"),
        ("research", "clinical_availability"),
        ("historic", "unsupported_or_unknown"),
        ("pathology", "nonclinical_stage"),
        ("outcome", "forbidden_predictor"),
        ("untimed", "clinical_availability"),
        ("surgery", "specimen_not_linked"),
    ],
)
def test_review_does_not_override_timing(tmp_path, fault, code):
    paths, lock = synthetic_bundle(tmp_path, 1)
    src = open_sources(paths, lock, synthetic=True)
    cases, _, _ = synthetic_linked_cases(tmp_path, src.inventory)
    case = cases[0]
    ct, pet, rna = case.landmark_features
    if fault == "late":
        ct = replace(
            ct,
            evidence=replace(
                ct.evidence, available_on=case.context.baseline.index_date + timedelta(days=1)
            ),
        )
        case = replace(case, primary_features=(ct, pet), landmark_features=(ct, pet, rna))
    elif fault in {"historic", "pathology"}:
        stage = case.context.stage_provenance
        stage = (
            replace(stage, edition=7)
            if fault == "historic"
            else replace(stage, basis=StageBasis.PATHOLOGICAL)
        )
        case = replace(case, context=replace(case.context, stage_provenance=stage))
    elif fault == "outcome":
        case = replace(
            case, landmark_features=(ct, pet, rna, replace(rna, kind=FeatureKind.SURVIVAL_OUTCOME))
        )
    else:
        if fault == "surgery":
            rna = replace(
                rna,
                evidence=replace(
                    rna.evidence, acquired_on=rna.evidence.acquired_on + timedelta(days=1)
                ),
            )
        else:
            rna = replace(
                rna,
                availability_basis=AvailabilityBasis.RESEARCH_ONLY if fault == "research" else None,
            )
        case = replace(case, landmark_features=(ct, pet, rna))
    reviews, docs = write_synthetic_reviews(tmp_path, src.inventory, (case,))
    with pytest.raises(ProtocolViolation, match=code):
        authorize(
            src,
            case,
            reviews[case.context.baseline.patient_id],
            docs,
            PredictionSetting.POSTOPERATIVE,
        )


def test_source_and_document_integrity(tmp_path):
    paths, lock = synthetic_bundle(tmp_path, 2)
    with pytest.raises(ProtocolViolation, match="unexpected_source_lock"):
        open_sources(paths, lock)
    src = open_sources(paths, lock, synthetic=True)
    cases, reviews, docs = synthetic_linked_cases(tmp_path, src.inventory)
    record = reviews[cases[0].context.baseline.patient_id]
    record[0].write_bytes(record[0].read_bytes() + b" ")
    with pytest.raises(ProtocolViolation, match="case_review_hash_mismatch"):
        authorize(src, cases[0], record, docs, PredictionSetting.PRETREATMENT)
    paths["rna_expression"].write_bytes(b"x")
    with pytest.raises(ProtocolViolation, match="source_size_mismatch"):
        open_sources(paths, lock, synthetic=True)


def test_expression_contract(study):
    r = study[0]
    x = r.expression
    assert isinstance(x, Expression)
    for fields in (
        {"genes": (x.genes[1], *x.genes[1:])},
        {"units": "raw_counts"},
        {"namespace": "remapped"},
        {"values": (float("nan"), *x.values[1:])},
        {"values": x.values[:-1]},
    ):
        with pytest.raises(ProtocolViolation):
            replace(x, **fields)
    values, mask = vector(r, sorted(x.genes))
    assert values[0] == values[-1] == 0 and mask[0] and not mask[-1]
    with pytest.raises(ProtocolViolation, match="gene_or_patient_mismatch"):
        vector(r, sorted(x.genes)[1:])


@pytest.mark.parametrize(
    ("change", "reason"),
    [("tie", "unidentified_component"), ("constant", "no_variable_complete_gene")],
)
def test_degenerate_axes(tmp_path, change, reason):
    group = cohort(tmp_path, change)
    with pytest.raises(ProtocolViolation, match=reason):
        frozen(group)
    with pytest.raises(ProtocolViolation, match="rna_training_support"):
        fit(training(group)[:2], ajcc=9, rna=True)


def test_context_and_sample_separation(tmp_path, study):
    from oncobio_agentfm.preprocessing.phantoms import _table

    src = _table(tmp_path, "")

    def row(i):
        return technical_rna(src, study[i].patient, study[i].expression.sample)

    with pytest.raises(ProtocolViolation, match="ambiguous_sample"):
        technical_rna(src, study[0].patient, study[6].expression.sample)
    state = fit(tuple(row(i) for i in TRAIN), rna=True)
    value = build(row(12), state)
    assert set(value.tensors) == {"rna"} and value.manifest["scope"] == "technical"
    schema("representation").validate(json.loads(canonical(value.manifest)))
    with pytest.raises(ProtocolViolation, match="state_context"):
        state.read(study[12])
    with pytest.raises(ProtocolViolation, match="mixed_fit_scope"):
        fit((row(0), study[6]), rna=True, ajcc=9)


def test_roundtrip_and_withheld_gene(tmp_path, study):
    state = frozen(study)
    loaded = restore(state.payload, state.identity, training(study)[::-1])
    assert loaded == fit(training(study)[::-1], ajcc=9, rna=True)
    assert torch.equal(molecular(study[12], state)[0], molecular(study[12], loaded)[0])
    assert state.read(study[0])["pca"]["indices"] == [0, 1]
    with pytest.raises(ProtocolViolation, match="state_digest"):
        restore(state.payload + b" ", state.identity, training(study))
    with pytest.raises(ProtocolViolation, match="training_mismatch"):
        restore(state.payload, state.identity, training(study)[:2])
    missing = cohort(tmp_path / "missing", "missing")
    assert frozen(missing).identity == state.identity
    with pytest.raises(ProtocolViolation, match="snapshot_mismatch"):
        state.read(missing[12])
    rebound = restore(state.payload, state.identity, training(missing))
    obj = build(missing[12], rebound, **images(missing[12]))
    assert "rna" not in obj.tensors and "ct" in obj.tensors
    assert not obj.masks["rna"][0] and obj.manifest["slots"]["rna"]["qc"] == "missing_retained_gene"


@pytest.mark.parametrize("setting", list(PredictionSetting))
def test_private_schema_and_integrity(tmp_path, setting):
    group = cohort(tmp_path, setting=setting)
    state = fit(training(group), ajcc=9, rna=setting is PredictionSetting.POSTOPERATIVE)
    validator = schema("representation")
    for i in (0, 1, 3):
        row = group[i]
        obj = build(row, state, **images(row))
        doc = json.loads(canonical(obj.manifest))
        validator.validate(doc)
        assert doc["downstream"] == "not_assessed" and doc["scope"] == setting
        if setting is PredictionSetting.PRETREATMENT:
            assert doc["slots"]["rna"]["admission"] == "prohibited" and "rna" not in obj.tensors
        if i == 1:
            assert (
                set(obj.tensors) == {"clinical", "ct"}
                and obj.manifest["slots"]["pet"]["qc"] == "not_acquired"
            )
        doc["slots"]["clinical"]["technical"] = "withheld"
        with pytest.raises(ValidationError):
            validator.validate(doc)
        obj.tensors["clinical"][0] += 1
        with pytest.raises(ProtocolViolation, match="representation_changed"):
            obj.validate()


def test_reviewed_pixels(study):
    row = study[0]
    data = images(row)
    state = frozen(study)
    with pytest.raises(ProtocolViolation, match="image_review_required"):
        build(row, state)
    with pytest.raises(ProtocolViolation, match="pixel_snapshot_changed"):
        build(row, state, **(data | {"ct": data["pet"]}))
    changed = corrupt(data["ct"], "AcquisitionDate", "20270101")
    review = replace(data["review"], ct_sha=snapshot(changed))
    with pytest.raises(ProtocolViolation, match="ct_acquisition_axis"):
        build(row, state, ct=changed, pet=data["pet"], review=review, expected=digest(review))
    forged = replace(data["review"], pair=replace(data["review"].pair, pairing_source="unreviewed"))
    obj = build(row, state, ct=data["ct"], pet=data["pet"], review=forged, expected=digest(forged))
    assert (
        obj.manifest["slots"]["pet"]["qc"] == "reviewed_component_required"
        and "pet" not in obj.tensors
    )


def test_evidence_projection(tmp_path):
    doc, graphic = run(tmp_path)
    validator = schema("preprocessing_validation")
    validator.validate(doc)
    persisted = json.loads((ROOT / "docs/evidence/preprocessing.json").read_bytes())
    check(doc, persisted)
    assert all(item["result"] == "supported_on_fixture" for item in doc["experiments"].values())
    assert not any(
        word in canonical(doc).decode() + graphic
        for word in (
            "SYN-cohort",
            "GSM",
            "patient_id",
            "source_id",
            "PRIVATE",
            "file://",
            "SOPInstanceUID",
            "<script",
        )
    )
    with pytest.raises(ValidationError):
        validator.validate(doc | {"patient_id": "forbidden"})
    altered = copy.deepcopy(persisted)
    altered["experiments"]["A"]["checks"][0]["measure"] = "unapproved"
    with pytest.raises(ProtocolViolation, match="snapshot_mismatch"):
        check(doc, altered)
    assert graphic == (ROOT / "docs/evidence/pet_profile.svg").read_text(encoding="utf-8")


def test_real_projection_boundary():
    from oncobio_agentfm.preprocessing import CONFIG, implementation, policy

    source = json.loads((ROOT / "docs/evidence/source_preprocessing.json").read_bytes())
    assert set(source) == {
        "schema_version",
        "code",
        "config",
        "scope",
        "source_lock",
        "images",
        "source_patients",
        "projection_support",
        "rna",
        "eligible_patients",
        "validated_events",
    }
    assert source["source_lock"] == policy()["source_lock_sha256"]
    assert source["config"] == CONFIG and source["code"] == implementation()
    assert source["scope"] == "locked_source_aggregate" and source["source_patients"] == 211
    assert source["eligible_patients"] is source["validated_events"] is None
    assert set(source["images"]) == {"CT", "PT"}
    for image in source["images"].values():
        assert set(image) == {"series", "patients", "multiple_candidates", "admissible_volumes"}
        assert image["admissible_volumes"] is None
    support = source["projection_support"]
    assert support == {
        "scope": "technical_only",
        "training_columns": 87,
        "held_out_columns": 43,
        "retained_genes": 5471,
        "training_rank": 86,
        "training_decisions": {"missing_training": 16655, "retained": 5471, "constant_training": 0},
        "by_partition": {
            "validation": {"columns": 21, "withheld": 20, "missing_retained_cells": 87},
            "test": {"columns": 22, "withheld": 22, "missing_retained_cells": 150},
        },
        "held_out_missing_cells": 237,
        "held_out_withheld": 42,
    }
    rna = source["rna"]
    assert set(rna) == {
        "columns",
        "samples",
        "rows",
        "missing",
        "cells",
        "gene_rows",
        "assay",
        "metadata",
        "deposited_scale",
        "annotation_release",
        "clinical_release_count",
    }
    assert rna["deposited_scale"] == "unresolved"
    assert rna["clinical_release_count"] is rna["annotation_release"] is None
    assert rna["rows"] * rna["columns"] == rna["missing"] + rna["cells"]["observed"]
    assert set(rna["cells"]) == {"observed", "negative", "noninteger", "numeric_zero"}
    assert set(rna["gene_rows"]) == {"complete", "partial", "all_missing"}
    assert sum(rna["gene_rows"].values()) == rna["rows"]


def test_heldout_outcomes_and_values_are_isolated(tmp_path, study):
    original = frozen(study)
    for name in ("clinical", "expression", "outcome"):
        changed = cohort(tmp_path / name, name)
        assert original.payload == frozen(changed).payload
        assert all(study[i].training_key == changed[i].training_key for i in TRAIN)
        if name == "outcome":
            assert study[12].lock_sha != changed[12].lock_sha
            assert all(study[i].training_key == changed[i].training_key for i in HELD)
        else:
            assert all(study[i].training_key != changed[i].training_key for i in HELD)


@pytest.mark.parametrize("field", ["age_mean", "weights"])
def test_rehashed_state_requires_reestimation(study, field):
    from oncobio_agentfm.preprocessing import sha

    state = frozen(study)
    altered = json.loads(state.payload)
    if field == "age_mean":
        altered["clinical"][field] += 5
    else:
        altered["pca"][field].reverse()
    raw = canonical(altered)
    with pytest.raises(ProtocolViolation, match="state_not_reproduced"):
        restore(raw, sha(raw), training(study))


def test_alignment_requires_bound_assessment(study):
    row = study[0]
    state = frozen(study)
    data = images(row)
    data.pop("alignment", None)
    obj = build(row, state, **data)
    assert set(obj.tensors) == {"clinical", "ct", "rna"}
    assert obj.manifest["slots"]["pet"]["qc"] == "alignment_document_required"


def test_manifest_does_not_allow_inconsistent_state(study):
    row = study[0]
    obj = build(row, frozen(study), **images(row))
    altered = json.loads(canonical(obj.manifest))
    altered["slots"]["clinical"]["admission"] = "technical_only"
    with pytest.raises(ValidationError):
        schema("representation").validate(altered)


@pytest.mark.parametrize("field", ["mapping", "accepted", "outcome_blind", "ct_snapshot"])
def test_alignment_assertion_matches_images_and_direction(study, field):
    from oncobio_agentfm.preprocessing import sha

    row, state = study[0], frozen(study)
    data = images(row)
    document = json.loads(data["alignment"])
    if field == "mapping":
        document[field]["offset_mm"][1] = -1.0
    else:
        document[field] = "0" * 64 if field == "ct_snapshot" else False
    raw = canonical(document)
    review = replace(data["review"], alignment_sha=sha(raw))
    changed = dict(data, review=review, expected=digest(review), alignment=raw)
    result = build(row, state, **changed)
    assert "pet" not in result.tensors
    assert result.manifest["slots"]["pet"]["qc"] == "alignment_assertion_mismatch"
    doc = json.loads(canonical(result.manifest))
    schema("representation").validate(doc)


def test_inconsistent_manifest_metadata(study):
    row = study[0]
    obj = build(row, frozen(study), **images(row))
    validate = schema("representation").validate
    for slot, key, bad in (
        ("ct", "units", "SUVbw_g_ml"),
        ("clinical", "shape", [1]),
        ("pet", "anatomical_alignment", "unassessed"),
        ("rna", "dtype", "torch.float32"),
    ):
        doc = json.loads(canonical(obj.manifest))
        doc["slots"][slot]["lineage"][key] = bad
        with pytest.raises(ValidationError):
            validate(doc)
    obj.masks["rna_zero"][-1] = True
    altered = replace(obj, identity=digest([obj.manifest, obj.tensors, obj.masks]))
    with pytest.raises(ProtocolViolation, match="rna_mask_contract"):
        altered.validate()
