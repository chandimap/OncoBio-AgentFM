"""Reproducible synthetic preprocessing experiments with analytic targets."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Callable
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from pydicom import dcmread

from oncobio_agentfm.cohort_sources import require, unique_object
from oncobio_agentfm.prognosis import ProtocolViolation
from oncobio_agentfm.protocol_audit import write_report
from oncobio_agentfm.research_protocol import PredictionSetting

from . import CONFIG, POLICY, canonical, digest, environment, implementation, policy, sha
from .dicom import decode, snapshot
from .features import clinical, fit, molecular, restore, vector
from .phantoms import HELD, TRAIN, cohort, encode, images, lesion, pairing, planes
from .representation import build
from .spatial import align, ct_view


def corrupt(blobs: tuple[bytes, ...], field: str, value: object) -> tuple[bytes, ...]:
    ds = dcmread(BytesIO(blobs[0]))
    if value is None:
        delattr(ds, field)
    else:
        setattr(ds, field, value)
    return (encode(ds), *blobs[1:])


def rejection(fn: Callable, *args, **kwargs) -> str:
    try:
        fn(*args, **kwargs)
    except ProtocolViolation as exc:
        return exc.code
    return "accepted"


def experiment(question: str, threat: str, design: str, checks: list[tuple]) -> dict:
    rows = []
    for name, target, actual, atol in checks:
        if atol is not None:
            error = abs(actual - target)
            passed = math.isfinite(error) and error <= atol
        else:
            error = None
            passed = canonical(actual) == canonical(target)
        rows.append(
            {
                "measure": name,
                "expected": target,
                "observed": actual,
                "absolute_error": error,
                "atol": atol,
                "pass": passed,
            }
        )
    return {
        "question": question,
        "threat": threat,
        "design": design,
        "checks": rows,
        "result": "supported_on_fixture" if all(r["pass"] for r in rows) else "failed",
    }


def run(root: Path) -> tuple[dict, str]:
    rows = cohort(root / "base")
    row = rows[0]
    data = images(row)
    s = {v.modality: v for v in row.series}
    c, p = data["ct"], data["pet"]
    ct = decode(s["CT"], c, snapshot(c))
    pt = decode(s["PT"], p, snapshot(p))
    unsigned = planes(s["CT"], signed=False)
    u = decode(s["CT"], unsigned, snapshot(unsigned))

    def bad(kind: str, field: str, value: object) -> str:
        raw = corrupt(c if kind == "CT" else p, field, value)
        return rejection(decode, s[kind], raw, snapshot(raw))

    measured = ct.values[0, 0, 0].tolist() + u.values[0, 0, 0].tolist()
    reference = [
        -1124.0,
        -1224.0,
        -1424.0,
        -1224.0,
        -1124.0,
        -924.0,
        -824.0,
        -624.0,
        -824.0,
        -924.0,
    ]
    hu_error = max(abs(a - b) for a, b in zip(reference, measured, strict=True))
    results = {}
    results["A"] = experiment(
        "Are HU recovered once?",
        "Wrong signedness, double scaling or missing metadata",
        "Reversed signed and unsigned native planes with five rescale maps",
        [
            ("HU probes", reference, measured, None),
            ("max HU error", 0, hu_error, 1e-5),
            (
                "conflicting CT time",
                "ct_acquisition_conflict",
                bad("CT", "AcquisitionDateTime", "20250101004946"),
                None,
            ),
            (
                "order HU",
                [-1023.0, -1020.0, -1012.0, -1016.0, -1019.0],
                ct.values[0, 1, 0].tolist(),
                None,
            ),
            (
                "missing slope",
                "unsupported_or_incomplete_dicom",
                bad("CT", "RescaleSlope", None),
                None,
            ),
            (
                "repeat HU",
                "stored_dicom_required",
                rejection(decode, s["CT"], ct, ct.snapshot),
                None,
            ),
        ],
    )
    mask = lesion(ct)

    def crop():
        return ct_view(ct, factors=(1, 2, 3), annotation=mask, mask_sha=digest(mask), margin_mm=1)

    hu, _, _, labels, trace = crop()
    peak = torch.nonzero(hu.as_tensor()[0] == hu.max()).double().mean(0)
    world = (hu.affine[:3, :3] @ peak + hu.affine[:3, 3]).tolist()
    centre = [-14, -34, 46]
    checks = [
        ("landmark mm", 0, math.dist(world, centre), 1e-5),
        ("binary labels", [0, 1], labels.unique().tolist(), None),
        ("crop coverage", 1, trace["coverage"], 0),
        ("repeat crop", True, digest(crop()) == digest(crop()), None),
        ("lateral drift", "irregular_grid", bad("CT", "ImagePositionPatient", [21, 30, 52]), None),
    ]
    for step, n in (("before", 27), ("after", 162)):
        v = trace[step]
        checks.extend(
            [
                (step + " voxels", n, v["count"], None),
                (step + " volume mm3", 162, v["mm3"], 1e-5),
                (step + " extent mm", [6.0, 3.0, 9.0], v["bbox_mm"], None),
                (step + " centroid error mm", 0, math.dist(v["centroid_mm"], centre), 1e-5),
            ]
        )
    results["B"] = experiment(
        "Do physical locations and label support survive?",
        "Axis swap, affine loss and target truncation",
        "Rotated 1 by 2 by 3 mm voxels, binary cuboid, 1 mm refinement and margin",
        checks,
    )
    gml = planes(s["PT"], gml=True)
    ready = decode(s["PT"], gml, snapshot(gml))
    results["C"] = experiment(
        "Do activity and explicit BW produce the analytic peak?",
        "Decay, unit or duplicate normalization error",
        "One half-life across midnight, 140 MBq, 70 kg, 4000 Bq/mL",
        [
            ("reference Bq", 70000000, pt.mapping["reference_Bq"], 1e-5),
            ("wrong frame factor", "frame_decay_conflict", bad("PT", "DecayFactor", 2.0), None),
            (
                "missing frame time",
                "unsupported_or_incomplete_dicom",
                bad("PT", "FrameReferenceTime", None),
                None,
            ),
            ("SUVbw g/mL", 4, float(pt.values.max()), 1e-5),
            ("GML g/mL", 4, float(ready.values.max()), 1e-5),
            ("counts", "unsupported_pet_units", bad("PT", "Units", "CNTS"), None),
            (
                "missing weight",
                "unsupported_or_incomplete_dicom",
                bad("PT", "PatientWeight", None),
                None,
            ),
            (
                "timing conflict",
                "pet_reference_ambiguous",
                bad("PT", "AcquisitionTime", "010000"),
                None,
            ),
            ("zero mass", "invalid_positive_quantity", bad("PT", "PatientWeight", 0), None),
            (
                "repeat SUV",
                "stored_dicom_required",
                rejection(decode, s["PT"], pt, pt.snapshot),
                None,
            ),
        ],
    )

    def sample(offset: float):
        pair = pairing(row, offset)
        return align(pt, ct, pair, digest(pair))

    before, raw_mask, raw = sample(0)
    after, aligned_mask, aligned = sample(1)
    midway, middle_mask, middle = sample(0.5)

    def displacement(x):
        pos = torch.nonzero(x.as_tensor()[0] == x.max()).double().mean(0)
        return math.dist((x.affine[:3, :3] @ pos + x.affine[:3, 3]).tolist(), centre)

    results["D"] = experiment(
        "Does explicit physical mapping restore correspondence?",
        "Equal shapes conceal an offset",
        "Compare zero, half and full correction of a 1 mm shift",
        [
            ("before mm", 1, displacement(before), 1e-5),
            ("after mm", 0, displacement(after), 1e-5),
            ("before coverage", 8 / 9, raw["ct_supported_fraction"], 1e-7),
            ("after coverage", 1, aligned["ct_supported_fraction"], 1e-7),
            ("native peak", 4, aligned["input_peak"], 1e-5),
            ("half-cell support", 8 / 9, middle["ct_supported_fraction"], 1e-7),
            ("technical alignment", "unassessed", aligned["anatomical_alignment"], None),
            ("aligned peak", 4, aligned["output_peak"], 1e-5),
            ("half-cell peak", 2, middle["output_peak"], 1e-5),
            ("nonoverlap", "no_supported_overlap", rejection(sample, 1000), None),
        ],
    )

    def train(group):
        return tuple(group[n] for n in TRAIN)

    def fitted(group):
        return fit(train(group), ajcc=9, rna=True)

    base = fitted(rows)
    shifted = cohort(root / "clinical", "clinical")
    other = fitted(shifted)
    out = [clinical(shifted[n], other) for n in HELD]
    reference_state = base.read(row)
    results["E"] = experiment(
        "Do held-out clinical extremes affect the fit?",
        "Global centering, vocabulary drift or mixed partitions",
        "Training ages 40,60,80 and held-out ages 120,18 with unseen stage IV and ECOG zero",
        [
            ("age mean years", 60, reference_state["clinical"]["age_mean"], 0),
            ("held-out decades", [6.0, -4.2], [float(v[0][0]) for v in out], None),
            (
                "unseen category flags",
                [["stage_IV", "ecog_0"]] * 2,
                [v[2]["unseen"] for v in out],
                None,
            ),
            ("unchanged fit", True, other.payload == base.payload, None),
            (
                "unauthorized fit",
                "nontraining_patient",
                rejection(fit, (*train(rows), rows[12]), ajcc=9),
                None,
            ),
        ],
    )
    expression = cohort(root / "expression", "expression")
    outcomes = cohort(root / "outcome", "outcome")

    def held_labels(folder: str) -> list[str]:
        with (root / folder / "SYNTHETIC-clinical.bin").open(encoding="utf-8", newline="") as fp:
            labels = list(csv.DictReader(fp))
        return [labels[i]["Survival Status"] for i in HELD]

    expr_fit = fitted(expression)
    alt = fitted(outcomes)
    pca = reference_state["pca"]
    scores = [float(molecular(rows[n], base)[0].item()) for n in TRAIN]
    wrong = cohort(root / "mismatch", "identity")
    wide = cohort(root / "wide", "wide")
    wide_axis = fitted(wide).read(wide[0])["pca"]
    # The centred outer product has factors (-1,0,1) and (1,...,64).
    wide_reference = math.sqrt(2 * 64 * 65 * 129 / 6)
    results["F"] = experiment(
        "Are feature order, rank and loadings training-only?",
        "Combined-partition feature filtering or outcome dependence",
        "Three training rows, 64 genes, separate held-out expression and outcome edits",
        [
            ("gene count", 64, len(pca["genes"]), None),
            ("wide retained", 64, len(wide_axis["indices"]), None),
            ("wide rank", 1, wide_axis["rank"], None),
            ("wide singular value", wide_reference, wide_axis["singular_values"][0], 1e-10),
            ("retained", [0, 1], pca["indices"], None),
            ("constant removed", 61, pca["decision"].count("constant_training"), None),
            ("missing removed", 1, pca["decision"].count("missing_training"), None),
            (
                "retained names",
                ["GENE-00", "GENE-01"],
                [pca["genes"][i] for i in pca["indices"]],
                None,
            ),
            ("training means", [1.0, 2.0], pca["mean"], None),
            (
                "loading max error",
                0,
                max(abs(v - (i + 1) / math.sqrt(5)) for i, v in enumerate(pca["weights"])),
                1e-10,
            ),
            (
                "held labels changed",
                True,
                held_labels("base") == ["Alive"] * 2 and held_labels("outcome") == ["Dead"] * 2,
                None,
            ),
            ("rank", 1, pca["rank"], None),
            ("singular value", math.sqrt(10), pca["singular_values"][0], 1e-10),
            (
                "score max error",
                0,
                max(
                    abs(a - b)
                    for a, b in zip(scores, [-math.sqrt(5), 0, math.sqrt(5)], strict=True)
                ),
                1e-10,
            ),
            (
                "both held-out scores changed",
                True,
                all(
                    not torch.equal(
                        molecular(rows[n], base)[0], molecular(expression[n], expr_fit)[0]
                    )
                    for n in HELD
                ),
                None,
            ),
            ("expression invariant", True, expr_fit.payload == base.payload, None),
            (
                "held-out review changed",
                True,
                all(outcomes[n].review_sha != rows[n].review_sha for n in HELD),
                None,
            ),
            ("outcome invariant", True, alt.payload == base.payload, None),
            (
                "renamed gene",
                "gene_or_patient_mismatch",
                rejection(vector, wrong[0], pca["genes"]),
                None,
            ),
        ],
    )
    complete = build(row, base, **data)
    absent = build(rows[1], base, **images(rows[1]))
    bad_review = replace(data["review"], pair=replace(data["review"].pair, anatomy_source=None))
    unusable = build(rows[3], base, **images(rows[3]))
    poor = build(row, base, ct=c, pet=p, review=bad_review, expected=digest(bad_review))
    no_ledger = build(row, base, **(data | {"alignment": None}))
    primary = cohort(root / "primary", setting=PredictionSetting.PRETREATMENT)
    first = build(primary[0], fit(train(primary), ajcc=9), **images(primary[0]))
    results["G"] = experiment(
        "Are zero, unavailable and prohibited evidence distinct?",
        "Implicit complete-case filtering or zero fill",
        "Zero, NA, absent PET/RNA, unknown ECOG, unreviewed alignment and primary RNA",
        [
            ("complete", 4, len(complete.tensors), None),
            (
                "missing assessment",
                "alignment_document_required",
                no_ledger.manifest["slots"]["pet"]["qc"],
                None,
            ),
            (
                "retained after withholding",
                ["clinical", "ct", "rna"],
                sorted(no_ledger.tensors),
                None,
            ),
            (
                "unusable ECOG",
                "unusable",
                unusable.manifest["slots"]["clinical"]["lineage"]["reasons"][-1],
                None,
            ),
            ("retained without optional", ["clinical", "ct"], sorted(absent.tensors), None),
            (
                "measured zero",
                True,
                bool(complete.masks["rna_zero"][0] and complete.masks["rna"][0]),
                None,
            ),
            (
                "missing gene",
                False,
                bool(complete.masks["rna"][-1] or complete.masks["rna_zero"][-1]),
                None,
            ),
            (
                "unknown ECOG",
                "unknown",
                absent.manifest["slots"]["clinical"]["lineage"]["reasons"][-1],
                None,
            ),
            ("invalid pair", "anatomy_review_required", poor.manifest["slots"]["pet"]["qc"], None),
            ("RNA at baseline", "prohibited", first.manifest["slots"]["rna"]["admission"], None),
        ],
    )
    repeat = cohort(root / "repeat")
    again = fitted(repeat)
    restored = restore(base.payload, base.identity, train(repeat))
    replay = build(repeat[0], restored, **images(repeat[0]))
    broken = root / "altered.json"
    broken.write_bytes(POLICY.read_bytes() + b" ")
    forged = json.loads(base.payload)
    forged["clinical"]["age_mean"] += 5
    altered = canonical(forged)
    results["H"] = experiment(
        "Can the representation be replayed and tampering detected?",
        "Stale state, modified pixels or changed policy",
        "New source tree, fresh fit, canonical JSON restore and one-field corruptions",
        [
            ("fit identity", True, base.identity == again.identity == restored.identity, None),
            (
                "rehashed altered mean",
                "state_not_reproduced",
                rejection(restore, altered, sha(altered), train(rows)),
                None,
            ),
            (
                "manifest and QC",
                True,
                canonical(complete.manifest) == canonical(replay.manifest),
                None,
            ),
            ("all tensor bytes", True, digest(complete.tensors) == digest(replay.tensors), None),
            ("complete hash", True, complete.identity == replay.identity, None),
            (
                "pixel edit",
                "pixel_snapshot_changed",
                rejection(decode, s["CT"], (*c[:-1], c[0]), ct.snapshot),
                None,
            ),
            ("config edit", "preprocessing_policy_changed", rejection(policy, broken), None),
            (
                "state edit",
                "state_digest",
                rejection(restore, base.payload + b" ", base.identity, train(rows)),
                None,
            ),
        ],
    )
    report = {
        "schema_version": "1.0",
        "scope": "synthetic_only",
        "config": CONFIG,
        "code": implementation(),
        "experiments": results,
        "clinical_eligibility": None,
        "validated_events": None,
        "limitations": [
            "single_static_path",
            "synthetic_anatomy",
            "no_patient_validation",
            "no_prediction",
        ],
    }
    return json.loads(canonical(report)), profile(
        [img[0, :, 3, 2].tolist() for img in (before, midway, after)],
        [mask[0, :, 3, 2].tolist() for mask in (raw_mask, middle_mask, aligned_mask)],
    )


def profile(values: list[list[float]], support: list[list[bool]]) -> str:
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 750 305" width="750" height="305">',
        '<rect width="100%" height="100%" fill="#f6f9fc"/>',
        '<g font-family="sans-serif" fill="#142a43">',
        '<text x="25" y="31" font-size="19" font-weight="bold">PET peak on the CT grid</text>',
        '<text x="25" y="54" font-size="13">'
        "Synthetic profile · SUVbw (g/mL) · dashed landmark · &#215; outside support</text>",
    ]
    for i, (curve, title, color) in enumerate(
        zip(
            values,
            ("No correction", "+0.5 mm", "+1.0 mm"),
            ("#bf5026", "#8161ab", "#087868"),
            strict=True,
        )
    ):
        x = 46 + 243 * i
        lines.append(f'<text x="{x}" y="86" font-size="15" font-weight="bold">{title}</text>')
        for y in (0, 2, 4):
            b = 246 - 33 * y
            lines.append(
                f'<path d="M{x} {b}h192" stroke="#c8d5de"/>'
                f'<text x="{x - 17}" y="{b + 4}" font-size="12">{y}</text>'
            )
        lines.append(f'<path d="M{x + 96} 104v147" stroke="#44596a" stroke-dasharray="4 4"/>')
        previous = None
        for j, (v, ok) in enumerate(zip(curve, support[i], strict=True)):
            cx, cy = x + 24 * j, 246 - 33 * v
            lines.append(f'<text x="{cx}" text-anchor="middle" y="266" font-size="11">{j}</text>')
            if not ok:
                lines.append(
                    f'<text x="{cx}" y="225" text-anchor="middle" fill="#516379">&#215;</text>'
                )
                previous = None
                continue
            point = f"{cx},{cy:.3f}"
            if previous is not None:
                lines.append(f'<path d="M{previous} L{point}" stroke="{color}" stroke-width="3"/>')
            lines.append(f'<circle cx="{cx}" cy="{cy:.3f}" r="3" fill="{color}"/>')
            previous = point
    lines.append(
        '<text x="372" text-anchor="middle" y="293" font-size="13">'
        "CT column · 1 mm steps</text></g></svg>"
    )
    return "\n".join(lines) + "\n"


def check(report: dict, expected: dict) -> None:
    """Check fixed claims exactly and allow declared numerical tolerances."""
    expected = json.loads(canonical(expected))
    for key, part in report["experiments"].items():
        require(part["result"] == "supported_on_fixture", "fixture_failure")
        for actual, saved in zip(
            part["checks"], expected["experiments"][key]["checks"], strict=True
        ):
            if actual["atol"] is not None:
                delta = abs(saved["observed"] - actual["expected"])
                require(
                    type(saved["observed"]) in (int, float)
                    and delta <= actual["atol"]
                    and delta == saved["absolute_error"],
                    "snapshot_numeric_mismatch",
                )
                saved.update(observed=actual["observed"], absolute_error=actual["absolute_error"])
    require(canonical(report) == canonical(expected), "snapshot_mismatch")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", type=Path)
    group.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        report, graphic = run(Path(folder))
    ok = all(x["result"] == "supported_on_fixture" for x in report["experiments"].values())
    if args.check:
        check(report, json.loads(args.check.read_bytes(), object_pairs_hook=unique_object))
        require(
            args.check.with_name("pet_profile.svg").read_text(encoding="utf-8") == graphic,
            "profile_mismatch",
        )
    else:
        folder = args.output_dir
        folder.mkdir(parents=True, exist_ok=False)
        write_report(folder / "preprocessing.json", report)
        write_report(folder / "environment.json", environment())
        with (folder / "pet_profile.svg").open("x", encoding="utf-8", newline="\n") as file:
            file.write(graphic)
    print(
        json.dumps(
            {
                "synthetic": ok,
                "measures": sum(len(x["checks"]) for x in report["experiments"].values()),
            }
        )
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
