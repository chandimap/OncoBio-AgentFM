"""Deterministic physical and statistical fixtures. Synthetic inputs only."""

from __future__ import annotations

import csv
import gzip
import json
from dataclasses import replace
from datetime import timedelta
from io import BytesIO
from pathlib import Path

import torch
from monai.data import MetaTensor
from pydicom import dcmwrite
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import (
    CTImageStorage,
    ExplicitVRLittleEndian,
    PositronEmissionTomographyImageStorage,
)

from oncobio_agentfm.clinical import ECOGStatus, StageGroup
from oncobio_agentfm.cohort_sources import Series
from oncobio_agentfm.cohort_validation import (
    synthetic_bundle,
    synthetic_linked_cases,
    write_synthetic_reviews,
)
from oncobio_agentfm.contracts import MissingnessReason
from oncobio_agentfm.research_protocol import PredictionSetting

from . import canonical, digest, sha
from .dicom import Volume, snapshot
from .representation import ImageReview
from .review import Row, authorize, open_sources
from .spatial import Annotation, Pair


def encode(ds: Dataset) -> bytes:
    buffer = BytesIO()
    dcmwrite(buffer, ds, enforce_file_format=True)
    return buffer.getvalue()


def planes(s: Series, *, signed: bool = True, gml: bool = False) -> tuple[bytes, ...]:
    result = []
    pet = s.modality == "PT"
    for k in reversed(range(5)):
        d = Dataset()
        d.file_meta = FileMetaDataset()
        d.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        d.SOPClassUID = PositronEmissionTomographyImageStorage if pet else CTImageStorage
        d.SOPInstanceUID = f"{s.series_uid}.{k + 1}"
        d.PatientID = s.patient_id
        d.StudyInstanceUID = s.study_uid
        d.SeriesInstanceUID = s.series_uid
        d.FrameOfReferenceUID = s.study_uid + (".402" if pet else ".401")
        d.Modality = s.modality
        d.ImageType = ["ORIGINAL", "PRIMARY"] if pet else ["ORIGINAL", "PRIMARY", "AXIAL"]
        d.InstanceNumber = 5 - k
        d.Rows, d.Columns = 7, 9
        d.ImageOrientationPatient = [0, 1, 0, -1, 0, 0]
        d.ImagePositionPatient = [20, 31 if pet else 30, 40 + 3 * k]
        d.PixelSpacing = [2, 1]
        d.SliceThickness = 3
        d.PhotometricInterpretation = "MONOCHROME2"
        d.SamplesPerPixel = 1
        d.BitsAllocated = d.BitsStored = 16
        d.HighBit = 15
        d.PixelRepresentation = int(signed)
        d.AcquisitionDate = d.SeriesDate = "20241222"
        d.AcquisitionTime = d.SeriesTime = "004946"
        if pet:
            d.SeriesType = ["STATIC", "IMAGE"]
            d.CorrectedImage = ["ATTN", "DECY"]
            d.DecayCorrection = "START"
            d.NumberOfSlices = s.image_count
            d.ActualFrameDuration = 60000
            d.FrameReferenceTime = 30000
            d.DecayFactor = "1.0031624"
            d.TimezoneOffsetFromUTC = "+0000"
            d.PatientWeight = 70
            d.Units = "GML" if gml else "BQML"
            if gml:
                d.SUVType = "BW"
            d.RescaleSlope = 0.002 if gml else 2
            d.RescaleIntercept = 0
            tracer = Dataset()
            tracer.Radiopharmaceutical = "FDG"
            tracer.RadionuclideTotalDose = 140000000
            tracer.RadionuclideHalfLife = 6586
            tracer.RadiopharmaceuticalStartDateTime = "20241221230000+0000"
            d.RadiopharmaceuticalInformationSequence = [tracer]
            pixels = torch.zeros(7, 9, dtype=torch.int32)
            pixels[3, 4] = 2000 if k == 2 else 0
        else:
            d.RescaleType = "HU"
            d.RescaleSlope = [1, 2, 4, 2, 1][k]
            d.RescaleIntercept = -1024
            pixels = torch.full((7, 9), [1024, 512, 256, 512, 1024][k], dtype=torch.int32)
            pixels[0, 0] = -100 if signed else 100
            pixels[0, 1] = [1, 2, 3, 4, 5][k]
            if k == 2:
                pixels[3, 4] = 506
        d.PixelData = pixels.numpy().astype("<i2" if signed else "<u2").tobytes()
        result.append(encode(d))
    return tuple(result)


def lesion(ct: Volume) -> Annotation:
    labels = torch.zeros(1, 9, 7, 5, dtype=torch.uint8)
    labels[0, 3:6, 2:5, 1:4] = 1
    affine = torch.tensor(
        [[0, 2, 0, -20], [-1, 0, 0, -30], [0, 0, 3, 40], [0, 0, 0, 1]], dtype=torch.float64
    )
    return Annotation(
        ct.series.patient_id,
        ct.series.series_uid,
        ct.frame,
        ct.instances,
        MetaTensor(labels, affine=affine),
    )


def pairing(row: Row, offset: float = 1.0) -> Pair:
    s = {i.modality: i for i in row.series}
    return Pair(
        row.patient,
        s["PT"].series_uid,
        s["CT"].series_uid,
        s["PT"].study_uid + ".402",
        s["CT"].study_uid + ".401",
        row.pair_source,
        "synthetic-transform",
        "PET_RAS_to_CT_RAS",
        (0.0, offset, 0.0),
        "synthetic-anatomy",
    )


def images(row: Row) -> dict:
    parts = {s.modality: planes(s) for s in row.series}
    ct, pet = parts["CT"], parts.get("PT")
    review = ImageReview(
        row.review_sha, snapshot(ct), snapshot(pet) if pet else None, pairing(row) if pet else None
    )
    alignment = None
    if pet:
        alignment = canonical(
            {
                "schema_version": "1.0",
                "evidence_type": "anatomical_correspondence",
                "case_review": row.review_sha,
                "ct_snapshot": snapshot(ct),
                "pet_snapshot": snapshot(pet),
                "mapping": pairing(row),
                "outcome_blind": True,
                "accepted": True,
            }
        )
        review = replace(review, alignment_sha=sha(alignment))
    return {
        "ct": ct,
        "pet": pet,
        "review": review,
        "expected": digest(review),
        "alignment": alignment,
    }


TRAIN = (0, 6, 18)
HELD = (12, 36)


def _table(directory: Path, change: str):
    paths, lock = synthetic_bundle(directory, 37)
    if change == "outcome":
        with paths["clinical"].open(newline="", encoding="utf-8") as stream:
            clinical_rows = list(csv.DictReader(stream))
        for i in HELD:
            clinical_rows[i]["Survival Status"] = "Dead"
        with paths["clinical"].open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(clinical_rows[0]))
            writer.writeheader()
            writer.writerows(clinical_rows)
    series = json.loads(paths["imaging"].read_bytes())
    for s in series:
        s["ImageCount"] = 5
    paths["imaging"].write_text(json.dumps(series), encoding="utf-8")
    ids = range(0, 37, 3)
    lines = ["\t" + "\t".join(f"SYN-cohort-{n}" for n in ids)]
    for g in reversed(range(64)):
        cells = []
        for n in ids:
            j = TRAIN.index(n) if n in TRAIN else 3
            value = str((g + 1) * j) if g < 2 else "NA" if g == 63 else "7"
            if change == "wide":
                value = str((g + 1) * j)
            if change == "constant" and n in TRAIN:
                value = "7"
            if change == "tie" and n in TRAIN and g < 2:
                value = str(int(g == j))
            if change == "tie" and n in TRAIN and g == 2:
                value = str(int(j == 2))
            if change == "expression" and n in HELD:
                value = str(1000000 + g)
            if change == "missing" and n in HELD and g == 0:
                value = "NA"
            cells.append(value)
        name = "OTHER" if g == 0 and change == "identity" else f"GENE-{g:02d}"
        lines.append(name + "\t" + "\t".join(cells))
    paths["rna_expression"].write_bytes(gzip.compress(("\n".join(lines) + "\n").encode(), mtime=0))
    spec = json.loads(lock.read_bytes())
    for key, path in paths.items():
        spec["sources"][key].update(sha256=sha(path.read_bytes()), size_bytes=path.stat().st_size)
    lock.write_text(json.dumps(spec), encoding="utf-8")
    return open_sources(paths, lock, synthetic=True)


def cohort(
    directory: Path, change: str = "", setting: PredictionSetting = PredictionSetting.POSTOPERATIVE
) -> dict[int, Row]:
    source = _table(directory, change)
    cases, _, _ = synthetic_linked_cases(directory, source.inventory)
    selected = {}
    for case in cases:
        b = case.context.baseline
        n = int(b.patient_id.rsplit("-", 1)[1])
        if n not in (*TRAIN, *HELD, 1, 3):
            continue
        context = case.context
        if n in TRAIN:
            b = replace(b, age_years=(40, 60, 80)[TRAIN.index(n)])
        if n in HELD and change == "clinical":
            b = replace(
                b,
                age_years=120 if n == 12 else 18,
                stage=replace(b.stage, group=StageGroup.FOUR),
                ecog=ECOGStatus(replace(b.age_evidence, source_id="synthetic-ecog"), 0),
            )
            context = replace(
                context,
                stage_provenance=replace(
                    context.stage_provenance, raw_label="IV", adjudicated_group=StageGroup.FOUR
                ),
            )
        if n in HELD and change == "outcome":
            case = replace(
                case,
                follow_up=replace(
                    case.follow_up,
                    last_known_alive_on=case.follow_up.last_known_alive_on + timedelta(days=5),
                ),
            )
        if n == 3:
            b = replace(
                b,
                ecog=ECOGStatus(
                    replace(b.ecog.evidence, missing_reason=MissingnessReason.UNUSABLE), None
                ),
            )
        if n == 1:
            b = replace(
                b,
                ecog=ECOGStatus(
                    replace(b.ecog.evidence, missing_reason=MissingnessReason.UNKNOWN), None
                ),
            )
        selected[n] = replace(case, context=replace(context, baseline=b))
    reviews, documents = write_synthetic_reviews(
        directory, source.inventory, tuple(selected.values())
    )
    return {
        n: authorize(source, c, reviews[c.context.baseline.patient_id], documents, setting)
        for n, c in selected.items()
    }
