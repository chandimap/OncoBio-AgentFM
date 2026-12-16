"""Classic single-frame CT and static FDG PET. No vendor scale factors or inferred clocks."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from datetime import datetime
from io import BytesIO
from math import isclose, isfinite
from struct import error as StructError

import torch
from monai.data import MetaTensor
from pydicom import dcmread
from pydicom.dataset import Dataset
from pydicom.errors import InvalidDicomError
from pydicom.uid import (
    UID,
    CTImageStorage,
    ExplicitVRLittleEndian,
    ImplicitVRLittleEndian,
    PositronEmissionTomographyImageStorage,
)
from torch import Tensor

from oncobio_agentfm.cohort_sources import Series, require
from oncobio_agentfm.prognosis import ProtocolViolation

from . import digest, policy, sha


def snapshot(blobs: tuple[bytes, ...]) -> str:
    require(
        type(blobs) is tuple and bool(blobs) and all(type(b) is bytes for b in blobs),
        "stored_dicom_required",
    )
    return digest(sorted(sha(b) for b in blobs))


@dataclass(frozen=True, slots=True)
class Volume:
    series: Series
    snapshot: str
    frame: str
    instances: tuple[str, ...]
    values: MetaTensor
    valid: Tensor
    units: str
    mapping: dict
    seal: str

    def check(self, modality: str) -> None:
        require(
            self.series.modality == modality
            and self.values.meta.get("space") == "RAS"
            and not self.values.has_pending_operations
            and self.units == {"CT": "HU", "PT": "SUVbw_g_ml"}[modality],
            "volume_role",
        )
        require(
            self.seal
            == digest(
                [
                    self.series,
                    self.snapshot,
                    self.frame,
                    self.instances,
                    self.values,
                    self.valid,
                    self.units,
                    self.mapping,
                ]
            ),
            "volume_changed",
        )


def positive(x: object) -> float:
    v = float(x)
    require(isfinite(v) and v > 0, "invalid_positive_quantity")
    return v


def _clock(ds: Dataset, tracer: Dataset) -> tuple[str, str, float]:
    offset = str(ds.TimezoneOffsetFromUTC)
    a = str(ds.AcquisitionDate) + str(ds.AcquisitionTime)
    t = str(tracer.RadiopharmaceuticalStartDateTime)
    require(
        len(offset) == 5
        and offset[0] in "+-"
        and offset[1:].isdigit()
        and -1200 <= int(offset) <= 1400
        and offset != "-0000"
        and int(offset[-2:]) < 60
        and len(a) == 14
        and a.isdigit(),
        "pet_clock_precision",
    )
    require(str(ds.SeriesDate) + str(ds.SeriesTime) == a, "pet_reference_ambiguous")
    require(
        str(ds.get("AcquisitionDateTime", a + offset)) in (a, a + offset),
        "pet_acquisition_conflict",
    )
    require(
        len(t) in (14, 19) and t[:14].isdigit() and (len(t) == 14 or t[14:] == offset),
        "pet_injection_clock",
    )
    require(
        str(tracer.get("RadiopharmaceuticalStartTime", t[8:14])) == t[8:14],
        "pet_injection_conflict",
    )
    scan = datetime.strptime(a + offset, "%Y%m%d%H%M%S%z")
    injection = datetime.strptime(t[:14] + offset, "%Y%m%d%H%M%S%z")
    seconds = (scan - injection).total_seconds()
    require(seconds > 0, "pet_chronology")
    return injection.isoformat(), scan.isoformat(), seconds


def _pet(ds: Dataset) -> dict:
    require(
        not any((0x7053, tag) in ds for tag in (0x1000, 0x1009)),
        "vendor_scale_unsupported",
    )
    require(ds.Units in {"BQML", "GML"}, "unsupported_pet_units")
    require(
        tuple(ds.SeriesType) == ("STATIC", "IMAGE")
        and ds.DecayCorrection == "START"
        and {"ATTN", "DECY"} <= set(ds.CorrectedImage)
        and float(ds.RescaleIntercept) == 0
        and ds.get("RescaleType", ds.Units) == ds.Units,
        "pet_correction",
    )
    require(len(ds.RadiopharmaceuticalInformationSequence) == 1, "pet_tracer_ambiguous")
    tracer = ds.RadiopharmaceuticalInformationSequence[0]
    require(
        tracer.Radiopharmaceutical in {"FDG", "F-18 FDG", "18F-FDG"}
        and "RadionuclideCodeSequence" not in tracer
        and "RadiopharmaceuticalCodeSequence" not in tracer,
        "pet_tracer_unsupported",
    )
    injection, scan, seconds = _clock(ds, tracer)
    half = positive(tracer.RadionuclideHalfLife)
    require(6582 <= half <= 6588, "pet_half_life")
    duration = positive(ds.ActualFrameDuration)
    reference = positive(ds.FrameReferenceTime)
    applied = positive(ds.DecayFactor)
    # This subset requires an effective frame time measured from a common START.
    require(
        reference <= duration
        and isclose(
            applied, 2 ** (reference / (1000 * half)), rel_tol=policy()["frame_decay_rtol"]
        ),
        "frame_decay_conflict",
    )
    activity = positive(tracer.RadionuclideTotalDose)
    grams = positive(1000 * positive(ds.PatientWeight))
    metadata = {
        "injection": injection,
        "scan": scan,
        "half_life_s": half,
        "duration_ms": duration,
        "frame_reference_ms": reference,
        "decay_factor_already_applied": applied,
        "administered_Bq": activity,
        "weight_g": grams,
    }
    if ds.Units == "GML":
        require(ds.get("SUVType") == "BW", "pet_not_explicit_bw")
        return dict(metadata, path="GML_BW", factor=1.0)
    require("SUVType" not in ds, "pet_units_conflict")
    # Images already refer to START. Decay the denominator only.
    dose = positive(activity * 2 ** (-seconds / half))
    return dict(metadata, path="BQML_START", reference_Bq=dose, factor=positive(grams / dose))


def _header(ds: Dataset, s: Series) -> tuple:
    sop = CTImageStorage if s.modality == "CT" else PositronEmissionTomographyImageStorage
    require(
        (ds.PatientID, ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.Modality)
        == (s.patient_id, s.study_uid, s.series_uid, s.modality),
        "image_ownership",
    )
    require(
        ds.SOPClassUID == ds.file_meta.MediaStorageSOPClassUID == sop
        and ds.SOPInstanceUID == ds.file_meta.MediaStorageSOPInstanceUID
        and all(
            UID(str(x)).is_valid
            for x in (
                ds.FrameOfReferenceUID,
                ds.StudyInstanceUID,
                ds.SeriesInstanceUID,
                ds.SOPInstanceUID,
            )
        ),
        "image_identity",
    )
    require(
        "PixelData" in ds
        and ds.file_meta.TransferSyntaxUID in (ExplicitVRLittleEndian, ImplicitVRLittleEndian)
        and int(ds.get("NumberOfFrames", 1)) == 1
        and ds.SamplesPerPixel == 1
        and ds.PhotometricInterpretation == "MONOCHROME2"
        and ds.BitsAllocated == 16
        and ds.BitsStored in (12, 16)
        and ds.HighBit == ds.BitsStored - 1
        and ds.PixelRepresentation in (0, 1)
        and min(ds.Rows, ds.Columns) > 1
        and len(ds.PixelData) == 2 * ds.Rows * ds.Columns,
        "unsupported_encoding",
    )
    require(
        not any(
            k in ds
            for k in (
                "RealWorldValueMappingSequence",
                "ModalityLUTSequence",
                "PerFrameFunctionalGroupsSequence",
                "SharedFunctionalGroupsSequence",
                "FloatPixelData",
                "DoubleFloatPixelData",
            )
        )
        and ds.get("AnatomicalOrientationType", "BIPED") == "BIPED"
        and ds.get("LossyImageCompression", "00") == "00"
        and tuple(ds.ImageType[:2]) == ("ORIGINAL", "PRIMARY"),
        "alternate_mapping_or_image_type",
    )
    if s.modality == "CT":
        if "AcquisitionDateTime" in ds:
            clock = str(ds.AcquisitionDate) + str(ds.AcquisitionTime)
            require(
                str(ds.AcquisitionDateTime)
                in (clock, clock + str(ds.get("TimezoneOffsetFromUTC", ""))),
                "ct_acquisition_conflict",
            )
        require(
            tuple(ds.ImageType) == ("ORIGINAL", "PRIMARY", "AXIAL")
            and ds.RescaleType == "HU"
            and ds.get("MultienergyCTAcquisition", "NO") == "NO",
            "ct_hu_unverified",
        )
    else:
        require(
            tuple(ds.ImageType) == ("ORIGINAL", "PRIMARY")
            and ds.BitsStored == 16
            and ds.get("NumberOfSlices", s.image_count) == s.image_count,
            "unsupported_pet_type",
        )
    spacing = tuple(map(positive, ds.PixelSpacing))
    require(len(spacing) == 2, "pixel_spacing")
    return (
        str(ds.FrameOfReferenceUID),
        ds.Rows,
        ds.Columns,
        ds.BitsStored,
        ds.PixelRepresentation,
        tuple(map(float, ds.ImageOrientationPatient)),
        spacing,
        ds.get("PixelPaddingValue"),
        ds.get("PixelPaddingRangeLimit"),
    )


def _grid(items: list[Dataset], header: tuple) -> tuple[list[int], Tensor]:
    cfg = policy()
    u, v = torch.tensor(header[5], dtype=torch.float64).reshape(2, 3)
    eps = cfg["direction_atol"]
    require(
        abs(u.norm() - 1) <= eps and abs(v.norm() - 1) <= eps and abs(u @ v) <= eps,
        "invalid_directions",
    )
    normal = torch.linalg.cross(u, v)
    normal = normal / normal.norm()
    xyz = torch.tensor(
        [list(map(float, d.ImagePositionPatient)) for d in items], dtype=torch.float64
    )
    require(xyz.shape == (len(items), 3) and torch.isfinite(xyz).all(), "invalid_positions")
    order = torch.argsort(xyz @ normal)
    xyz = xyz[order]
    steps = (xyz @ normal).diff()
    dz = steps.mean()
    ideal = xyz[0] + torch.arange(len(items))[:, None] * dz * normal
    tol = cfg["geometry_mm"]
    require(
        steps.min() > tol
        and (steps - dz).abs().max() <= tol
        and (xyz - ideal).norm(dim=1).max() <= tol,
        "irregular_grid",
    )
    require(
        all(abs(positive(d.get("SpacingBetweenSlices", dz)) - dz) <= tol for d in items),
        "spacing_conflict",
    )
    # DICOM stores row spacing first. Tensor axes are column, row, plane.
    dr, dc = header[6]
    a = torch.eye(4, dtype=torch.float64)
    a[:3] = torch.stack((u * dc, v * dr, normal * dz, xyz[0]), dim=1)
    a[:2] *= -1
    return order.tolist(), a


def _plane(ds: Dataset, header: tuple, factor: float) -> tuple[Tensor, Tensor, tuple]:
    bits, signed = header[3:5]
    low = -(1 << (bits - 1)) if signed else 0
    high = (1 << (bits - signed)) - 1
    decoded = ds.pixel_array
    require(decoded.dtype.kind == ("i" if signed else "u"), "signedness_conflict")
    x = torch.from_numpy(decoded.astype("int32")).T
    require(
        tuple(x.shape) == (ds.Columns, ds.Rows) and x.min() >= low and x.max() <= high,
        "stored_range",
    )
    pad, limit = header[-2:]
    require(
        all(
            key not in ds or ds[key].VR == ("SS" if signed else "US")
            for key in ("PixelPaddingValue", "PixelPaddingRangeLimit")
        ),
        "padding_signedness",
    )
    valid = torch.ones_like(x, dtype=torch.bool)
    if pad is not None:
        limit = pad if limit is None else limit
        require(low <= pad <= limit <= high, "padding_range")
        valid = (x < pad) | (x > limit)
    else:
        require(limit is None, "padding_without_value")
    m, b = positive(ds.RescaleSlope), float(ds.RescaleIntercept)
    require(isfinite(b), "invalid_intercept")
    y = ((x.double() * m + b) * factor).float()
    require(torch.isfinite(y).all(), "image_nonfinite")
    return y.masked_fill(~valid, 0), valid, (m, b)


def decode(series: Series, blobs: tuple[bytes, ...], expected: str) -> Volume:
    require(type(series) is Series and series.modality in ("CT", "PT"), "image_selection")
    require(snapshot(blobs) == expected, "pixel_snapshot_changed")
    require(len(blobs) == series.image_count >= 2, "incomplete_series")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            items = [dcmread(BytesIO(b)) for b in blobs]
            header = _header(items[0], series)
            require(all(_header(d, series) == header for d in items), "mixed_geometry")
            order, affine = _grid(items, header)
            ids = tuple(str(items[i].SOPInstanceUID) for i in order)
            require(len(set(ids)) == len(ids), "duplicate_instance")
            pet = series.modality == "PT"
            mapping = _pet(items[0]) if pet else {"path": "linear_HU", "factor": 1.0}
            if pet:
                require(all(_pet(d) == mapping for d in items), "inconsistent_pet_metadata")
            planes = [_plane(items[i], header, mapping["factor"]) for i in order]
    except ProtocolViolation:
        raise
    except (
        AttributeError,
        LookupError,
        TypeError,
        ValueError,
        ArithmeticError,
        RuntimeError,
        OSError,
        EOFError,
        UserWarning,
        InvalidDicomError,
        StructError,
    ):
        raise ProtocolViolation("unsupported_or_incomplete_dicom") from None
    values, validity, linear = zip(*planes, strict=True)
    dates = sorted({str(d.get("AcquisitionDate", "")) for d in items})
    mapping.update(
        dicom_acquisition_dates=dates,
        rescale=linear,
        padding=header[-2:],
        stored_bits=header[3],
        signed=header[4],
    )
    mask = torch.stack(validity, -1).unsqueeze(0)
    require(mask.any(), "only_padding")
    data = MetaTensor(torch.stack(values, -1).unsqueeze(0), affine=affine)
    args = (series, expected, header[0], ids, data, mask, "SUVbw_g_ml" if pet else "HU", mapping)
    return Volume(*args, digest(args))
