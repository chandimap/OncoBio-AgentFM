"""Voxel-cell refinement, technical mask QC and explicit PET-to-CT sampling."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import isfinite

import torch
from monai.data import MetaTensor
from monai.transforms import SpatialCrop, SpatialResample
from torch import Tensor

from oncobio_agentfm.cohort_sources import require
from oncobio_agentfm.imaging import CTIntensityWindow, preprocess_ct_volume

from . import digest, policy
from .dicom import Volume


@dataclass(frozen=True, slots=True)
class Annotation:
    patient: str
    series: str
    frame: str
    instances: tuple[str, ...]
    labels: MetaTensor


def _single(labels: Tensor) -> None:
    nodes = set(map(tuple, torch.nonzero(labels[0]).tolist()))
    require(bool(nodes), "empty_mask")
    stack = [nodes.pop()]
    while stack:
        point = stack.pop()
        for dim, step in product(range(3), (-1, 1)):
            q = list(point)
            q[dim] += step
            key = tuple(q)
            if key in nodes:
                nodes.remove(key)
                stack.append(key)
    require(not nodes, "disconnected_mask")


def measure(labels: MetaTensor) -> dict:
    xyz = torch.nonzero(labels.as_tensor()[0]).double()
    require(len(xyz) > 0, "empty_mask")
    a = labels.affine
    # Extremal occupied centres plus a cell width, even for oblique non-box masks.
    ras = xyz @ a[:3, :3].T + a[:3, 3]
    width = a[:3, :3].abs().sum(1)
    return {
        "count": len(xyz),
        "mm3": len(xyz) * abs(float(torch.linalg.det(a[:3, :3]))),
        "bbox_mm": (ras.amax(0) - ras.amin(0) + width).tolist(),
        "centroid_mm": (a[:3, :3] @ xyz.mean(0) + a[:3, 3]).tolist(),
    }


def _sample(
    source: MetaTensor, valid: Tensor, target: Tensor, size: tuple[int, ...], padding: str
) -> tuple[MetaTensor, Tensor]:
    sample = SpatialResample(mode="bilinear", padding_mode=padding, align_corners=False)
    values = sample(source, target, size)
    weights = sample(MetaTensor(valid.float(), affine=source.affine), target, size)
    ok = weights.as_tensor() >= 1 - 1e-6
    require(ok.any() and torch.isfinite(values).all(), "no_supported_overlap")
    return MetaTensor(values.as_tensor().masked_fill(~ok, 0), affine=target), ok


def ct_view(
    ct: Volume,
    *,
    factors: tuple[int, int, int] = (1, 1, 1),
    annotation: Annotation | None = None,
    mask_sha: str | None = None,
    margin_mm: float | None = None,
) -> tuple[MetaTensor, MetaTensor, Tensor, MetaTensor | None, dict]:
    ct.check("CT")
    require(
        type(factors) is tuple
        and len(factors) == 3
        and all(type(f) is int and 1 <= f <= 4 for f in factors),
        "invalid_refinement",
    )
    a = ct.values.affine
    hu, valid = ct.values, ct.valid
    labels = None
    trace = {
        "subdivision": factors,
        "input_affine": a.tolist(),
        "mask_sha256": mask_sha,
        "margin_mm": margin_mm,
    }
    if annotation is not None:
        require(
            type(annotation) is Annotation and digest(annotation) == mask_sha, "mask_not_reviewed"
        )
        require(
            (annotation.patient, annotation.series, annotation.frame, annotation.instances)
            == (ct.series.patient_id, ct.series.series_uid, ct.frame, ct.instances),
            "mask_reference",
        )
        labels = annotation.labels
        require(
            isinstance(labels, MetaTensor)
            and labels.meta.get("space") == "RAS"
            and not labels.has_pending_operations
            and labels.shape == hu.shape
            and labels.dtype == torch.uint8
            and labels.device.type == "cpu"
            and torch.equal(labels.affine, a)
            and labels.max() <= 1
            and not labels.as_tensor()[~valid].any(),
            "mask_lattice_or_labels",
        )
        _single(labels.as_tensor())
        trace["before"] = measure(labels)
    else:
        require(mask_sha is None and margin_mm is None, "mask_required_for_crop")
    if factors != (1, 1, 1):
        scale = 1 / torch.tensor(factors, dtype=torch.float64)
        # Map subcell centres while preserving the native outer voxel faces.
        grid = torch.eye(4, dtype=torch.float64)
        grid[:3, :3] = torch.diag(scale)
        grid[:3, 3] = (scale - 1) / 2
        dst = a @ grid
        size = tuple(n * f for n, f in zip(hu.shape[1:], factors, strict=True))
        hu, valid = _sample(hu, valid, dst, size, "border")
        if labels is not None:
            mapped = SpatialResample(mode="nearest", padding_mode="border")(labels, dst, size)
            require(
                ((mapped == 0) | (mapped == 1)).all() and not mapped.as_tensor()[~valid].any(),
                "mask_interpolation",
            )
            labels = mapped.to(torch.uint8)
            _single(labels.as_tensor())
    if labels is not None:
        trace["after"] = measure(labels)
        require(
            abs(trace["before"]["mm3"] - trace["after"]["mm3"]) <= 1e-6 * trace["before"]["mm3"],
            "mask_volume_changed",
        )
        if margin_mm is not None:
            require(
                type(margin_mm) in (float, int) and isfinite(margin_mm) and margin_mm >= 0,
                "invalid_margin",
            )
            xyz = torch.nonzero(labels.as_tensor()[0])
            widths = hu.affine[:3, :3].norm(dim=0)
            limits = torch.tensor(hu.shape[1:])
            requested = torch.ceil(margin_mm / widths)
            gap = torch.minimum(requested, limits).long()
            trace["margin_clipped"] = bool(
                (xyz.amin(0) < requested).any() or (xyz.amax(0) + requested >= limits).any()
            )
            start = (xyz.amin(0) - gap).clamp_min(0)
            end = torch.minimum(xyz.amax(0) + 1 + gap, limits)
            crop = SpatialCrop(roi_start=start.tolist(), roi_end=end.tolist())
            origin = hu.affine[:3, :3] @ start.double() + hu.affine[:3, 3]
            valid = crop(MetaTensor(valid, affine=hu.affine)).as_tensor()
            hu, labels = crop(hu), crop(labels)
            trace.update(
                start=start.tolist(),
                end=end.tolist(),
                coverage=measure(labels)["count"] / trace["after"]["count"],
            )
            require(
                trace["coverage"] == 1
                and torch.allclose(hu.affine[:3, 3], origin, atol=1e-6, rtol=0)
                and torch.equal(hu.affine, labels.affine),
                "crop_truncation",
            )
    scaled = preprocess_ct_volume(
        hu.as_tensor()[0], window=CTIntensityWindow(*policy()["window_hu"])
    )
    windowed = MetaTensor(scaled.as_subclass(Tensor).masked_fill(~valid, 0), affine=hu.affine)
    trace["output_affine"] = hu.affine.tolist()
    return hu, windowed, valid, labels, trace


@dataclass(frozen=True, slots=True)
class Pair:
    patient: str
    pet_series: str
    ct_series: str
    pet_frame: str
    ct_frame: str
    pairing_source: str
    transform_source: str
    direction: str
    offset_mm: tuple[float, float, float]
    anatomy_source: str | None = None


def align(pet: Volume, ct: Volume, pair: Pair, expected: str) -> tuple[MetaTensor, Tensor, dict]:
    pet.check("PT")
    ct.check("CT")
    require(type(pair) is Pair and digest(pair) == expected, "pair_not_reviewed")
    require(
        pair.patient == pet.series.patient_id == ct.series.patient_id
        and (pair.pet_series, pair.ct_series, pair.pet_frame, pair.ct_frame)
        == (pet.series.series_uid, ct.series.series_uid, pet.frame, ct.frame),
        "pair_identity",
    )
    require(
        pair.direction == "PET_RAS_to_CT_RAS"
        and all(
            type(x) is str and x and x.strip() == x
            for x in (pair.pairing_source, pair.transform_source)
        )
        and type(pair.offset_mm) is tuple
        and len(pair.offset_mm) == 3
        and all(type(x) in (int, float) and isfinite(x) for x in pair.offset_mm),
        "pair_transform",
    )
    a = pet.values.affine.clone()
    a[:3, 3] += torch.tensor(pair.offset_mm, dtype=torch.float64)
    image, ok = _sample(
        MetaTensor(pet.values.as_tensor(), affine=a),
        pet.valid,
        ct.values.affine,
        tuple(ct.values.shape[1:]),
        "zeros",
    )
    ok &= ct.valid
    require(ok.any(), "no_supported_overlap")
    image = MetaTensor(image.as_tensor().masked_fill(~ok, 0), affine=ct.values.affine)
    return (
        image,
        ok,
        {
            "pair": pair,
            "pair_sha256": expected,
            "ct_supported_fraction": int(ok.sum()) / int(ct.valid.sum()),
            "input_peak": float(pet.values.as_tensor()[pet.valid].max()),
            "output_peak": float(image.as_tensor()[ok].max()),
            "anatomical_alignment": "unassessed",
            "pet_affine_ras_mm": pet.values.affine.tolist(),
            "pet_to_ct_grid_affine_ras_mm": a.tolist(),
        },
    )
