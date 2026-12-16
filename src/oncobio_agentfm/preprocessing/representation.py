"""Private, outcome-free representations. No implicit cohort, pairing or completeness filter."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from monai.data import MetaTensor
from torch import Tensor

from oncobio_agentfm.clinical_baseline import FEATURE_NAMES
from oncobio_agentfm.cohort_sources import require
from oncobio_agentfm.prognosis import ProtocolViolation
from oncobio_agentfm.research_protocol import FeatureKind
from oncobio_agentfm.splitting import split_patient_ids

from . import CONFIG, canonical, digest, environment, implementation, sha
from .dicom import decode
from .features import Frozen, clinical, molecular
from .review import Row
from .spatial import Pair, align, ct_view


@dataclass(frozen=True, slots=True)
class ImageReview:
    review_sha: str
    ct_sha: str
    pet_sha: str | None
    pair: Pair | None
    alignment_sha: str | None = None


def _verify_alignment(review: ImageReview, assessment: bytes | None) -> None:
    """Require a separately retained, outcome-blind assessment of this exact mapping."""
    require(type(assessment) is bytes, "alignment_document_required")
    require(sha(assessment) == review.alignment_sha, "alignment_document_changed")
    expected = {
        "schema_version": "1.0",
        "evidence_type": "anatomical_correspondence",
        "case_review": review.review_sha,
        "ct_snapshot": review.ct_sha,
        "pet_snapshot": review.pet_sha,
        "mapping": review.pair,
        "outcome_blind": True,
        "accepted": True,
    }
    require(assessment == canonical(expected), "alignment_assertion_mismatch")


@dataclass(frozen=True, slots=True)
class Representation:
    tensors: dict[str, Tensor]
    masks: dict[str, Tensor]
    manifest: dict
    identity: str

    def validate(self) -> None:
        require(
            self.identity == digest([self.manifest, self.tensors, self.masks]),
            "representation_changed",
        )
        slots = self.manifest["slots"]
        require(
            set(slots) == {"ct", "pet", "clinical", "rna"}
            and set(self.tensors) == {k for k, v in slots.items() if v["built"]},
            "slot_contract",
        )
        expected_masks = set(self.tensors)
        if "mask_order" in slots["rna"]:
            expected_masks.update(("rna", "rna_zero"))
        require(set(self.masks) == expected_masks, "mask_contract")
        if "rna" in expected_masks:
            seen, zero = self.masks["rna"], self.masks["rna_zero"]
            require(
                seen.dtype == zero.dtype == torch.bool
                and seen.shape == zero.shape == (len(slots["rna"]["mask_order"]),)
                and not (zero & ~seen).any(),
                "rna_mask_contract",
            )
        for name, x in self.tensors.items():
            mark = self.masks[name]
            slot = slots[name]
            trace = slot["lineage"]
            require(
                slot["source_present"]
                and slot["qc"] == "pass"
                and slot["technical"] == "usable"
                and slot["admission"]
                == (
                    "technical_only"
                    if self.manifest["scope"] == "technical"
                    else "eligible_evidence"
                )
                and trace["shape"] == list(x.shape)
                and trace["dtype"] == str(x.dtype)
                and trace["tensor_sha256"] == digest(x)
                and trace["mask_sha256"] == digest(mark),
                "lineage_mismatch",
            )
            require(
                mark.dtype == torch.bool and x.device.type == "cpu" and torch.isfinite(x).all(),
                "invalid_tensor",
            )
            if name in ("ct", "pet"):
                require(
                    isinstance(x, MetaTensor)
                    and x.meta.get("space") == "RAS"
                    and not x.has_pending_operations
                    and x.dtype == torch.float32
                    and x.ndim == 4
                    and x.shape[0] == 1
                    and x.shape == mark.shape
                    and mark.any()
                    and torch.isfinite(x.affine).all()
                    and trace["affine_ras_mm"] == x.affine.tolist()
                    and trace["spacing_mm"] == x.affine[:3, :3].norm(dim=0).tolist()
                    and trace["units"] == ("HU" if name == "ct" else "SUVbw_g_ml")
                    and not x.as_tensor()[~mark].any(),
                    "spatial_contract",
                )
            else:
                require(
                    x.dtype == torch.float64
                    and x.shape == ((12,) if name == "clinical" else (1,))
                    and trace["state_sha256"] == self.manifest["state"]
                    and trace["names"] == (list(FEATURE_NAMES) if name == "clinical" else ["PC1"])
                    and mark.ndim == 1
                    and len(mark) == len(slots[name]["mask_order"]),
                    "tabular_contract",
                )
        if "pet" in self.tensors:
            require(
                "ct" in self.tensors
                and not (self.masks["pet"] & ~self.masks["ct"]).any()
                and self.tensors["ct"].shape == self.tensors["pet"].shape
                and torch.equal(self.tensors["ct"].affine, self.tensors["pet"].affine),
                "reference_lattice",
            )


def build(
    row: Row,
    state: Frozen,
    *,
    ct: tuple[bytes, ...] | None = None,
    pet: tuple[bytes, ...] | None = None,
    review: ImageReview | None = None,
    expected: str | None = None,
    alignment: bytes | None = None,
) -> Representation:
    """Materialize permitted inputs, retaining reasons for optional withholding."""
    require(type(state) is Frozen, "reviewed_fit_required")
    fitted = state.read(row)
    p = row.predictors
    roles = {f.kind: f.evidence for f in p.features} if p else {}
    tensors, masks, slots = {}, {}, {}
    for name, present, kind in zip(
        ("clinical", "ct", "pet", "rna"),
        row.presence,
        (None, FeatureKind.CT, FeatureKind.PET_CT, FeatureKind.RESECTION_MOLECULAR),
        strict=True,
    ):
        item = roles.get(kind)
        admission = "technical_only" if p is None else "eligible_evidence"
        reason = "not_assessed"
        if p and kind is not None:
            if item is None:
                admission, reason = "prohibited", "forbidden_role"
            elif not item.is_present:
                admission, reason = "missing", item.missing_reason.value
        slots[name] = {
            "source_present": present,
            "admission": admission,
            "technical": "unassessed",
            "built": False,
            "qc": reason,
            "source_ref": item.source_id if item else None,
            "lineage": {},
        }

    def add(name: str, x: Tensor, mask: Tensor, units: str, order: list, trace: dict) -> None:
        tensors[name], masks[name] = x, mask
        trace.update(
            dtype=str(x.dtype),
            shape=list(x.shape),
            units=units,
            tensor_sha256=digest(x),
            mask_sha256=digest(mask),
        )
        if isinstance(x, MetaTensor):
            trace.update(
                axes=["channel", "column", "row", "slice"],
                affine_ras_mm=x.affine.tolist(),
                spacing_mm=x.affine[:3, :3].norm(dim=0).tolist(),
            )
        else:
            trace.update(
                axes=["feature"],
                names=list(FEATURE_NAMES) if name == "clinical" else ["PC1"],
                state_sha256=state.identity,
            )
        slots[name].update(
            built=True, technical="usable", qc="pass", mask_order=order, lineage=trace
        )

    if p is None:
        require(ct is pet is review is expected is alignment is None, "technical_rna_scope")
    else:
        require(
            type(review) is ImageReview
            and digest(review) == expected
            and review.review_sha == row.review_sha,
            "image_review_required",
        )
        x, seen, trace = clinical(row, state)
        slots["clinical"]["source_ref"] = row.review_sha
        add("clinical", x, seen, "decades_and_indicators", ["age_years", "stage", "ecog"], trace)
        selected = {s.modality: s for s in row.series}
        volume = decode(selected["CT"], ct, review.ct_sha)
        require(
            volume.mapping["dicom_acquisition_dates"]
            == [roles[FeatureKind.CT].acquired_on.strftime("%Y%m%d")],
            "ct_acquisition_axis",
        )
        hu, _, valid, _, trace = ct_view(volume)
        trace.update(
            series=asdict(volume.series),
            frame=volume.frame,
            instances=volume.instances,
            snapshot=volume.snapshot,
            conversion=volume.mapping,
            volume_sha256=volume.seal,
        )
        add("ct", hu, valid, volume.units, [], trace)
        if not roles[FeatureKind.PET_CT].is_present:
            require(
                pet is review.pet_sha is review.pair is alignment is review.alignment_sha is None,
                "unexpected_pet",
            )
        elif pet is None:
            slots["pet"]["qc"] = "pixels_unavailable"
        else:
            try:
                pair = review.pair
                require(
                    type(pair) is Pair
                    and row.pair_source
                    and pair.pairing_source == row.pair_source,
                    "reviewed_component_required",
                )
                require(
                    type(pair.anatomy_source) is str
                    and all(
                        type(ref) is str and ref and ref.strip() == ref
                        for ref in (pair.anatomy_source, pair.pairing_source, pair.transform_source)
                    )
                    and len({pair.anatomy_source, pair.pairing_source, pair.transform_source}) == 3,
                    "anatomy_review_required",
                )
                _verify_alignment(review, alignment)
                pt = decode(selected["PT"], pet, review.pet_sha)
                require(
                    pt.mapping["dicom_acquisition_dates"]
                    == [roles[FeatureKind.PET_CT].acquired_on.strftime("%Y%m%d")],
                    "pet_acquisition_axis",
                )
                image, ok, trace = align(pt, volume, pair, digest(pair))
                trace.update(
                    series=asdict(pt.series),
                    anatomical_alignment="reviewed_assertion",
                    assessment_sha256=review.alignment_sha,
                    frame=pt.frame,
                    instances=pt.instances,
                    snapshot=pt.snapshot,
                    conversion=pt.mapping,
                    volume_sha256=pt.seal,
                )
                add("pet", image, ok, pt.units, [], trace)
            except ProtocolViolation as exc:
                slots["pet"].update(qc=exc.code, technical="withheld")
    if p and not row.synthetic and slots["rna"]["admission"] == "eligible_evidence":
        slots["rna"].update(technical="withheld", qc="deposited_rna_technical_only")
    if row.expression is not None:
        slots["rna"]["source_ref"] = row.expression.sample
        if fitted["pca"] is None:
            slots["rna"]["qc"] = "no_frozen_projection"
        else:
            score, seen, zero = molecular(row, state)
            masks["rna_zero"] = zero
            masks["rna"] = seen
            genes = fitted["pca"]["genes"]
            if score is None:
                slots["rna"].update(
                    qc="missing_retained_gene", technical="withheld", mask_order=genes
                )
            else:
                add(
                    "rna",
                    score,
                    seen,
                    "centered_deposited_scale",
                    genes,
                    {"column": row.expression.column, "row_sha256": digest(row.expression)},
                )
    split = split_patient_ids([row.patient])
    manifest = {
        "schema_version": "1.0",
        "privacy": "PRIVATE_DO_NOT_COMMIT",
        "patient": row.patient,
        "partition": next(k for k, v in asdict(split).items() if v),
        "scope": row.scope,
        "synthetic": row.synthetic,
        "projection": row.training_key,
        "snapshot": row.lock_sha,
        "review": row.review_sha,
        "image_review": expected,
        "state": state.identity,
        "protocol": p.protocol_sha256 if p else None,
        "code": implementation(),
        "config": CONFIG,
        "runtime": environment(),
        "slots": slots,
        "downstream": "not_assessed",
    }
    result = Representation(tensors, masks, manifest, digest([manifest, tensors, masks]))
    result.validate()
    return result
