"""Validate private sources and project only the authorized predictor fields."""

from __future__ import annotations

import csv
import gzip
import io
import json
from dataclasses import InitVar, dataclass
from math import isfinite
from pathlib import Path

from oncobio_agentfm.cohort_linkage import verify_case_review, verify_documents
from oncobio_agentfm.cohort_sources import (
    Series,
    SourceInventory,
    load_inventory,
    require,
    unique_object,
)
from oncobio_agentfm.prognosis import EligiblePredictors, validate_predictors
from oncobio_agentfm.protocol_audit import AdjudicatedCase
from oncobio_agentfm.research_protocol import FeatureKind, PredictionSetting

from . import digest, policy, protocol, sha

_GATE = object()


@dataclass(frozen=True, slots=True)
class Sources:
    inventory: SourceInventory
    expression: bytes
    lock_sha: str
    synthetic: bool
    gate: InitVar[object]

    def __post_init__(self, gate: object) -> None:
        require(gate is _GATE, "source_gate_required")


def open_sources(paths: dict[str, Path], lock: Path, *, synthetic: bool = False) -> Sources:
    fingerprint = sha(lock.read_bytes())
    require(
        type(synthetic) is bool and (synthetic or fingerprint == policy()["source_lock_sha256"]),
        "unexpected_source_lock",
    )
    inv = load_inventory(paths, lock)
    require(sha(lock.read_bytes()) == fingerprint, "lock_changed")
    if synthetic:
        require(
            all(x.version == "synthetic-v1" for x in inv.receipts)
            and all(p.startswith("SYN-") for p in inv.patient_ids),
            "synthetic_boundary",
        )
    raw = paths["rna_expression"].read_bytes()
    require(
        sha(raw) == next(x.sha256 for x in inv.receipts if x.kind == "rna_expression"),
        "expression_changed",
    )
    return Sources(inv, raw, fingerprint, synthetic, _GATE)


@dataclass(frozen=True, slots=True)
class Expression:
    patient: str
    sample: str
    column: int
    genes: tuple[str, ...]
    values: tuple[float | None, ...]
    namespace: str = "GSE103584_deposited_row_label"
    units: str = "processed_as_deposited"

    def __post_init__(self) -> None:
        require(
            self.namespace == "GSE103584_deposited_row_label"
            and self.units == "processed_as_deposited",
            "assay_semantics",
        )
        require(
            type(self.genes) is tuple
            and self.genes
            and len(set(self.genes)) == len(self.genes)
            and all(type(g) is str and g and g == g.strip() for g in self.genes),
            "gene_identity",
        )
        require(
            type(self.values) is tuple
            and len(self.genes) == len(self.values)
            and all(v is None or (type(v) is float and isfinite(v)) for v in self.values),
            "expression_values",
        )


def _column(source: Sources, patient: str, sample: str) -> Expression:
    inv = source.inventory
    require(
        inv.rna_samples.get(sample) == patient
        and sum(p == patient for p in inv.rna_samples.values()) == 1,
        "ambiguous_sample",
    )
    column = inv.expression_source_columns[patient]
    reader = csv.reader(
        io.StringIO(gzip.decompress(source.expression).decode()), delimiter="\t", strict=True
    )
    require(next(reader)[column] == patient, "wrong_expression_column")
    genes, values = [], []
    for row in reader:
        genes.append(row[0])
        values.append(None if row[column] == "NA" else float(row[column]))
    require(
        sum(x is not None for x in values) == inv.expression_observed_per_patient[patient] > 0,
        "sample_coverage",
    )
    return Expression(patient, sample, column, tuple(genes), tuple(values))


@dataclass(frozen=True, slots=True)
class Row:
    patient: str
    synthetic: bool
    lock_sha: str
    review_sha: str | None
    predictors: EligiblePredictors | None
    series: tuple[Series, ...]
    pair_source: str | None
    expression: Expression | None
    presence: tuple[bool, bool, bool, bool]
    gate: InitVar[object]

    def __post_init__(self, gate: object) -> None:
        require(gate is _GATE, "review_gate_required")

    @property
    def scope(self) -> str:
        return self.predictors.setting.value if self.predictors else "technical"

    @property
    def training_key(self) -> str:
        return digest([self.scope, self.synthetic, self.patient, self.predictors, self.expression])


def _presence(inv: SourceInventory, patient: str) -> tuple[bool, bool, bool, bool]:
    kinds = {s.modality for s in inv.series if s.patient_id == patient}
    return (
        patient in inv.clinical,
        "CT" in kinds,
        "PT" in kinds,
        patient in inv.rna_expression_patients,
    )


def technical_rna(source: Sources, patient: str, sample: str) -> Row:
    x = _column(source, patient, sample)
    return Row(
        patient,
        source.synthetic,
        source.lock_sha,
        None,
        None,
        (),
        None,
        x,
        _presence(source.inventory, patient),
        _GATE,
    )


def authorize(
    source: Sources,
    case: AdjudicatedCase,
    review: tuple[Path, str],
    documents: dict[str, Path],
    setting: PredictionSetting,
) -> Row:
    """Check the full review at the boundary, then discard all outcome fields."""
    inv = source.inventory
    path, expected = review
    verify_case_review(
        case,
        path,
        expected_sha256=expected,
        inventory=inv,
        verified_documents=verify_documents(documents),
    )
    raw = path.read_bytes()
    require(sha(raw) == expected, "review_changed")
    pairings = json.loads(raw, object_pairs_hook=unique_object)["pet_ct_pairings"]
    spec = protocol()
    primary = validate_predictors(
        case.context,
        case.features_for(PredictionSetting.PRETREATMENT),
        setting=PredictionSetting.PRETREATMENT,
        protocol=spec,
    )
    require(isinstance(setting, PredictionSetting), "invalid_setting")
    selected = (
        primary
        if setting is PredictionSetting.PRETREATMENT
        else validate_predictors(
            case.context, case.features_for(setting), setting=setting, protocol=spec
        )
    )
    roles = {f.kind: f.evidence.source_id for f in selected.features}
    ct, pet = roles[FeatureKind.CT], roles[FeatureKind.PET_CT]
    pair_source = None
    if pet is not None and pairings[pet]["ct_evidence"]["source_id"] == ct:
        pair_source = pairings[pet]["pairing_source"]
    series = tuple(s for s in inv.series if s.series_uid in (ct, pet))
    sample = roles.get(FeatureKind.RESECTION_MOLECULAR)
    patient = selected.patient_id
    x = None if sample is None or not source.synthetic else _column(source, patient, sample)
    return Row(
        patient,
        source.synthetic,
        source.lock_sha,
        expected,
        selected,
        series,
        pair_source,
        x,
        _presence(inv, patient),
        _GATE,
    )
