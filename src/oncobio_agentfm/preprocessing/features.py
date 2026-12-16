"""Frozen training-only clinical and expression transforms."""

from __future__ import annotations

import json
from dataclasses import InitVar, dataclass

import torch
from torch import Tensor

from oncobio_agentfm.clinical_baseline import FEATURE_NAMES, ClinicalEncoder
from oncobio_agentfm.cohort_sources import require, unique_object
from oncobio_agentfm.prognosis import ProtocolViolation
from oncobio_agentfm.splitting import split_patient_ids

from . import CONFIG, canonical, implementation, policy, sha
from .review import Row


def _training(rows: tuple[Row, ...]) -> tuple[Row, ...]:
    require(
        type(rows) is tuple and rows and all(type(r) is Row for r in rows), "reviewed_rows_only"
    )
    split = split_patient_ids(r.patient for r in rows)
    require(not split.validation and not split.test, "nontraining_patient")
    require(len({(r.lock_sha, r.synthetic, r.scope) for r in rows}) == 1, "mixed_fit_scope")
    return tuple(sorted(rows, key=lambda r: r.patient))


def vector(row: Row, genes: list[str]) -> tuple[Tensor, Tensor]:
    x = row.expression
    require(
        x is not None and x.patient == row.patient and sorted(x.genes) == genes,
        "gene_or_patient_mismatch",
    )
    lookup = dict(zip(x.genes, x.values, strict=True))
    mask = torch.tensor([lookup[g] is not None for g in genes], dtype=torch.bool)
    values = torch.tensor(
        [lookup[g] if lookup[g] is not None else 0.0 for g in genes], dtype=torch.float64
    )
    return values, mask


def _pca(rows: tuple[Row, ...]) -> dict:
    require(len(rows) >= 3 and all(r.expression is not None for r in rows), "rna_training_support")
    require(len({r.expression.sample for r in rows}) == len(rows), "duplicate_sample")
    genes = sorted(rows[0].expression.genes)
    values, masks = zip(*(vector(r, genes) for r in rows), strict=True)
    x, seen = torch.stack(values), torch.stack(masks)
    complete = seen.all(0)
    keep = complete & (x.amax(0) > x.amin(0))
    require(keep.any(), "no_variable_complete_gene")
    matrix = x[:, keep]
    # Column selection precedes centering. No validation-derived missingness mask.
    mean = matrix.mean(0)
    centered = matrix - mean
    require(torch.isfinite(centered).all(), "unstable_centering")
    _, s, vh = torch.linalg.svd(centered, full_matrices=False)
    limit = max(centered.shape) * torch.finfo(s.dtype).eps * s[0]
    require(
        torch.isfinite(s).all() and s[0] > limit and (len(s) == 1 or s[0] - s[1] > limit),
        "unidentified_component",
    )
    # Fix sign by the first near-maximal absolute loading in lexical order.
    w = vh[0]
    peak = w.abs().max()
    anchor = torch.where(w.abs() >= peak * (1 - 1e-12))[0][0]
    w = w * torch.sign(w[anchor])
    reasons = [
        "missing_training" if not a else "retained" if b else "constant_training"
        for a, b in zip(complete.tolist(), keep.tolist(), strict=True)
    ]
    return {
        "genes": genes,
        "namespace": rows[0].expression.namespace,
        "units": rows[0].expression.units,
        "decision": reasons,
        "indices": torch.where(keep)[0].tolist(),
        "mean": mean.tolist(),
        "weights": w.tolist(),
        "singular_values": s.tolist(),
        "rank": int((s > limit).sum()),
        "components": 1,
    }


_FIT = object()


@dataclass(frozen=True, slots=True)
class Frozen:
    payload: bytes
    identity: str
    lock_sha: str
    gate: InitVar[object]

    def __post_init__(self, gate: object) -> None:
        require(gate is _FIT and sha(self.payload) == self.identity, "unverified_state")

    def read(self, row: Row) -> dict:
        require(type(row) is Row and self.lock_sha == row.lock_sha, "snapshot_mismatch")
        policy()
        state = json.loads(self.payload, object_pairs_hook=unique_object)
        require(
            state["scope"] == row.scope
            and state["synthetic"] is row.synthetic
            and state["config"] == CONFIG
            and state["code"] == implementation(),
            "state_context",
        )
        if row.patient in state["training"]:
            require(state["training"][row.patient] == row.training_key, "training_row_changed")
        return state


def fit(rows: tuple[Row, ...], *, ajcc: int | None = None, rna: bool = False) -> Frozen:
    train = _training(rows)
    policy()
    first = train[0]
    clinical = None
    require(type(rna) is bool, "invalid_rna_request")
    if first.predictors is not None:
        # The deposit does not establish prediction-time processing independence.
        require(not rna or first.synthetic, "deposited_rna_technical_only")
        records = tuple(r.predictors.baseline for r in train)
        encoder = ClinicalEncoder.fit(records, ajcc_version=ajcc)
        clinical = {
            "age_mean": encoder.training_age_mean,
            "edition": encoder.ajcc_version,
            "names": list(FEATURE_NAMES),
            "supported": (encoder.transform(records)[:, 1:] != 0).any(0).tolist(),
            "age_range": [min(b.age_years for b in records), max(b.age_years for b in records)],
        }
    else:
        require(ajcc is None and rna, "technical_rna_only")
    # Cohort-wide hashes are audit material, not part of the fitted parameter identity.
    state = {
        "version": "1.0",
        "config": CONFIG,
        "code": implementation(),
        "scope": first.scope,
        "synthetic": first.synthetic,
        "training": {r.patient: r.training_key for r in train},
        "clinical": clinical,
        "pca": _pca(train) if rna else None,
    }
    payload = canonical(state)
    return Frozen(payload, sha(payload), first.lock_sha, _FIT)


def restore(payload: bytes, expected: str, rows: tuple[Row, ...]) -> Frozen:
    """Require an independently retained digest and the original training projections."""
    train = _training(rows)
    require(type(payload) is bytes and sha(payload) == expected, "state_digest")
    try:
        state = json.loads(payload, object_pairs_hook=unique_object)
        require(
            state["training"] == {r.patient: r.training_key for r in train},
            "state_training_mismatch",
        )
        edition = None if state["clinical"] is None else state["clinical"]["edition"]
        use_rna = state["pca"] is not None
    except (KeyError, TypeError, UnicodeError, json.JSONDecodeError, RecursionError):
        raise ProtocolViolation("state_schema") from None
    # An attacker or accidental edit can change both bytes and a co-located checksum.
    rebuilt = fit(train, ajcc=edition, rna=use_rna)
    require(rebuilt.payload == payload, "state_not_reproduced")
    return rebuilt


def clinical(row: Row, state: Frozen) -> tuple[Tensor, Tensor, dict]:
    c = state.read(row)["clinical"]
    require(
        c is not None and row.predictors is not None and c["names"] == list(FEATURE_NAMES),
        "clinical_not_fitted",
    )
    b = row.predictors.baseline
    x = ClinicalEncoder(c["age_mean"], c["edition"]).transform((b,))[0]
    observed = torch.tensor([True, b.stage.group is not None, b.ecog.score is not None])
    unseen = [
        name
        for name, v, ok in zip(FEATURE_NAMES[1:], x[1:], c["supported"], strict=True)
        if v and not ok
    ]
    return (
        x,
        observed,
        {
            "edition": c["edition"],
            "reasons": [None, b.stage.evidence.missing_reason, b.ecog.evidence.missing_reason],
            "unseen": unseen,
            "outside_age_range": not c["age_range"][0] <= b.age_years <= c["age_range"][1],
        },
    )


def molecular(row: Row, state: Frozen) -> tuple[Tensor | None, Tensor, Tensor]:
    p = state.read(row)["pca"]
    require(p is not None, "rna_not_fitted")
    x, seen = vector(row, p["genes"])
    idx = p["indices"]
    zero = seen & (x == 0)
    if not seen[idx].all():
        return None, seen, zero
    w = torch.tensor(p["weights"], dtype=torch.float64)
    z = x[idx] - torch.tensor(p["mean"], dtype=torch.float64)
    score = (z @ w).reshape(1)
    require(torch.isfinite(score).all(), "nonfinite_projection")
    return score, seen, zero
