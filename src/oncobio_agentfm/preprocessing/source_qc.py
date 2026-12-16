"""Local aggregate technical checks for the reviewed NSCLC source lock."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
from collections import Counter
from pathlib import Path

import torch

from oncobio_agentfm.cohort_sources import require
from oncobio_agentfm.protocol_audit import write_report
from oncobio_agentfm.splitting import split_patient_ids

from . import CONFIG, ROOT, implementation, sha
from .features import fit, molecular
from .review import Sources, open_sources, technical_rna


def projection_support(src: Sources) -> dict:
    """Measure coverage under the fixed rule. No clinical inputs or outcomes."""
    lookup = {p: sample for sample, p in src.inventory.rna_samples.items()}
    require(len(lookup) == len(src.inventory.rna_samples), "ambiguous_sample")
    parts = split_patient_ids(lookup)

    def select(patient: str):
        return technical_rna(src, patient, lookup[patient])

    train = tuple(select(p) for p in parts.train)
    state = fit(train, rna=True)
    axis = state.read(train[0])["pca"]
    held = (*parts.validation, *parts.test)
    withheld = 0
    missing = 0
    support = {}
    for name in ("validation", "test"):
        patients = getattr(parts, name)
        failures = cells = 0
        for patient in patients:
            score, seen, _ = molecular(select(patient), state)
            gaps = int((~seen[axis["indices"]]).sum())
            require((score is None) == (gaps > 0), "projection_support_mismatch")
            failures += int(score is None)
            cells += gaps
        support[name] = {
            "columns": len(patients),
            "withheld": failures,
            "missing_retained_cells": cells,
        }
        withheld += failures
        missing += cells
    return {
        "scope": "technical_only",
        "training_columns": len(train),
        "held_out_columns": len(held),
        "retained_genes": len(axis["indices"]),
        "training_rank": axis["rank"],
        "by_partition": support,
        "training_decisions": {
            k: axis["decision"].count(k)
            for k in ("retained", "missing_training", "constant_training")
        },
        "held_out_missing_cells": missing,
        "held_out_withheld": withheld,
    }


def report(directory: Path) -> dict:
    paths = {
        k: directory / v
        for k, v in {
            "clinical": "clinical.csv",
            "imaging": "nbia-series.json",
            "rna_metadata": "geo-family.soft.gz",
            "rna_expression": "rna-expression.tsv.gz",
        }.items()
    }
    src = open_sources(paths, ROOT / "configs/cohort/nsclc_source_lock_v1.json")
    inv = src.inventory
    metadata = paths["rna_metadata"].read_bytes()
    require(
        sha(metadata) == next(r.sha256 for r in inv.receipts if r.kind == "rna_metadata"),
        "metadata_changed",
    )
    soft = gzip.decompress(metadata).decode().splitlines()
    for term in ("TopHat2", "Cufflinks", "Genome_build: hg19"):
        require(
            sum(s.startswith("!Sample_data_processing = ") and term in s for s in soft)
            == len(inv.rna_samples),
            "processing_description_changed",
        )
    reader = csv.reader(io.StringIO(gzip.decompress(src.expression).decode()), delimiter="\t")
    n = len(next(reader)) - 1
    counts = Counter()
    for row in reader:
        observed = torch.tensor([float(v) for v in row[1:] if v != "NA"], dtype=torch.float64)
        counts["numeric_zero"] += int((observed == 0).sum())
        counts["negative"] += int((observed < 0).sum())
        counts["noninteger"] += int((observed != observed.round()).sum())
        counts["observed"] += observed.numel()
        counts[
            "all_missing" if not len(observed) else "complete" if len(observed) == n else "partial"
        ] += 1
    require(
        counts["observed"] + inv.expression_missing_cells == n * inv.expression_rows,
        "denominator_mismatch",
    )
    images = {}
    for modality in ("CT", "PT"):
        owners = Counter(s.patient_id for s in inv.series if s.modality == modality)
        images[modality] = {
            "series": sum(owners.values()),
            "patients": len(owners),
            "multiple_candidates": sum(v > 1 for v in owners.values()),
            "admissible_volumes": None,
        }
    return {
        "schema_version": "1.0",
        "scope": "locked_source_aggregate",
        "source_lock": src.lock_sha,
        "config": CONFIG,
        "code": implementation(),
        "images": images,
        "source_patients": len(inv.patient_ids),
        "projection_support": projection_support(src),
        "rna": {
            "columns": n,
            "samples": len(inv.rna_samples),
            "rows": inv.expression_rows,
            "missing": inv.expression_missing_cells,
            "cells": {k: counts[k] for k in ("observed", "numeric_zero", "noninteger", "negative")},
            "gene_rows": {k: counts[k] for k in ("all_missing", "partial", "complete")},
            "assay": "RNA-Seq",
            "metadata": "hg19 TopHat2 Cufflinks",
            "deposited_scale": "unresolved",
            "annotation_release": None,
            "clinical_release_count": None,
        },
        "eligible_patients": None,
        "validated_events": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(
        args.output.resolve().is_relative_to((ROOT / "outputs").resolve()), "local_output_required"
    )
    write_report(args.output, report(args.source_dir))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, EOFError, csv.Error, KeyError):
        raise SystemExit("source_check_failed") from None
