# Evidence scope

`source_availability.json` is a real, aggregate inspection of four public source snapshots
retrieved on 2026-11-07: TCIA clinical CSV, NBIA series metadata, GEO sample metadata and
the processed RNA expression matrix. Exact byte hashes and source versions are recorded in
`configs/cohort/nsclc_source_lock_v1.json`. It audits overlap, unresolved series selection,
matrix missingness, raw vital-status labels and descriptive complete-source selection.
Its `endpoint_feasibility` section checks clinical date syntax, recorded-status consistency
and explicitly hypothetical CT-plus-interval surgery arithmetic. It never creates OS targets
or promotes matching intervals to validated events. See the [scope decision](../cohort_feasibility.md).
`source_flow.md` visualizes its source denominator. Neither artifact establishes clinical
eligibility or valid OS events; those fields are explicitly unassessed, not zero.

`cohort_validation.json` is independently recomputed synthetic software evidence:

```bash
python -m oncobio_agentfm.cohort_validation --check-report docs/evidence/cohort_validation.json
```

See [the cohort audit](../cohort_audit.md) for definitions and interpretation. CI uses
invented sources only; it does not redownload real data or recertify a public-source snapshot.
Private manifests, adjudication documents and patient review records remain local.

`temporal_validation.json` is generated from invented cases by
`python -m oncobio_agentfm.protocol_validation`. It includes the protocol's exact
SHA-256 fingerprint, expected/observed rejection codes, aggregate synthetic
counts, training-only horizon screens and metric-specific paired-cohort feasibility checks. It reports no patient performance. Recompute and compare it with:

```bash
python -m oncobio_agentfm.protocol_validation --check-report docs/evidence/temporal_validation.json
```

`source_schema_audit.json` records an inspection on 2026-10-15 of the public
[TCIA clinical CSV](https://www.cancerimagingarchive.net/wp-content/uploads/NSCLCR01Radiogenomic_DATA_LABELS_2018-05-22_1500-shifted.csv).
It contains its checksum, headers, stage vocabulary and aggregate raw-release budget, not the CSV or patient rows.
The raw hash partitions have 145/32/34 records and 45/10/8 dead labels. Those are
administrative release counts, not eligible OS events, landmark counts or 730-day outcomes.
Clinical data attribution: Bakr et al.,
[TCIA dataset DOI](https://doi.org/10.7937/K9/TCIA.2017.7hs46erv),
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Schema metadata were
summarized into this report; row-level dates, IDs and outcomes are excluded.

The CSV inspection is **not** a temporal eligibility validation. Its status remains
`NOT_ESTABLISHED` / `BLOCKED_PENDING_SOURCE_ADJUDICATION`. The ordinary test suite
does not redownload or authenticate TCIA data. Unknown local provenance or changed
headers require renewed source review. Acquisition dates do not prove result availability.

New reports use exclusive creation and cannot overwrite an existing file. Local
source/adjudication reports belong under ignored `outputs/`; aggregate reports are
not automatically safe for public release. Any intentionally revised public snapshot
must be separately reviewed with its protocol version and evidence scope.
CI artifacts contain synthetic evidence only.

The revised synthetic report records 58 temporal checks, 10 metric-feasibility probes
and five source-consistency probes. The latter check cutoff-policy evidence/cohort
consistency and contradictory treatment/surgery after death. Missing or duplicated original
imaging roles cannot bypass the frozen-baseline selection check.
A PASS means the observed guard/status behavior matches the expected synthetic behavior.
It does not mean every metric is estimable. `NOT_ESTIMABLE`, `WITHHELD_BY_PROTOCOL`,
`NOT_ASSESSED` and `OUTCOME_PREREQUISITES_MET` are distinct outcomes. Precision remains
`NOT_ESTABLISHED`; prediction outputs have not been validated or scored. The protocol
documents the revision and its justification. Calibration group support is unassessed
without frozen training/evaluation risk inputs.

`source_reproduction.json` is computed by the independent standard-library calculator in
`tools/reproduce_source_audit.py`, using the exact locked source bytes. It checks reported
numeric facts without importing the cohort implementation. Pooled and R01/AMC-stratified
selection summaries are descriptive; AMC has no complete-source comparison group.
The missing-date count is explicitly missing **SeriesDate**, not missing AcquisitionDate.
The synthetic cohort snapshot now includes 25 probes, including citation resolution,
immutable source inventory, coordinate stability and explicit paired-CT/RNA source checks.

## Preprocessing evidence

| Evidence level | Files and interpretation |
|---|---|
| Synthetic correctness | [A–H report](preprocessing.json) and [PET profile](pet_profile.svg). All 81 comparisons use invented values, known geometry or expected rejection codes. |
| Real imaging feasibility | [CT and PET aggregate](imaging_feasibility.json) and [schema](../../schemas/imaging_feasibility.schema.json). One CT stack (242 instances) failed `spacing_conflict`. One PET stack (257 instances) failed `irregular_grid`. Both plane conversions matched independently rounded values. PET was examined in Bq/mL only. Neither stack was accepted. |
| Clinical evidence admission | Requires independent, time-specific source review under the [prognostic protocol](../research_protocol.md). Technical evidence and source presence alone cannot admit predictors. Eligibility and event counts remain unknown. |
| Clinical validation | No outcome evaluation, clinical performance, deployment safety or utility was assessed. |

The separate [four-source audit](source_preprocessing.json) records metadata and technical RNA support on the deposited scale. The training-only filter retained 5,471 genes. **42/43 held-out projections were withheld**, comprising 20/21 validation and 22/22 test. The split, filter, test population and no-imputation rule are unchanged.

The source lock covers the original four files. The two convenience stacks were checked against the series inventory and transfer manifests. They have no historical pixel lock or asserted pairing. Zero accepted stacks in this probe cannot determine the cohort-wide volume count. A null count denotes an unresolved quantity. An absent PET spacing tag and its uncomputable disagreement are also null.

Run `python -m pytest tests/test_imaging_feasibility.py` from the repository root to check the released aggregate and its scope. CI exercises offline checks only. It neither retrieves original images nor repeats real-source measurements. The [methods and reproduction notes](../preprocessing.md) explain the fixed thresholds, attribution and separate synthetic and source commands.
