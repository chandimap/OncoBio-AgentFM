# NSCLC preprocessing validity

Can a representation retain physical units, clinical timing, feature identity and training independence across heterogeneous sources? The [policy](../configs/preprocessing/nsclc_v1.json) binds this implementation to the [prognostic protocol](research_protocol.md) and the [source inventory](cohort_audit.md). Neither endpoint feasibility nor the definition of any analysis population changes. The unit of partitioning remains a patient.

## What the evidence supports

| Question | Evidence | Conclusion |
|---|---|---|
| Do specified operations recover known answers? | [Synthetic experiments A–H](evidence/preprocessing.json) and [PET profile](evidence/pet_profile.svg) | All 81 comparisons met their fixture criteria. These include expected refusals. |
| Can real images be converted and stacked? | [Two separate convenience stacks](evidence/imaging_feasibility.json) | Plane arithmetic agreed at float32 precision. Neither stack met the geometry policy. Real SUVbw was never computed. |
| Can a clinical predictor be admitted at a specified time? | Independent source review, provenance, time and role checks under the [protocol](research_protocol.md) | Unresolved for these investigations. The [inventory and RNA audit](evidence/source_preprocessing.json) describes technical availability. Eligible patients and validated events remain unknown. |
| Has clinical performance been validated? | No adjudicated outcome evaluation or clinical utility study | No. Successful software checks provide no estimate of prognosis, safety or benefit. |

## Synthetic experiments and reproduction

Run from an editable checkout with the development dependencies. The output directory must be new.

```bash
python -m oncobio_agentfm.preprocessing.validation --output-dir outputs/preprocessing-run
python -m oncobio_agentfm.preprocessing.validation --check docs/evidence/preprocessing.json
python -m pytest
```

The [synthetic report](evidence/preprocessing.json) contains expected values, observations, absolute errors for scalar comparisons, tolerances and rejection codes. Its [schema](../schemas/preprocessing_validation.schema.json) is checked during testing. The check command regenerates the report and figure. An exact assertion has null tolerance. Scalar comparisons retain the independent analytic target and an absolute tolerance. Run-specific operating system and dependency versions are in `environment.json`. Synthetic results refer only to these fixtures.

| Experiment | Deliberate challenge | Interpretation of the observed result |
|---|---|---|
| A | Signed and unsigned stored integers, five rescale maps, reversed delivery | Maximum absolute error was 0 HU. Neither an absent slope nor an already converted input passed. |
| B | Rotated anisotropic CT and 27-voxel cuboid | Refinement produced 162 voxels. Volume stayed 162 mm³ and RAS widths stayed 6, 3, 9 mm. The cropped target retained full support. |
| C | Injection and scan separated by midnight and exactly one half-life | Activity conversion and explicit BW yielded 4 g/mL. Unsupported counts and repeat normalization failed. |
| D | Equal shapes and 1 mm physical offset | Supported CT centres changed from 8/9 to all. The half-cell shift reduced the peak to 2 g/mL. |
| E | Both held-out partitions contain extreme valid ages and unobserved categories | The age centre remained 60 years. Valid but unsupported levels were flagged. |
| F | Three training samples and 64 gene labels, with separate expression and event edits | Two varying complete columns, one identifiable component. A second 3 × 64 matrix retained all 64 features at rank one. The training state was unchanged under both challenges. |
| G | Absent sources, measured zero, missing cells, unavailable alignment and forbidden input | Sparse records retained independent observation, admission and QC states. |
| H | Repeated construction, changed pixels, policy and state | Repeated hashes matched locally. Pixel, policy, state and rehashed-mean edits were rejected. |

![Measured PET central line profiles at three supplied translations](evidence/pet_profile.svg)

Crosses denote CT centres without complete PET support. The line breaks there. The plots refer to the same sampled synthetic point. A peak can change even under a correctly specified resampling operation. The reference location is the independently defined CT landmark. These measurements cannot establish lesion registration, scanner calibration, uptake repeatability or clinical utility.

## Real imaging feasibility

The [aggregate report](evidence/imaging_feasibility.json) summarizes one CT series and one PET series (DICOM modality `PT`) from the TCIA NSCLC Radiogenomics collection. The original convenience selection was repeated without substitutions. Selection used series descriptions, image counts and file sizes within each modality independently. No pair was asserted. The two probes cannot estimate a cohort acceptance rate or the number of clinically admissible volumes.

| Observed quantity | CT | PET |
|---|---:|---:|
| Verified single-frame instances | 242 | 257 |
| Valid pixels checked | 63,438,848 | 4,210,688 |
| Distinct rescale slopes | 1 | 257 |
| Maximum absolute difference from float64 reference | 0 HU | 0.01560000004 Bq/mL |
| Differences after rounding the reference to float32 | 0 | 0 |
| Min / mean / max projected gap (mm) | 1.25 / 1.25 / 1.25 | 3.229980 / 3.270000 / 3.329987 |
| Largest gap deviation from the mean (mm) | 0 | 0.059987 |
| Largest 3D position residual (mm) | 0 | 0.040038 |
| SpacingBetweenSlices (mm) | 5.00 | Absent |
| First stack rejection | `spacing_conflict` | `irregular_grid` |

**Plane arithmetic.** A separate NumPy reference read signed little-endian samples directly, checked padding masks and applied each plane's slope and intercept in float64. Both paths used pydicom metadata. The isolated plane call used a multiplier of one. All 67,649,536 valid values agreed with the reference rounded to float32. The PET difference measures rounding of activity concentration in Bq/mL. It provides no test of SUV conversion or scanner calibration.

**Stack construction.** The CT spacing tag disagreed with the projected step by 3.75 mm. PET failed both residual checks before SUV mapping. Its absent UTC offset is a separate incompatibility with the supported clock convention. No second rejection is attributed to the decoder. Neither stack was repaired, regridded or used for a clinical representation. No tumor mask, anatomical correspondence or endpoint was evaluated.

**Provenance and replay.** Membership, counts, transfer-manifest checksums and consistency with the locked series inventory were checked locally. The four-source lock contains inventory metadata and no historical pixel digest. Matching transfer checksums cannot authenticate a historical image version. The [closed schema](../schemas/imaging_feasibility.schema.json) and `python -m pytest tests/test_imaging_feasibility.py` check the published counts, units, residuals, scope and provenance fields offline. They cannot replay private pixel arithmetic. The synthetic generator never creates or overwrites these observations.

## Private input and output contract

`review.open_sources` reuses the four byte locks and `load_inventory`. The synthetic switch accepts only invented source versions and names. `review.authorize` checks externally retained review and document digests with `verify_case_review`. It uses the same pretreatment gate in both settings and the original frozen-feature gate at day 30. The inherited assertion ledger contains follow-up. Only the outcome-free predictor projection crosses into fitting. The trust boundary is an independently reviewed local ledger. Checksums verify identity but cannot authenticate the facts, detect all aliases or prove that a clinical review was complete.

`features.fit` accepts only reviewed training rows from a single scope and inventory. It recomputes `split_patient_ids` with the inherited defaults. Supply the complete, prespecified training subset for the intended comparison. The routine cannot establish that subgroup choice was free of selection bias. `Frozen.payload` is private canonical JSON. `restore` requires a separately retained SHA-256 and exact training projections. Never obtain the expected digest from the untrusted payload. Restoration recomputes the requested fit solely on those authorized rows and demands exact canonical equality. This can reject a numerically equivalent state on another backend. An ordinary held-out transform never invokes restoration or fitting. Full source receipts remain in the audit trail, outside the statistical state, so changed held-out values do not change fitted identity.

`representation.build` accepts the projected row, frozen state and the exact selected DICOM bytes. A separately retained digest covers `ImageReview`, including the case review fingerprint, sorted per-instance SHA-256 list digest for each available stack, and any reviewed `Pair`. A PET representation also requires an independent local assertion in canonical JSON bytes. Bind its SHA-256 in `ImageReview.alignment_sha`. The exact fields are `schema_version` (1.0 string), `evidence_type` (anatomical_correspondence), `case_review`, `ct_snapshot`, `pet_snapshot`, `mapping` (the full directed Pair), `outcome_blind` and `accepted` (both true). Missing, altered or discordant assertions withhold PET without discarding CT. The three distinct local references for component pairing, transform and anatomy must be resolved by review. The implementation checks the referenced assertion, byte identities and bindings. It cannot judge the anatomy or independently certify an external document. This pathway supports a common acquisition calendar and the reviewed diagnostic CT as paired CT. It withholds a different paired component or a conflicting DICOM date rather than using a series date.

The [private manifest schema](../schemas/representation.schema.json) describes four slots, including source presence, evidence admission, technical status, construction, missingness, QC and lineage. `downstream` remains unassessed. An unavailable optional input has no measurement tensor. A rejected required input raises a fixed diagnostic. Preserve these failures and their denominators in local review. A computed representation does not enter an analysis cohort automatically. There is no batching placeholder, fusion, outcome join or predictive score. Validate the bound tensors again after transport. Never commit patient manifests, fitted states, inputs, review digests or local reports.

## Physical model

Only complete classic CT or PET Image Storage series with explicit or implicit little-endian native single frames, 16 allocated bits, MONOCHROME2 and verified ownership are supported. CT permits 12 or 16 stored bits, PET requires 16. pydicom handles stored signedness. The stack rejects duplicate SOP instances, conflicting metadata, lossy declarations, alternative quantitative maps, enhanced frames and unsupported image types. CT requires an original primary single-energy axial HU declaration. For each plane, evaluate `m × stored + b` exactly once in float64 and store float32. Mask padding and its inclusive range in the stored domain. A masked numeric zero is just storage. Preserve the HU tensor separately from the inherited clipped [−1000, 400] HU to [0, 1] transform.

### Representing a stack with one affine

Spatial arrays have axes `[channel, column, row, slice]`. Increasing column follows the first orientation vector and the second pixel-spacing entry. Increasing row uses the other vector and the first spacing. Sort by the projection of ImagePositionPatient onto the normalized cross product. The first voxel centre sets the origin. Flip LPS world x and y, including translation, to obtain RAS millimetres. Keep the acquisition axes, including rotations. No shape-based orientation inference occurs. The direction norm and orthogonality checks have a separate dimensionless tolerance of 10⁻⁵.

The fixed **0.001 mm** (1 µm) rule limits how much geometry the native straight, regular grid may discard. For the ordered positions `pᵢ` and unit normal `n`, let `dᵢ = (pᵢ₊₁ − pᵢ) · n` and let `d` be their arithmetic mean. The following checks apply to the supported classic single-frame series.

- Every `dᵢ` must exceed 0.001 mm. The maximum `|dᵢ − d|` and the maximum Euclidean distance from `pᵢ` to `p₀ + i d n` must each be at most 0.001 mm. The second condition catches accumulated or in-plane drift that projected increments can miss.
- Each present `SpacingBetweenSlices` must be positive and agree with `d` within 0.001 mm. Absence provides no independent confirmation. DICOM defines centre spacing separately from nominal `SliceThickness`. Neither quantity overrides measured positions here.

This is a conservative engineering choice for representing stored coordinates with a single affine. DICOM defines the geometry and [decimal encoding](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/sect_6.2.html) without prescribing this cutoff. The value is small relative to the sampled gaps and bounds discarded displacement in physical units. It has no empirical claim to optimality, scanner accuracy, clinical acceptability or registration precision. Coordinate rounding, shear or variable bed spacing can exclude usable images. A regular but systematically wrong lattice can pass. Synthetic displacement probes at 0.0009 and 0.0011 mm bracket the implemented decision. They do not establish generalizability. The two observed failures were retained without tuning.

The native full field is the default. Technical refinement divides each voxel cell by a positive integer up to four per axis. The cap bounds memory amplification on a CPU. Index `j` maps to `(j + 0.5)/f − 0.5`. The CT border is replicated only within its original outer faces. MONAI SpatialResample uses trilinear sampling for intensities and nearest for labels. A resampled validity weight below 1 − 10⁻⁶ is excluded to avoid mixing padding into supported measurements. A binary technical mask needs the exact lattice, frame, ordered references and one face-connected target. The volume is the voxel count times the absolute affine determinant. A relative discrepancy above 10⁻⁶ rejects this exact cell subdivision. RAS extents use the extrema of occupied centres plus the projected width of one cell along each world axis. This remains valid for noncuboid masks on rotated lattices. Pending spatial operations and conflicting coordinate-space labels are rejected. Round crop margins outward in mm, clip at the field boundary and require 100% target retention. Check the translated origin within 10⁻⁶ mm. A clipped margin is reported separately from any loss of target. Cropping cannot recover an already truncated lesion. No research mask drives the clinical pathway.

### PET units and correspondence

The supported static FDG subset (`STATIC/IMAGE`) requires ATTN, DECY, START, one unambiguous tracer declaration, positive slope and zero intercept. Enhanced, coded-tracer, private scaling, count-based, dynamic, ADMIN, ambiguous or missing mappings are outside this subset. The explicit GML/BW pathway applies only the stored-value rescale. It retains the same frame, tracer, dose, weight and clock checks as the concentration pathway. This is stricter than DICOM's default for missing SUVType. Other SUV definitions are withheld. For both pathways, a reviewed common scan start must match acquisition and series date/time at whole-second precision, with an explicit consistent UTC offset, dated administration and no conflicting redundant clocks. This intentionally excludes many valid multi-bed protocols.

The supported convention places FrameReferenceTime at an effective activity time `r` milliseconds after the common acquisition start, inside a positive frame duration. The recorded DecayFactor must agree with `2^(r / (1000 h))` within 10⁻⁶ relative for half-life `h` in seconds. This is a consistency check for a rounded decimal encoding of this particular convention. The factor is already applied. It never multiplies the measured signal again. DICOM permits other reference-time conventions. A matching number cannot validate calibration or establish which convention the scanner used. The local review must support this interpretation.

With activity concentration `C` in Bq/mL, dose `D` in Bq at administration, mass `W` in kg, elapsed time `t` and half-life `h` in seconds, compute `Dstart = D × 2^(−t/h)` and `SUVbw = C × 1000 W / Dstart` in g/mL. Already START-corrected image values receive no additional decay. The inclusive 6582–6588 second screen covers rounded 109.7–109.8 minute fluorine-18 descriptions. It is a narrow unit and tracer consistency screen. It does not verify residual syringe activity, vendor calibration or dose transcription.

**Scope of the PET checks.** DICOM permits GML with an omitted SUV type to default to BW. This implementation requires explicit BW to keep the normalization convention observable. It refuses an SUV type on BQML. Both paths demand the same positive mass, administered dose and mutually consistent frame metadata across the series, even where no dose scaling is performed. The tracer text allowlist and exclusions for coded tracers and vendor-specific scaling limit portability.

DICOM defines a shared decay reference but allows implementation-dependent frame reference times. Equating the series and acquisition clocks and using `0 < r ≤ frame duration` are additional local assumptions. The 1 ppm check is a numerical agreement screen under those assumptions. Rounding, multi-bed timing or another legitimate time convention can fail it. Neither DICOM nor the QIBA example makes that tolerance a universal SUV acceptance test. Treat a refusal as unsupported input for this pathway. A passing factor alone cannot verify timing conventions, dose, tracer identity or quantitative validity.

`Pair` maps PET RAS points to CT RAS by a documented translation in mm. Left-compose that transform with the PET affine before sampling on the CT grid. Use zero outside the field with a separate support mask. Report supported CT centres divided by valid CT centres. No overlap fails. Any positive fraction supplies only a geometric measurement. Clinical alignment quality needs independent assessment. There is no registration estimator, anatomical overlap threshold or claim that all uptake statistics survive interpolation.

## Clinical and molecular model

Use only `NSCLCBaseline` through the inherited timing gates. The 12 float64 coordinates retain age in decades relative to the training mean, four fixed clinical stage levels plus missing, and ECOG 0–4 plus missing. Age at assessment is mandatory. A constant training age requires no variance division. Unsupported staging editions, mixed AJCC versions and nonclinical labels cannot become ordinary observed clinical stages. Missing reasons and the three source-field masks accompany the vector. Unseen valid levels and age extrapolation remain visible. Existing risk-scoring restrictions are unchanged.

The [locked aggregate audit](evidence/source_preprocessing.json) uses the original local filenames and no network access.

```bash
python -m oncobio_agentfm.preprocessing.source_qc --source-dir data/nsclc --output outputs/assay-review.json
```

Run this command with the four exact local files named `clinical.csv`, `nbia-series.json`, `geo-family.soft.gz` and `rna-expression.tsv.gz`. The source command reads one selected column at a time for the molecular support audit. CI only checks the aggregate snapshot structure and uses invented inputs for experiments.

**Feasibility finding.** The fixed patient split put 87 of the linked RNA columns in training and 43 in held-out partitions. Of 22,126 rows, 5,471 were complete and variable in training. The centred training matrix had numerical rank 86. There were 237 missing retained cells across held-out columns. Validation accounted for 87 cells in 20 of 21 columns. Test accounted for 150 in all 22 columns. **42 of 43 held-out projections were withheld, including all 22 test samples.** Only one validation column had complete support. This method cannot provide complete coverage for a paired held-out analysis of these sources. The gene filter, patient partitions, test population and no-imputation rule remain fixed. The single supported validation column does not define a replacement evaluation cohort. This is a check of numeric support on the deposited matrix. No outcome, biological signature or clinical result release was inferred.

The processed GEO matrix contains 22,126 rows and 130 patient columns. It has 1,683,667 observed values, 1,192,713 NA cells and zero observed numerical zeros. There are 2,784 entirely missing rows, 14,074 partial rows and 5,268 rows observed across all columns. This full-release description never selects the training columns or genes. The locked SOFT text describes hg19, TopHat2 and Cufflinks. The descriptor reports STAR and Cufflinks FPKM. The exact deposited transformation and annotation release remain unresolved. Retain exact row labels, including historical spellings. No log, raw-count normalization, gene alias merging, biological interpretation of NA or batch correction is justified here.

`technical_rna` links one reviewed sample to one source column. The real deposit is restricted to descriptive technical analysis, including when a clinical assertion might supply a result date. Upstream cross-sample processing independence is unverified. Synthetic day-30 cases exercise the conditional molecular construction branch. At t0 the resection role is prohibited.

Training-only molecular processing sorts unmodified identifiers, removes incomplete and constant training columns, centres the retained sample-by-gene matrix and computes a reduced float64 SVD. At least three rows leave two possible centred directions. This software minimum supplies no precision guarantee. The sole component needs a positive leading singular value isolated beyond `max(n,p) × epsilon × s1`. The first lexically ordered loading within 10⁻¹² relative of the largest magnitude fixes its sign. A held-out missing retained gene withholds the projection. No filled value enters the score. State arrays preserve every decision, retained index, mean, singular value and loading. The component is a linear combination. Neither loadings nor data-dependent thresholds are clinical biomarkers.

The configuration digest and separate preprocessing fingerprint bind the inherited top-level cohort implementation and the downstream preprocessing modules. The split policy remains the protocol's fixed `oncobio-agentfm-v1` patient hash. The null seed in the preprocessing policy denotes the absence of random preprocessing draws. The original inventory snapshots remain tied to their original producer. Synthetic location, HU and SUV checks use 10⁻⁵ absolute tolerances in the reported units, coverage uses 10⁻⁷ and SVD comparisons use 10⁻¹⁰. These are numerical allowances for the declared toy scales. Cross-platform byte equality is unestablished.

## Sources and attribution

- DICOM PS3.3 [image plane](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.2.html), [CT](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.8.2.html), [PET series](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.8.9.html), [PET isotope](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.8.9.2.html) and [PET image](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.8.9.4.html).
- RSNA QIBA, [vendor-neutral SUV calculation](https://qibawiki.rsna.org/images/8/86/SUV_vendorneutral_pseudocode_20180626_DAC.pdf). The implemented pathway is narrower. Fluorine-18 physical half-life rounding is illustrated in [FDA label A](https://www.accessdata.fda.gov/drugsatfda_docs/label/2019/021870s015lbl.pdf) and [FDA label B](https://www.accessdata.fda.gov/drugsatfda_docs/label/2026/218592Orig1s000lbl.pdf).
- [MONAI spatial transforms](https://monai.readthedocs.io/en/stable/transforms.html#spatialresample), [PyTorch SVD](https://docs.pytorch.org/docs/stable/generated/torch.linalg.svd.html), [pydicom](https://pypi.org/project/pydicom/3.0.2/) for native pixel decoding and [jsonschema](https://pypi.org/project/jsonschema/4.26.0/) for development-only validation.
- Bakr, S., Gevaert, O., Echegaray, S., Ayers, K., Zhou, M., Shafiq, M., Zheng, H., Zhang, W., Leung, A., Kadoch, M., Shrager, J., Quon, A., Rubin, D., Plevritis, S., & Napel, S. (2017). [Data for NSCLC Radiogenomics, Version 4](https://doi.org/10.7937/K9/TCIA.2017.7hs46erv), The Cancer Imaging Archive. [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Counts, geometry summaries and conversion comparisons derived from the release. [TCIA usage conditions](https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/).
- Bakr et al., [A radiogenomic dataset of non-small cell lung cancer](https://doi.org/10.1038/sdata.2018.202). Scientific Data, 2018. [NCBI GEO GSE103584](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE103584). No row-level data are distributed. See [NCBI data use](https://www.ncbi.nlm.nih.gov/home/about/policies/).
