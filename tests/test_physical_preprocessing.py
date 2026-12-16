from dataclasses import replace
from io import BytesIO

import pytest
import torch
from pydicom import dcmread
from pydicom.dataset import Dataset

from oncobio_agentfm.preprocessing import digest
from oncobio_agentfm.preprocessing.dicom import decode, snapshot
from oncobio_agentfm.preprocessing.phantoms import cohort, encode, images, lesion, pairing, planes
from oncobio_agentfm.preprocessing.spatial import align, ct_view
from oncobio_agentfm.preprocessing.validation import corrupt
from oncobio_agentfm.prognosis import ProtocolViolation


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    row = cohort(tmp_path_factory.mktemp("phantom"))[0]
    return row, {i.modality: i for i in row.series}, images(row)


def read(s, blobs):
    return decode(s, blobs, snapshot(blobs))


@pytest.mark.parametrize(
    ("key", "value", "reason"),
    [
        ("PatientID", "foreign", "image_ownership"),
        ("StudyInstanceUID", "2.25.90", "image_ownership"),
        ("SeriesInstanceUID", "2.25.91", "image_ownership"),
        ("Modality", "PT", "image_ownership"),
        ("FrameOfReferenceUID", "2.25.93", "mixed_geometry"),
        ("PixelRepresentation", 0, "mixed_geometry"),
        ("RescaleType", "US", "ct_hu_unverified"),
        ("RescaleSlope", 0, "invalid_positive_quantity"),
        ("RescaleIntercept", None, "unsupported_or_incomplete_dicom"),
        ("ImageType", ["ORIGINAL", "PRIMARY", "LOCALIZER"], "ct_hu_unverified"),
        ("ImageOrientationPatient", [1, 0, 0, 1, 0, 0], "mixed_geometry"),
        ("PixelSpacing", [0, 1], "invalid_positive_quantity"),
        ("SpacingBetweenSlices", 5, "spacing_conflict"),
        ("ImagePositionPatient", [20, 30, 49], "irregular_grid"),
        ("NumberOfFrames", 2, "unsupported_encoding"),
        ("PhotometricInterpretation", "MONOCHROME1", "unsupported_encoding"),
        ("RealWorldValueMappingSequence", [Dataset()], "alternate_mapping"),
        ("HighBit", 12, "unsupported_encoding"),
        ("LossyImageCompression", "01", "alternate_mapping"),
    ],
)
def test_dicom_rejections(case, key, value, reason):
    _, s, data = case
    with pytest.raises(ProtocolViolation, match=reason):
        read(s["CT"], corrupt(data["ct"], key, value))


def test_duplicate_and_invalid_common_direction(case):
    _, s, data = case
    c = data["ct"]
    uid = dcmread(BytesIO(c[1])).SOPInstanceUID
    d = dcmread(BytesIO(c[0]))
    d.SOPInstanceUID = d.file_meta.MediaStorageSOPInstanceUID = uid
    with pytest.raises(ProtocolViolation, match="duplicate_instance"):
        read(s["CT"], (encode(d), *c[1:]))
    distorted = tuple(corrupt((b,), "ImageOrientationPatient", [1, 0, 0, 1, 0, 0])[0] for b in c)
    with pytest.raises(ProtocolViolation, match="invalid_directions"):
        read(s["CT"], distorted)
    with pytest.raises(ProtocolViolation, match="incomplete_series"):
        read(s["CT"], c[:-1])


def test_padding_and_inherited_window(case):
    _, s, data = case
    blobs = []
    for raw in data["ct"]:
        ds = dcmread(BytesIO(raw))
        ds.PixelPaddingValue = -100
        ds.PixelPaddingRangeLimit = 1
        ds["PixelPaddingValue"].VR = ds["PixelPaddingRangeLimit"].VR = "SS"
        blobs.append(encode(ds))
    ct = read(s["CT"], tuple(blobs))
    hu, scaled, ok, _, _ = ct_view(ct)
    assert not ok[0, 0, 0].any() and not ok[0, 1, 0, 0]
    assert ok[0, 2, 1, 1] and hu[0, 2, 1, 1] == 0
    assert scaled[0, 2, 1, 1].item() == pytest.approx(5 / 7)
    assert hu.max() == 1000 and scaled.max() == 1 and not scaled[~ok].any()
    assert torch.equal(hu.affine, scaled.affine)
    invalid = tuple(corrupt((b,), "PixelPaddingRangeLimit", -101)[0] for b in blobs)
    with pytest.raises(ProtocolViolation, match="padding_range"):
        read(s["CT"], invalid)


@pytest.mark.parametrize(
    "fault",
    ["empty", "island", "label", "affine", "instance", "frame", "owner", "outside", "review"],
)
def test_mask_gate(case, fault):
    _, s, data = case
    ct = read(s["CT"], data["ct"])
    m = lesion(ct)
    if fault == "empty":
        m.labels.zero_()
    elif fault == "island":
        m.labels[0, 0, 0, 0] = 1
    elif fault == "label":
        m.labels[0, 4, 3, 2] = 2
    elif fault == "affine":
        m.labels.affine[0, 3] += 1
    elif fault == "instance":
        m = replace(m, instances=m.instances[::-1])
    elif fault == "frame":
        m = replace(m, frame="different")
    elif fault == "owner":
        m = replace(m, patient="another")
    elif fault == "outside":
        m = replace(m, labels=m.labels[:, :, :, :-1])
    with pytest.raises(ProtocolViolation, match="mask"):
        ct_view(ct, annotation=m, mask_sha="broken" if fault == "review" else digest(m))


def test_physical_grid_and_trace(case):
    _, s, data = case
    ct = read(s["CT"], data["ct"])
    hu = ct.values
    assert (hu.affine @ torch.tensor([2, 2, 1, 1], dtype=torch.float64)).tolist() == [
        -16,
        -32,
        43,
        1,
    ]
    m = lesion(ct)
    view, _, _, labels, trace = ct_view(
        ct, annotation=m, mask_sha=digest(m), factors=(1, 2, 3), margin_mm=1
    )
    assert trace["start"] == [2, 3, 2] and trace["end"] == [7, 11, 13]
    assert view.shape == labels.shape == (1, 5, 8, 11)
    assert view.affine[:3, 3].tolist() == [-17.5, -32, 41]
    assert labels.sum() == 162 and trace["after"]["bbox_mm"] == [6, 3, 9]
    assert torch.equal(labels.affine, view.affine)
    assert digest(read(s["CT"], data["ct"][::-1]).values) == digest(hu)
    with pytest.raises(ProtocolViolation, match="mask_required"):
        ct_view(ct, margin_mm=2)
    ct.values[0, 0, 0, 0] += 1
    with pytest.raises(ProtocolViolation, match="volume_changed"):
        ct_view(ct)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("Units", "CNTS"),
        ("Units", "NONE"),
        ("DecayCorrection", "ADMIN"),
        ("CorrectedImage", ["ATTN", "SCAT"]),
        ("SUVType", "BW"),
        ("PatientWeight", None),
        ("PatientWeight", 80),
        ("TimezoneOffsetFromUTC", None),
        ("AcquisitionTime", "123000"),
        ("RescaleIntercept", 1),
        ("SeriesType", ["DYNAMIC", "IMAGE"]),
        ("RadionuclideHalfLife", 1),
        ("RadionuclideTotalDose", 0),
        ("RadiopharmaceuticalStartDateTime", "20241223000000+0000"),
        ("RadiopharmaceuticalStartDateTime", None),
        ("Radiopharmaceutical", "unknown"),
        ("RadiopharmaceuticalStartTime", "000000"),
    ],
)
def test_pet_rejections(case, field, value):
    _, s, data = case
    p = data["pet"]
    ds = dcmread(BytesIO(p[0]))
    target = ds.RadiopharmaceuticalInformationSequence[0] if field.startswith("Radio") else ds
    if value is None:
        delattr(target, field)
    else:
        setattr(target, field, value)
    with pytest.raises(ProtocolViolation):
        read(s["PT"], (encode(ds), *p[1:]))


def test_suv_scaling_and_reentry(case):
    _, s, data = case
    p = planes(s["PT"], gml=True)
    for code in ("LBM", None):
        with pytest.raises(ProtocolViolation, match="explicit_bw"):
            read(s["PT"], corrupt(p, "SUVType", code))
    a, b = read(s["PT"], data["pet"]), read(s["PT"], p)
    assert a.mapping["reference_Bq"] == 70000000 and b.mapping["factor"] == 1
    assert torch.equal(a.values, b.values) and a.values.max() == 4
    with pytest.raises(ProtocolViolation, match="stored_dicom_required"):
        decode(s["PT"], a.values, a.snapshot)


def test_alignment_contract(case):
    row, s, data = case
    ct, pt = read(s["CT"], data["ct"]), read(s["PT"], data["pet"])
    pair = pairing(row)
    for change in (
        {"patient": "other"},
        {"ct_series": pair.pet_series},
        {"pet_frame": pair.ct_frame},
        {"direction": "CT_RAS_to_PET_RAS"},
        {"offset_mm": (0, 1000, 0)},
        {"transform_source": ""},
    ):
        altered = replace(pair, **change)
        with pytest.raises(ProtocolViolation):
            align(pt, ct, altered, digest(altered))
    with pytest.raises(ProtocolViolation, match="pair_not_reviewed"):
        align(pt, ct, pair, "")
    wrong = pairing(row, -1)
    image, mask, trace = align(pt, ct, wrong, digest(wrong))
    assert torch.nonzero(image.as_tensor() == 4).tolist() == [[0, 6, 3, 2]]
    assert mask.sum() == 7 * 7 * 5 and trace["ct_supported_fraction"] == pytest.approx(7 / 9)


@pytest.mark.parametrize(("displacement", "accepted"), [(0.0009, True), (0.0011, False)])
def test_spacing_residual_boundary(case, displacement, accepted):
    _, s, data = case
    c = data["ct"]
    changed = corrupt(c[2:], "ImagePositionPatient", [20, 30, 46 + displacement])
    raw = (*c[:2], *changed)
    if accepted:
        assert read(s["CT"], raw).values.affine[2, 2] == 3
    else:
        with pytest.raises(ProtocolViolation, match="irregular_grid"):
            read(s["CT"], raw)


def test_truncated_bytes_and_unknown_mapping(case):
    _, s, data = case
    raw = (b"unreadable", *data["ct"][1:])
    with pytest.raises(ProtocolViolation, match="unsupported_or_incomplete_dicom"):
        read(s["CT"], raw)
    ds = dcmread(BytesIO(data["pet"][0]))
    ds.add_new((0x7053, 0x1000), "DS", "0.22")
    with pytest.raises(ProtocolViolation, match="vendor_scale_unsupported"):
        read(s["PT"], (encode(ds), *data["pet"][1:]))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("DecayFactor", None),
        ("DecayFactor", 2.0),
        ("FrameReferenceTime", 120000),
        ("ActualFrameDuration", 0),
        ("TimezoneOffsetFromUTC", "+1500"),
        ("NumberOfSlices", 6),
    ],
)
def test_static_frame(case, field, value):
    _, s, data = case
    edited = []
    for raw in data["pet"]:
        ds = dcmread(BytesIO(raw))
        if value is None:
            if field in ds:
                delattr(ds, field)
        else:
            setattr(ds, field, value)
        edited.append(encode(ds))
    with pytest.raises(ProtocolViolation):
        read(s["PT"], tuple(edited))


def test_conflicting_clocks_and_private_scales(case):
    _, s, data = case
    with pytest.raises(ProtocolViolation, match="ct_acquisition_conflict"):
        read(s["CT"], corrupt(data["ct"], "AcquisitionDateTime", "20250101004946"))
    with pytest.raises(ProtocolViolation, match="pet_reference_ambiguous"):
        read(s["PT"], corrupt(planes(s["PT"], gml=True), "SeriesTime", "013000"))
    ds = dcmread(BytesIO(data["pet"][0]))
    ds.add_new((0x7053, 0x1009), "DS", "3.5")
    with pytest.raises(ProtocolViolation, match="vendor_scale_unsupported"):
        read(s["PT"], (encode(ds), *data["pet"][1:]))


def test_oblique_cell_extents():
    from itertools import product

    from monai.data import MetaTensor

    from oncobio_agentfm.preprocessing.spatial import measure

    a = torch.tensor(
        [[0.6, -0.8, 0, 11], [0.8, 0.6, 0, -3], [0, 0, 2, 7], [0, 0, 0, 1]], dtype=torch.float64
    )
    mask = torch.zeros(1, 3, 3, 3, dtype=torch.uint8)
    cells = [(0, 0, 1), (1, 0, 1), (1, 1, 1)]
    vertices = []
    for cell in cells:
        mask[(0, *cell)] = 1
        for shift in product((-0.5, 0.5), repeat=3):
            x, y, z = (u + v for u, v in zip(cell, shift, strict=True))
            vertices.append((11 + 0.6 * x - 0.8 * y, -3 + 0.8 * x + 0.6 * y, 7 + 2 * z))
    extent = [max(d) - min(d) for d in zip(*vertices, strict=True)]
    assert measure(MetaTensor(mask, affine=a))["bbox_mm"] == pytest.approx(extent, abs=1e-6, rel=0)


def test_edge_margin_is_distinct_from_target_coverage(case):
    _, s, data = case
    ct = read(s["CT"], data["ct"])
    mask = lesion(ct)
    mask.labels.zero_()
    mask.labels[0, 0, 1, 2] = 1
    *_, trace = ct_view(ct, annotation=mask, mask_sha=digest(mask), margin_mm=2)
    assert trace["coverage"] == 1 and trace["margin_clipped"]
    assert trace["start"] == [0, 0, 1] and trace["end"] == [3, 3, 4]


def test_declared_coordinate_space_is_part_of_geometry(case):
    _, s, data = case
    ct = read(s["CT"], data["ct"])
    mask = lesion(ct)
    mask.labels.meta["space"] = "LPS"
    with pytest.raises(ProtocolViolation, match="mask_lattice"):
        ct_view(ct, annotation=mask, mask_sha=digest(mask))
    ct.values.meta["space"] = "LPS"
    with pytest.raises(ProtocolViolation, match="volume"):
        ct_view(ct)


def test_signed_twelve_bit_ct_and_per_plane_intercepts(case):
    _, s, data = case
    raw = []
    for k, blob in enumerate(data["ct"]):
        ds = dcmread(BytesIO(blob))
        ds.BitsStored, ds.HighBit = 12, 11
        ds.RescaleIntercept = -1024 + k
        raw.append(encode(ds))
    hu = read(s["CT"], tuple(raw)).values
    assert hu[0, 0, 0].tolist() == [-1120, -1221, -1422, -1223, -1124]


@pytest.mark.parametrize(("residual", "ok"), [(0.9e-6, True), (1.1e-6, False)])
def test_effective_frame_factor_tolerance(case, residual, ok):
    _, s, data = case
    raw = tuple(
        corrupt((b,), "DecayFactor", f"{1.00316235617805 * (1 + residual):.12f}")[0]
        for b in data["pet"]
    )
    if ok:
        assert read(s["PT"], raw).values.max() == 4
    else:
        with pytest.raises(ProtocolViolation, match="frame_decay_conflict"):
            read(s["PT"], raw)
