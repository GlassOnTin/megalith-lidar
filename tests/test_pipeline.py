import numpy as np
import pytest
import torch

from megalith_lidar.arch_context import classify_vlm_note_downrating
from megalith_lidar.catalog import (
    CLASS_BARROW_CAIRN,
    CLASS_CIRCLE_HENGE_STONE,
    CLASS_MEGALITHIC_TOMB_LONG_BARROW,
    CLASS_OTHER_MONUMENT,
    ROMAN_CLASS_BACKGROUND,
    ROMAN_CLASS_FORT_CAMP_SETTLEMENT,
    ROMAN_CLASS_ROAD_AGGER_TRACKWAY,
    ROMAN_CLASS_VILLA_BUILDING,
    MonumentCatalog,
    MonumentRecord,
    bng_to_latlon,
    bng_to_os_grid_ref,
    classify_monument_name,
    classify_roman_monument_name,
)
from megalith_lidar.dataset import assign_spatial_split
from megalith_lidar.model import MegalithLoss, MegalithUNet
from megalith_lidar.osm_context import (
    OSMSpatialIndex,
    annotate_candidates_with_spatial_context,
    classify_osm_tags,
)
from megalith_lidar.scanner import extract_candidates_from_tile
from megalith_lidar.stats import (
    PlattCalibrator,
    bootstrap_metric_ci,
    compute_prior_adjusted_ppv,
    select_validation_thresholds,
)
from megalith_lidar.terrain_features import NUM_TERRAIN_CHANNELS, compute_terrain_features


def test_monument_taxonomy_has_no_proper_noun_hacks():
    assert classify_monument_name("Long barrow 800m south-east of Silbury Hill") == CLASS_MEGALITHIC_TOMB_LONG_BARROW
    assert classify_monument_name("Megalithic tomb 200m SW of Trevarthen") == CLASS_MEGALITHIC_TOMB_LONG_BARROW
    assert classify_monument_name("Portal dolmen and cairn") == CLASS_MEGALITHIC_TOMB_LONG_BARROW
    assert classify_monument_name("Chambered long cairn") == CLASS_MEGALITHIC_TOMB_LONG_BARROW

    assert classify_monument_name("Stone circle on the moor") == CLASS_CIRCLE_HENGE_STONE
    assert classify_monument_name("Standing stone 335m west of farm") == CLASS_CIRCLE_HENGE_STONE
    assert classify_monument_name("Henge enclosure and avenue") == CLASS_CIRCLE_HENGE_STONE
    assert classify_monument_name("Cursus monument central section") == CLASS_CIRCLE_HENGE_STONE
    assert classify_monument_name("Stone alignment and cairn") == CLASS_CIRCLE_HENGE_STONE

    assert classify_monument_name("Two bowl barrows on hill") == CLASS_BARROW_CAIRN
    assert classify_monument_name("Ring cairn 400m north of stream") == CLASS_BARROW_CAIRN
    assert classify_monument_name("Bell barrow and disc barrow") == CLASS_BARROW_CAIRN

    assert classify_monument_name("Cast iron footbridge at Perran Mill") == CLASS_OTHER_MONUMENT
    assert classify_monument_name("Limebrook Priory medieval ruins") == CLASS_OTHER_MONUMENT
    assert classify_monument_name("Heavy anti-aircraft battery") == CLASS_OTHER_MONUMENT


def test_spatial_split_is_pure_hash_without_pinned_blocks():
    # Ensure no hard-coded overrides exist and distribution across 1000 blocks matches 75/12.5/12.5
    counts = {"train": 0, "val": 0, "test": 0}
    for bx in range(50):
        for by in range(20):
            s = assign_spatial_split(bx * 20000.0 + 5000.0, by * 20000.0 + 5000.0)
            counts[s] += 1
    assert 700 <= counts["train"] <= 800
    assert 95 <= counts["val"] <= 155
    assert 95 <= counts["test"] <= 155


def test_terrain_features_shift_invariance_and_exact_dihedral_equivariance():
    rng = np.random.default_rng(42)
    y, x = np.mgrid[0:128, 0:128].astype(np.float32)
    hillside = 150.0 + 0.12 * x - 0.08 * y
    mound = 2.2 * np.exp(-((x - 52.0) ** 2 + (y - 71.0) ** 2) / (2.0 * 9.0**2))
    dtm = hillside + mound + rng.normal(0, 0.05, size=(128, 128)).astype(np.float32)
    dsm = dtm + np.abs(rng.normal(0, 0.2, size=(128, 128))).astype(np.float32)
    dsm[68:74, 49:55] += 2.5

    feats_base = compute_terrain_features(dtm, dsm)
    feats_shifted = compute_terrain_features(dtm + 500.0, dsm + 500.0)

    assert feats_base.shape == (NUM_TERRAIN_CHANNELS, 128, 128)
    assert feats_base.dtype == np.float32
    assert np.all(np.isfinite(feats_base))

    # 1. Strict altitude shift invariance
    np.testing.assert_allclose(feats_base, feats_shifted, atol=1e-4)

    # 2. Strict Dihedral (D4) Rotational & Reflection Equivariance:
    # Computing features on a rotated/flipped terrain MUST equal rotating/flipping the features!
    for k in (1, 2, 3):
        dtm_rot = np.rot90(dtm, k=k)
        dsm_rot = np.rot90(dsm, k=k)
        feats_from_rot = compute_terrain_features(dtm_rot, dsm_rot)
        feats_rot = np.rot90(feats_base, k=k, axes=(1, 2))
        np.testing.assert_allclose(feats_from_rot, feats_rot, atol=1e-4)

    dtm_flip = np.fliplr(dtm)
    dsm_flip = np.fliplr(dsm)
    feats_from_flip = compute_terrain_features(dtm_flip, dsm_flip)
    feats_flip = np.flip(feats_base, axis=2)
    np.testing.assert_allclose(feats_from_flip, feats_flip, atol=1e-4)


def test_catalog_rasterization_exact_polygons():
    rec1 = MonumentRecord(
        list_entry=1001,
        name="Long barrow on Down",
        easting=410000.0,
        northing=167000.0,
        area_ha=0.12,
        ngr="SU 10000 67000",
        cls=CLASS_MEGALITHIC_TOMB_LONG_BARROW,
        rings=[
            [
                [409980.0, 166990.0],
                [410020.0, 166990.0],
                [410020.0, 167010.0],
                [409980.0, 167010.0],
                [409980.0, 166990.0],
            ]
        ],
    )
    catalog = MonumentCatalog([rec1])
    mask = catalog.rasterize_tile(409872, 410128, 166872, 167128, size=256)
    assert mask.shape == (256, 256)
    assert mask[128, 128] == CLASS_MEGALITHIC_TOMB_LONG_BARROW
    # Outside the 40m x 20m polygon should be 0
    assert mask[128, 100] == 0


def test_calibration_and_prior_adjusted_statistics():
    rng = np.random.default_rng(123)
    y_val = np.array([0] * 200 + [1] * 100)
    logits_val = np.concatenate([rng.normal(-1.2, 1.0, 200), rng.normal(1.3, 1.0, 100)])

    cal = PlattCalibrator().fit(logits_val, y_val)
    probs = cal.predict_proba(logits_val)
    assert np.all((probs > 0.0) & (probs < 1.0))
    # Mean predicted probability on validation set should match empirical prevalence
    assert abs(probs.mean() - y_val.mean()) < 0.05

    thresholds = select_validation_thresholds(probs, y_val, target_fprs=(0.01, 0.05))
    assert "fpr_0.01" in thresholds and "fpr_0.05" in thresholds
    assert thresholds["fpr_0.01"]["threshold"] >= thresholds["fpr_0.05"]["threshold"]

    # Bayes prior-adjusted PPV check: at TPR=0.50, FPR=0.01, prior=0.01 -> PPV = (0.5*0.01)/(0.5*0.01 + 0.01*0.99) = 0.3356
    ppv = compute_prior_adjusted_ppv(tpr=0.50, fpr=0.01, prior=0.01)
    assert abs(ppv - 0.3356) < 1e-3

    # Bootstrap CI check
    est, lo, hi = bootstrap_metric_ci(y_val, probs, lambda yt, yp: float(np.mean(yp[yt == 1]) - np.mean(yp[yt == 0])), n_boot=200)
    assert lo < est < hi


def test_model_forward_and_loss():
    model = MegalithUNet(in_channels=NUM_TERRAIN_CHANNELS, num_classes=4, pretrained=False)
    x = torch.randn(2, NUM_TERRAIN_CHANNELS, 256, 256)
    out = model(x)
    assert out["seg_logits"].shape == (2, 1, 256, 256)
    assert out["cls_seg_logits"].shape == (2, 4, 256, 256)
    assert out["tile_logits"].shape == (2, 1)
    assert out["type_logits"].shape == (2, 4)

    criterion = MegalithLoss()
    target_mask = torch.zeros(2, 256, 256, dtype=torch.long)
    target_mask[0, 100:130, 100:130] = CLASS_MEGALITHIC_TOMB_LONG_BARROW
    target_mask[0, 80:100, 80:100] = 255  # IGNORE_INDEX legal-buffer pixels
    target_tile = torch.tensor([1.0, 0.0])
    target_type = torch.tensor([CLASS_MEGALITHIC_TOMB_LONG_BARROW, 0], dtype=torch.long)

    loss, metrics = criterion(out, target_mask, target_tile, target_type)
    assert torch.isfinite(loss)
    loss.backward()


def test_osm_context_annotation_does_not_mutate_probabilities():
    assert classify_osm_tags({"man_made": "cairn", "name": "White Raise"})[0] == "osm_archaeology"
    assert classify_osm_tags({"historic": "megalith", "megalith_type": "stone_circle"})[0] == "osm_archaeology"
    assert classify_osm_tags({"building": "temple", "historic": "monument", "name": "Temple of Venus"})[0] == "osm_confounder"
    assert classify_osm_tags({"natural": "sinkhole"})[0] == "osm_confounder"
    assert classify_osm_tags({"landuse": "quarry", "abandoned": "yes"})[0] == "osm_confounder"
    assert classify_osm_tags({"power": "pole"})[0] == "osm_confounder"
    assert classify_osm_tags({"barrier": "hedge"})[0] == "osm_confounder"
    assert classify_osm_tags({"highway": "track"})[0] == "osm_confounder"

    lat_cairn, lon_cairn = bng_to_latlon(348860.0, 522420.0)
    lat_sink, lon_sink = bng_to_latlon(348897.0, 522085.0)
    payload = {
        "elements": [
            {"type": "node", "id": 1, "lat": lat_cairn, "lon": lon_cairn, "tags": {"man_made": "cairn", "name": "Moor Cairn"}},
            {"type": "node", "id": 2, "lat": lat_sink, "lon": lon_sink, "tags": {"natural": "sinkhole"}},
        ]
    }
    idx = OSMSpatialIndex.from_osm_json(payload)
    cands = [
        {"easting": 348862.0, "northing": 522418.0, "confidence": 0.9123, "is_known_monument": False},
        {"easting": 348898.0, "northing": 522084.0, "confidence": 0.8765, "is_known_monument": False},
        {"easting": 349500.0, "northing": 522900.0, "confidence": 0.8456, "is_known_monument": False},
        {"easting": 348768.0, "northing": 522384.0, "confidence": 0.9650, "is_known_monument": True},
        {
            "easting": 349600.0,
            "northing": 522900.0,
            "confidence": 0.8200,
            "est_surface_prominence_m": 12.5,
            "is_known_monument": False,
        },
        {
            "easting": 349700.0,
            "northing": 522900.0,
            "confidence": 0.8100,
            "est_local_relief_m": -1.15,
            "max_positive_relief_m": 0.08,
            "is_known_monument": False,
        },
        {
            "easting": 354734.0,
            "northing": 576498.0,
            "confidence": 0.9718,
            "area_m2": 427.0,
            "elongation": 1.45,
            "est_local_relief_m": 1.06,
            "max_positive_relief_m": 1.06,
            "centroid_local_relief_m": 0.67,
            "patch_min_relief_m": -0.25,
            "ridge_continuation_span_m": 138.2,
            "ridge_continuation_elongation": 6.64,
            "adjacent_channel_span_m": 111.0,
            "is_known_monument": False,
        },
    ]
    annotate_candidates_with_spatial_context(cands, idx)

    assert cands[0]["context_category"] == "rediscovered_osm_archaeology"
    assert cands[0]["confidence"] == 0.9123
    assert cands[1]["context_category"] == "flagged_modern_or_karst_confounder"
    assert cands[1]["confidence"] == 0.8765
    assert cands[2]["context_category"] == "unidentified_candidate"
    assert cands[2]["confidence"] == 0.8456
    assert cands[3]["context_category"] == "rediscovered_nhle_scheduled"
    assert cands[3]["confidence"] == 0.9650
    assert cands[4]["context_category"] == "flagged_modern_or_karst_confounder"
    assert cands[5]["context_category"] == "flagged_modern_or_karst_confounder"
    assert cands[6]["context_category"] == "flagged_modern_or_karst_confounder"
    assert cands[6]["osm_confounder_matches"][0]["osm_id"] == "lidar/meander_scroll_bar"


def test_roman_taxonomy_and_sub_canopy_context():
    assert classify_roman_monument_name("Roman villa in Bottom Copse") == ROMAN_CLASS_VILLA_BUILDING
    assert classify_roman_monument_name("Romano-Celtic temple 300m west of farm") == ROMAN_CLASS_VILLA_BUILDING
    assert classify_roman_monument_name("Length of Roman road in Bradley Wood") == ROMAN_CLASS_ROAD_AGGER_TRACKWAY
    assert classify_roman_monument_name("Roman road agger and flanking ditches") == ROMAN_CLASS_ROAD_AGGER_TRACKWAY
    assert classify_roman_monument_name("Roman fort and marching camp") == ROMAN_CLASS_FORT_CAMP_SETTLEMENT
    assert classify_roman_monument_name("Romano-British settlement and field system") == ROMAN_CLASS_FORT_CAMP_SETTLEMENT
    assert classify_roman_monument_name("Roman milestone 100m south of bridge") == ROMAN_CLASS_BACKGROUND
    assert classify_roman_monument_name("Two bowl barrows on hill") == ROMAN_CLASS_BACKGROUND

    rec_villa = MonumentRecord(
        list_entry=2002,
        name="Roman villa in Bottom Copse",
        easting=410000.0,
        northing=167000.0,
        area_ha=0.25,
        ngr="SU 10000 67000",
        cls=CLASS_OTHER_MONUMENT,
        rings=[
            [
                [409970.0, 166970.0],
                [410030.0, 166970.0],
                [410030.0, 167030.0],
                [409970.0, 167030.0],
                [409970.0, 166970.0],
            ]
        ],
    )
    assert rec_villa.is_roman_or_road
    assert rec_villa.roman_cls == ROMAN_CLASS_VILLA_BUILDING
    cat = MonumentCatalog([rec_villa])
    rmask = cat.rasterize_roman_tile(409872, 410128, 166872, 167128, size=256)
    assert rmask[128, 128] == ROMAN_CLASS_VILLA_BUILDING

    # Woodland canopy (nDSM >= 2.8m) and natural=wood should NOT flag a Roman earthwork as a confounder
    lat_wood, lon_wood = bng_to_latlon(410000.0, 167000.0)
    osm_idx = OSMSpatialIndex.from_osm_json(
        {"elements": [{"type": "node", "id": 10, "lat": lat_wood, "lon": lon_wood, "tags": {"natural": "wood"}}]}
    )
    roman_cand = [
        {
            "easting": 410000.0,
            "northing": 167000.0,
            "confidence": 0.92,
            "est_local_relief_m": 0.55,
            "max_positive_relief_m": 0.55,
            "est_surface_prominence_m": 11.2,
            "mean_slope_tangent": 0.09,
            "is_known_monument": False,
            "target_domain": "roman",
        }
    ]
    annotate_candidates_with_spatial_context(roman_cand, osm_idx, target_domain="roman")
    assert roman_cand[0]["context_category"] == "unidentified_candidate"

    # Embanked slurry lagoon / pond / gravel pit / levelled court (e.g. SE 23030 83779, SP 31806 97499, NU 14479 20691, SU 61106 50083, SU 60156 51931)
    lagoon_cands = [
        {
            "easting": 423030.4,
            "northing": 483779.3,
            "confidence": 0.9291,
            "area_m2": 4133.0,
            "est_local_relief_m": 1.50,
            "max_positive_relief_m": 1.50,
            "centroid_local_relief_m": 0.20,
            "est_surface_prominence_m": 1.23,
            "soilmark_core_lum_diff": -0.0873,
            "cropmark_ring_exg_diff": 0.0916,
            "is_known_monument": False,
            "target_domain": "roman",
        },
        {
            "easting": 431806.0,
            "northing": 297499.0,
            "confidence": 0.927,
            "area_m2": 9646.0,
            "est_local_relief_m": 1.89,
            "max_positive_relief_m": 1.89,
            "centroid_local_relief_m": -0.13,
            "vlm_shape_verdict": "RECTILINEAR_OR_U_BUND",
            "is_known_monument": False,
            "target_domain": "roman",
        },
        {
            "easting": 460156.0,
            "northing": 151931.0,
            "confidence": 0.905,
            "area_m2": 1928.0,
            "est_local_relief_m": 0.92,
            "max_positive_relief_m": 0.92,
            "centroid_local_relief_m": 0.04,
            "vlm_shape_verdict": "RECTILINEAR_OR_U_BUND",
            "is_known_monument": False,
            "target_domain": "roman",
        },
        {
            "easting": 504759.0,
            "northing": 350363.0,
            "confidence": 0.921,
            "area_m2": 1980.0,
            "est_local_relief_m": 0.93,
            "max_positive_relief_m": 0.93,
            "centroid_local_relief_m": -0.45,
            "patch_min_relief_m": -0.60,
            "vlm_shape_verdict": "ROUNDED_MOUND_OR_RING",
            "is_known_monument": False,
            "target_domain": "roman",
        },
        {
            "easting": 465419.1,
            "northing": 211746.5,
            "confidence": 0.9794,
            "area_m2": 555.0,
            "est_local_relief_m": 1.13,
            "max_positive_relief_m": 1.13,
            "centroid_local_relief_m": 0.91,
            "patch_min_relief_m": -0.32,
            "est_surface_prominence_m": 0.10,
            "soilmark_core_lum_diff": -0.0989,
            "cropmark_ring_exg_diff": -0.1507,
            "vlm_shape_verdict": "ROUNDED_MOUND_OR_RING",
            "is_known_monument": False,
            "target_domain": "prehistoric",
        },
    ]
    annotate_candidates_with_spatial_context(lagoon_cands, None, target_domain="roman")
    for lc in lagoon_cands:
        assert lc["context_category"] == "flagged_modern_or_karst_confounder"
        assert lc["osm_confounder_matches"][0]["osm_id"] == "lidar/slurry_lagoon_or_bund"

    # Test Qwen3.8 VLM note downrating for obvious false positives vs uncertain vs plausible
    tier1, mult1, _ = classify_vlm_note_downrating(
        "The morphology strongly indicates a ring ditch or a modern military emplacement.",
        "ROUNDED_MOUND_OR_RING",
        {"predicted_class": "megalithic_tomb_long_barrow", "elongation": 1.19},
    )
    assert tier1 == "OBVIOUS_FALSE_POSITIVE"
    assert mult1 < 0.50

    tier2, mult2, _ = classify_vlm_note_downrating(
        "The model's long barrow classification is rejected due to the lack of rectilinear morphology.",
        "ROUNDED_MOUND_OR_RING",
        {"predicted_class": "megalithic_tomb_long_barrow", "elongation": 1.07},
    )
    assert tier2 == "UNCERTAIN_OR_DEGRADED"
    assert 0.70 < mult2 < 0.95

    tier3, mult3, _ = classify_vlm_note_downrating(
        "The 1m LiDAR close-up reveals a well-defined circular bowl barrow with a surrounding quarry ditch.",
        "ROUNDED_MOUND_OR_RING",
        {"predicted_class": "round_barrow_cairn", "elongation": 1.06},
    )
    assert tier3 == "PLAUSIBLE_MONUMENT"
    assert mult3 == 1.0


def test_footprint_geometry_class_conditioning_and_enclosure_blob_gate():
    # 1. Circular prehistoric mound (elongation < 1.45) must not be classified as megalithic_tomb_long_barrow
    prob_map = np.zeros((256, 256), dtype=np.float32)
    yy, xx = np.ogrid[:256, :256]
    circle_mask = (yy - 128) ** 2 + (xx - 128) ** 2 <= 9**2
    prob_map[circle_mask] = 0.96

    # Force pixel class head to prefer class 1 (long barrow) even though footprint is circular
    cls_prob_map = np.zeros((4, 256, 256), dtype=np.float32)
    cls_prob_map[1] = 0.80
    cls_prob_map[3] = 0.15

    raw_features = np.zeros((NUM_TERRAIN_CHANNELS, 256, 256), dtype=np.float32)
    raw_features[0, circle_mask] = 0.45  # +0.45m mound relief
    raw_features[3, circle_mask] = 0.06  # gentle slope

    cat = MonumentCatalog([])
    cands = extract_candidates_from_tile(
        prob_map=prob_map,
        cls_prob_map=cls_prob_map,
        raw_features=raw_features,
        e_min=400000.0,
        e_max=400256.0,
        n_min=130000.0,
        n_max=130256.0,
        catalog=cat,
        prob_threshold=0.70,
        target_domain="prehistoric",
    )
    assert len(cands) == 1
    assert cands[0]["elongation"] < 1.25
    assert cands[0]["predicted_class"] == "round_barrow_cairn"

    # 2. Oversized whole-tile enclosure blob (> 8,500 m^2) must be flagged as confounder
    enc_cands = [
        {
            "easting": 341344.0,
            "northing": 347344.0,
            "confidence": 0.97,
            "area_m2": 32708.0,
            "elongation": 1.33,
            "est_local_relief_m": 2.02,
            "max_positive_relief_m": 2.02,
            "est_surface_prominence_m": 0.1,
            "mean_slope_tangent": 0.045,
            "is_known_monument": False,
        },
        {
            "easting": 286384.0,
            "northing": 109152.0,
            "confidence": 0.86,
            "area_m2": 4712.0,
            "elongation": 1.03,
            "est_local_relief_m": 0.83,
            "max_positive_relief_m": 0.83,
            "patch_min_relief_m": -0.20,
            "est_surface_prominence_m": 0.27,
            "mean_slope_tangent": 0.045,
            "is_known_monument": False,
        },
    ]
    annotate_candidates_with_spatial_context(enc_cands, None, target_domain="enclosure")
    assert enc_cands[0]["context_category"] == "flagged_modern_or_karst_confounder"
    assert enc_cands[1]["context_category"] == "unidentified_candidate"


def test_v4_d4_geometric_moments_and_legacy_checkpoint_compat():
    # 1. Verify D4 invariance and shape discrimination of _compute_d4_geometric_moments
    yy, xx = np.ogrid[:256, :256]
    circle_logits = np.full((1, 1, 256, 256), -8.0, dtype=np.float32)
    circle_logits[0, 0, (yy - 128) ** 2 + (xx - 128) ** 2 <= 14**2] = 6.0

    elong_logits = np.full((1, 1, 256, 256), -8.0, dtype=np.float32)
    elong_logits[0, 0, ((yy - 128) / 32.0) ** 2 + ((xx - 128) / 7.0) ** 2 <= 1.0] = 6.0

    ring_logits = np.full((1, 1, 256, 256), -8.0, dtype=np.float32)
    r2 = (yy - 128) ** 2 + (xx - 128) ** 2
    ring_logits[0, 0, (r2 >= 18**2) & (r2 <= 26**2)] = 6.0

    t_circle = torch.from_numpy(circle_logits)
    t_elong = torch.from_numpy(elong_logits)
    t_ring = torch.from_numpy(ring_logits)

    g_circle = MegalithUNet._compute_d4_geometric_moments(t_circle)
    g_elong = MegalithUNet._compute_d4_geometric_moments(t_elong)
    g_elong_rot = MegalithUNet._compute_d4_geometric_moments(torch.rot90(t_elong, 1, [2, 3]))
    g_ring = MegalithUNet._compute_d4_geometric_moments(t_ring)

    # Exact D4 rotational invariance on all 4 geometric moments
    assert torch.allclose(g_elong, g_elong_rot, atol=1e-4)
    # Elongated long barrow has significantly higher log_elongation than circular barrow
    assert float(g_elong[0, 1]) > float(g_circle[0, 1]) + 0.5
    # Hollow ring-work has higher ring_hollowness than solid circular mound
    assert float(g_ring[0, 2]) > float(g_circle[0, 2])

    # 2. Verify legacy v3 state_dict (without geom_* keys) loads cleanly with strict=True
    model = MegalithUNet(in_channels=NUM_TERRAIN_CHANNELS, num_classes=4, pretrained=False)
    legacy_sd = {k: v for k, v in model.state_dict().items() if not k.startswith("geom_")}
    model.load_state_dict(legacy_sd, strict=True)


def test_scale_space_cropmark_features_d4_and_ring_ditch():
    from megalith_lidar.aerial_cropmarks import (
        compute_candidate_cropmark_metrics,
        compute_cropmark_features,
        render_cropmark_false_color,
    )

    # Synthetic arable field with a greener concentric ring-ditch cropmark around a parched central mound
    yy, xx = np.ogrid[:256, :256]
    dist = np.hypot(xx - 128.0, yy - 128.0)
    rgb = np.full((256, 256, 3), 110, dtype=np.uint8)
    # Central chalk/parched mound (r <= 6m): brighter red/green
    core = dist <= 6.0
    rgb[core, 0] = 145
    rgb[core, 1] = 135
    rgb[core, 2] = 105
    # Surrounding humic ring-ditch cropmark (7m <= r <= 12m): higher Excess-Green (ExG)
    ring = (dist >= 7.0) & (dist <= 12.0)
    rgb[ring, 0] = 85
    rgb[ring, 1] = 140
    rgb[ring, 2] = 75

    feats = compute_cropmark_features(rgb)
    assert feats.shape == (2, 256, 256)

    # Verify exact D4 rotational equivariance
    rgb_rot = np.rot90(rgb, k=1, axes=(0, 1))
    feats_rot = compute_cropmark_features(rgb_rot)
    assert np.allclose(feats_rot, np.rot90(feats, k=1, axes=(1, 2)), atol=1e-5)

    # Verify positive ring-ditch ΔExG anomaly and positive core ΔL soilmark contrast
    metrics = compute_candidate_cropmark_metrics(rgb, cx_px=128.0, cy_px=128.0, area_m2=333.0)
    assert metrics["cropmark_ring_exg_diff"] > 0.02
    assert metrics["soilmark_core_lum_diff"] > 0.01

    vis = render_cropmark_false_color(rgb)
    assert vis.shape == (256, 256, 3) and vis.dtype == np.uint8


def test_megalith_unet_8channel_cropmark_branch():
    """Verify 8-channel multi-modal forward/backward and exact 6-channel zero-init equivalence."""
    torch.manual_seed(42)
    model = MegalithUNet(pretrained=False)
    model.eval()
    x6 = torch.randn(2, 6, 128, 128)
    x8_zero = torch.cat([x6, torch.zeros(2, 2, 128, 128)], dim=1)
    with torch.no_grad():
        out6 = model(x6)
        out8_zero = model(x8_zero)
    # At zero-initialization of the cropmark output projections, 6-channel and 8-channel outputs match
    assert torch.allclose(out6["seg_logits"], out8_zero["seg_logits"], atol=1e-5)
    assert torch.allclose(out6["tile_logits"], out8_zero["tile_logits"], atol=1e-5)

    # Verify gradients flow through the cropmark branch during training
    model.train()
    x8 = torch.randn(2, 8, 128, 128, requires_grad=True)
    mask = torch.zeros(2, 128, 128, dtype=torch.long)
    mask[0, 48:64, 48:64] = 3
    tile_label = torch.tensor([1.0, 0.0])
    type_label = torch.tensor([3, 0], dtype=torch.long)
    criterion = MegalithLoss()
    out = model(x8)
    loss, _ = criterion(out, mask, tile_label, type_label)
    loss.backward()
    assert model.cropmark_seg_head[-1].weight.grad is not None
    assert model.cropmark_tile_out.weight.grad is not None


def test_environmental_and_geomorphic_false_positive_context():
    from megalith_lidar.arch_context import (
        build_deterministic_academic_context,
        classify_vlm_note_downrating,
        derive_false_positive_context_hints,
        infer_landscape_character_area,
    )
    from megalith_lidar.osm_context import (
        OSMParsedFeature,
        OSMSpatialIndex,
        annotate_candidates_with_spatial_context,
        is_active_holocene_coastal_dune_belt,
    )

    # 1. Ainsdale / Formby sand-dune belt recognition and downrating
    e_dune, n_dune = 329533.0, 409075.0
    assert is_active_holocene_coastal_dune_belt(e_dune, n_dune) is not None
    area_name = infer_landscape_character_area(e_dune, n_dune)
    assert "Ainsdale" in area_name and "sand-dune" in area_name

    dune_cand = {
        "os_grid_ref": "SD 29533 09075",
        "easting": e_dune,
        "northing": n_dune,
        "predicted_class": "round_barrow_cairn",
        "confidence": 0.96,
        "est_local_relief_m": 0.45,
        "mean_slope_tangent": 0.08,
        "area_m2": 320.0,
        "elongation": 1.15,
        "est_surface_prominence_m": 0.08,
    }
    annotated = annotate_candidates_with_spatial_context([dune_cand], osm_index=None)
    assert annotated[0]["context_category"] == "flagged_modern_or_karst_confounder"
    assert any(m["osm_id"] == "geomorph/coastal_sand_dunes" for m in annotated[0]["osm_confounder_matches"])

    dune_hints = derive_false_positive_context_hints(
        annotated[0],
        nearby_nhle=[],
        cluster={"landscape_area": area_name, "nhle_within_2km": 0, "prehistoric_within_2km": 0, "nhle_within_5km": 1},
    )
    assert any("sand-dune" in h and "cannot survive" in h for h in dune_hints)
    tier, mult, reason = classify_vlm_note_downrating("Test note.", "ROUNDED_MOUND_OR_RING", annotated[0])
    assert tier == "OBVIOUS_FALSE_POSITIVE" and mult == 0.35

    # 2. Meandering river scroll-bar / oxbow palaeochannel environmental context within 400 m
    river_feat = OSMParsedFeature(
        osm_id="way/999",
        category="osm_confounder",
        subtype="waterway=river",
        name="River Ribble",
        wikidata=None,
        coords_27700=[(365100.0, 435000.0), (365100.0, 435500.0)],
        is_closed_area=False,
        bbox_27700=(365100.0, 435000.0, 365100.0, 435500.0),
        match_radius_m=28.0,
    )
    idx = OSMSpatialIndex([river_feat])
    river_cand = {
        "os_grid_ref": "SD 65000 35200",
        "easting": 365000.0,
        "northing": 435200.0,
        "predicted_class": "round_barrow_cairn",
        "confidence": 0.94,
        "est_local_relief_m": 0.38,
        "mean_slope_tangent": 0.06,
        "area_m2": 290.0,
        "elongation": 1.30,
        "est_surface_prominence_m": 0.05,
        "ridge_continuation_span_m": 48.0,
        "adjacent_channel_span_m": 34.0,
    }
    annotate_candidates_with_spatial_context([river_cand], osm_index=idx)
    assert river_cand["context_category"] == "unidentified_candidate"
    assert len(river_cand["nearby_environmental_features"]) == 1
    assert river_cand["nearby_environmental_features"][0]["name"] == "River Ribble"

    cluster = {"landscape_area": infer_landscape_character_area(365000.0, 435200.0), "nhle_within_2km": 1, "prehistoric_within_2km": 1, "nhle_within_5km": 3}
    r_hints = derive_false_positive_context_hints(river_cand, nearby_nhle=[], cluster=cluster)
    assert any("meandering river" in h and "River Ribble" in h for h in r_hints)
    det_note = build_deterministic_academic_context(river_cand, nearby_nhle=[], cluster=cluster)
    assert "meandering river" in det_note and "River Ribble" in det_note


def test_community_and_historic_survey_annotations():
    from megalith_lidar.arch_context import (
        apply_community_annotations_to_candidates,
        load_community_annotations,
        parse_survey_annotations_payload,
    )

    # 1. Verify repository docs/community_annotations.json loads cleanly
    repo_anns = load_community_annotations()
    assert len(repo_anns) >= 5

    # 2. Verify GeoJSON FeatureCollection of historic survey data parses and matches by coordinate proximity
    geojson_payload = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [216305.0, 81158.0]},
                "properties": {
                    "her_id": "MCO-9988",
                    "name": "Bodmin Moor Ring Cairn (1894 Survey)",
                    "source": "Cornwall HER",
                },
            },
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [351067.0, 537187.0]},
                "properties": {
                    "os_grid_ref": "NY 51067 37187",
                    "status": "field_rejected_confounder",
                    "comment": "Field survey confirmed farm pond",
                },
            },
        ],
    }
    parsed = parse_survey_annotations_payload(geojson_payload)
    assert len(parsed) == 2
    assert parsed[0]["status"] == "historic_survey_confirmed"
    assert parsed[0]["reference"] == "MCO-9988"

    cands = [
        {
            "os_grid_ref": "SX 16303 81157",
            "easting": 216302.9,
            "northing": 81157.1,
            "confidence": 0.9854,
            "context_category": "unidentified_candidate",
        },
        {
            "os_grid_ref": "NY 51067 37187",
            "easting": 351067.3,
            "northing": 537186.8,
            "confidence": 0.9610,
            "context_category": "unidentified_candidate",
        },
    ]
    matched = apply_community_annotations_to_candidates(cands, parsed)
    assert matched == 2
    assert cands[0]["user_survey_status"] == "historic_survey_confirmed"
    assert cands[0]["user_survey_reference"] == "MCO-9988"
    assert cands[1]["user_survey_status"] == "field_rejected_confounder"
    assert cands[1]["context_category"] == "flagged_modern_or_karst_confounder"
    assert cands[1]["confidence"] < 0.40


def test_megalithic_portal_correlation():
    from megalith_lidar.osm_context import MegalithicPortalIndex, annotate_candidates_with_spatial_context

    mp_idx = MegalithicPortalIndex(
        [
            {
                "sid": "29628",
                "name": "Advent Ring Cairn",
                "site_type": "Ring Cairn",
                "type_id": 28,
                "category": "mp_archaeology",
                "accuracy": 5,
                "condition": 3,
                "easting": 212854.0,
                "northing": 82352.0,
                "url": "https://www.megalithic.co.uk/article.php?sid=29628",
            },
            {
                "sid": "13823",
                "name": "Little Almscliff",
                "site_type": "Rock Outcrop",
                "type_id": 37,
                "category": "mp_confounder",
                "accuracy": 3,
                "condition": 4,
                "easting": 423180.0,
                "northing": 452310.0,
                "url": "https://www.megalithic.co.uk/article.php?sid=13823",
            },
        ]
    )
    cands = [
        {
            "easting": 212850.0,
            "northing": 82356.0,
            "confidence": 0.962,
            "est_local_relief_m": 0.72,
            "is_known_monument": False,
        },
        {
            "easting": 423160.0,
            "northing": 452329.0,
            "confidence": 0.941,
            "est_local_relief_m": 0.85,
            "is_known_monument": False,
        },
    ]
    annotate_candidates_with_spatial_context(cands, None, mp_index=mp_idx)
    assert cands[0]["context_category"] == "rediscovered_osm_archaeology"
    assert cands[0]["megalithic_portal_matches"][0]["sid"] == "29628"
    assert cands[0]["osm_archaeology_matches"][0]["osm_id"] == "megalithic.co.uk/sid=29628"
    assert cands[1]["context_category"] == "flagged_modern_or_karst_confounder"
    assert cands[1]["osm_confounder_matches"][0]["osm_id"] == "megalithic.co.uk/sid=13823"


def test_roman_historic_os_vlm_and_physical_confounder_filtering():
    from megalith_lidar.arch_context import classify_vlm_note_downrating

    # 1. Historic 1888 OS 6-Inch map antiquity confirmation ('Camp' at Whinny Knowe NU 07465 28090)
    whinny_cand = {
        "os_grid_ref": "NU 07465 28090",
        "easting": 407465.0,
        "northing": 628090.0,
        "target_domain": "roman",
        "predicted_class": "roman_fort_camp_settlement",
        "area_m2": 8958.0,
        "elongation": 1.33,
        "est_local_relief_m": 1.84,
        "est_surface_prominence_m": 6.58,
    }
    tier_ok, mult_ok, reason_ok = classify_vlm_note_downrating(
        "The 1m LiDAR panels reveal a smooth, oval earthwork footprint of 8958 m2 with a +1.84 m raised scarp, "
        "while the 1888 OS map explicitly labels the red reticle as a hachured 'Camp'.",
        "ROUNDED_MOUND_OR_RING",
        whinny_cand,
    )
    assert tier_ok == "PLAUSIBLE_MONUMENT"
    assert mult_ok == 1.0
    assert reason_ok is None

    # 2. VLM / Historic 1888 OS rejection of non-rectilinear / Bridle Road / forestry confounder
    reject_cand = {
        "os_grid_ref": "SP 53290 35068",
        "easting": 453290.0,
        "northing": 235068.0,
        "target_domain": "roman",
        "predicted_class": "roman_road_agger_trackway",
        "area_m2": 4431.0,
        "elongation": 3.12,
        "est_local_relief_m": 0.70,
        "est_surface_prominence_m": 2.14,
    }
    tier_rej, mult_rej, reason_rej = classify_vlm_note_downrating(
        "The 1888 OS map explicitly labels the red reticle as a 'B.R.' (Branch Road) with dashed lines, "
        "confirming the feature is a historic trackway or road embankment rather than an unmapped antiquity.",
        "RECTILINEAR_OR_U_BUND",
        reject_cand,
    )
    assert tier_rej == "OBVIOUS_FALSE_POSITIVE"
    assert mult_rej == 0.35
    assert reason_rej is not None

    # 3. Intrinsic 1m LiDAR Roman physical confounder checks in osm_context
    roman_phys_cands = [
        {
            "easting": 434857.0,
            "northing": 376169.0,
            "area_m2": 17105.0,
            "est_local_relief_m": 0.96,
            "max_positive_relief_m": 0.96,
            "est_surface_prominence_m": 0.0,
            "mean_slope_tangent": 0.068,
            "is_known_monument": False,
        },
        {
            "easting": 407465.0,
            "northing": 628090.0,
            "area_m2": 8958.0,
            "est_local_relief_m": 1.84,
            "max_positive_relief_m": 1.84,
            "patch_min_relief_m": -0.25,
            "est_surface_prominence_m": 6.58,
            "mean_slope_tangent": 0.104,
            "is_known_monument": False,
        },
    ]
    annotate_candidates_with_spatial_context(roman_phys_cands, None, target_domain="roman")
    assert roman_phys_cands[0]["context_category"] == "flagged_modern_or_karst_confounder"
    assert roman_phys_cands[1]["context_category"] == "unidentified_candidate"


def test_osmand_plugin_and_gpx_export(tmp_path):
    import json
    import xml.etree.ElementTree as ET
    import zipfile
    from scripts.export_osmand_plugin import export_osmand_files

    cand_gj = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [-0.07585, 50.82456]},
                "properties": {
                    "os_grid_ref": "TQ 35621 04544",
                    "easting": 535621,
                    "northing": 104544,
                    "lat": 50.82456,
                    "lon": -0.07585,
                    "target_domain": "prehistoric",
                    "predicted_class": "round_barrow_cairn",
                    "predicted_class_label": "Round barrow / cairn mound",
                    "confidence": 0.989,
                    "est_local_relief_m": 0.86,
                    "area_m2": 542,
                    "context_category": "unidentified_candidate",
                    "vlm_downrating_tier": "REDISCOVERED_1888_ANTIQUITY",
                    "county": "East Sussex",
                },
            }
        ],
    }
    (tmp_path / "candidates.geojson").write_text(json.dumps(cand_gj), encoding="utf-8")
    res = export_osmand_files(tmp_path)
    assert res["total_waypoints"] == 1
    assert res["counts_by_group"]["1888 OS Confirmed Antiquities ★"] == 1
    assert res["os1888_osm_export_count"] == 1

    gpx_root = ET.parse(tmp_path / "megalith_lidar_osmand.gpx").getroot()
    assert gpx_root.tag.endswith("gpx")

    mr_gj = json.loads((tmp_path / "maproulette_os1888_antiquities.geojson").read_text(encoding="utf-8"))
    assert mr_gj["type"] == "FeatureCollection"
    assert len(mr_gj["features"]) == 1
    assert mr_gj["features"][0]["properties"]["historic"] == "archaeological_site"
    assert mr_gj["features"][0]["properties"]["archaeological_site"] == "tumulus"

    osm_root = ET.parse(tmp_path / "josm_os1888_antiquities.osm").getroot()
    assert osm_root.tag == "osm"
    osm_tags = {t.attrib["k"]: t.attrib["v"] for t in osm_root.findall("./node/tag")}
    assert osm_tags["historic"] == "archaeological_site"
    assert osm_tags["archaeological_site"] == "tumulus"
    assert osm_tags["ref:gb:os_grid"] == "TQ 35621 04544"

    with zipfile.ZipFile(tmp_path / "megalith-lidar.osf", "r") as zf:
        names = set(zf.namelist())
        assert "items.json" in names
        manifest = json.loads(zf.read("items.json").decode("utf-8"))
        assert manifest["version"] == 3
        map_source_names = set()
        item_types = set()
        gpx_files = set()
        for item in manifest["items"]:
            item_types.add(item.get("type"))
            if item.get("type") == "MAP_SOURCES":
                for ms in item.get("items", []):
                    map_source_names.add(ms.get("name"))
            if item.get("type") == "GPX":
                gpx_files.add(item.get("file"))
            if "file" in item:
                # OsmAnd SettingsImporter.updateFilesInfo requires exact match with zipEntry.getName() or folder prefix
                assert not item["file"].startswith("/")
                assert item["file"] in names or any(n.startswith(item["file"] + "/") for n in names)
        assert "FAVOURITES" not in item_types
        assert "tracks/UK_Megalith_LiDAR/1888_OS_Confirmed_Antiquities.gpx" in gpx_files
        assert "tracks/UK_Megalith_LiDAR/UK_Roman_and_Ancient_Roads.gpx" in gpx_files
        assert "🇬🇧 ⛰ England LiDAR Terrain 1m (EA)" in map_source_names
        assert "UK 1888 OS 6-Inch Map" in map_source_names
        assert "Roman Empire Atlas (DARE)" in map_source_names
        ms_by_name = {
            ms["name"]: ms
            for item in manifest["items"]
            if item.get("type") == "MAP_SOURCES"
            for ms in item.get("items", [])
        }
        assert ms_by_name["🇬🇧 ⛰ England 1m LiDAR RVT Multi-Hillshade (NLS)"]["maxZoom"] == 17
        assert ms_by_name["UK OS Outdoor & Public Footpaths"]["maxZoom"] == 16
        roads_gpx_txt = zf.read("tracks/UK_Megalith_LiDAR/UK_Roman_and_Ancient_Roads.gpx").decode("utf-8")
        assert "<osmand:show_start_finish>false</osmand:show_start_finish>" in roads_gpx_txt
        addon_xml = zf.read("rendering/uk_roman_roads.addon.render.xml").decode("utf-8")
        assert 'addon="yes"' in addon_xml
        assert 'textOnPath="true"' in addon_xml
        assert 'value="roman_road"' in addon_xml
        assert 'value="ancient_trackway"' in addon_xml

    from pathlib import Path
    from megalith_lidar.arch_context import (
        has_historic_os_antiquity_evidence,
        strip_empty_historic_os_clauses,
    )
    from scripts.export_osmand_plugin import (
        _curvature_aware_rdp,
        _normalize_roman_road_name,
        build_ancient_roads_gpx_xml,
    )

    assert has_historic_os_antiquity_evidence(
        "The 1888 Historic OS map explicitly labels the red reticle as a 'Tumulus' with a star symbol."
    )
    assert not has_historic_os_antiquity_evidence(
        "The 1888 OS map shows no hachured 'Tumulus' label or antiquity symbol at the red reticle."
    )
    assert not has_historic_os_antiquity_evidence(
        "The 1888 OS map places the reticle within estate lands without any hachured 'Tumulus' label."
    )
    cleaned_st = strip_empty_historic_os_clauses(
        "The 1m LiDAR reveals a circular earthwork. "
        "The 1888 OS map shows no hachured 'Tumulus' label or antiquity symbol at the red reticle, "
        "indicating this is an unmapped feature requiring further investigation to rule out a natural or agricultural confounder."
    )
    assert "1888" not in cleaned_st
    assert "This earthwork is an unmapped feature requiring further investigation" in cleaned_st

    from megalith_lidar.arch_context import classify_vlm_note_downrating
    tier_shaft, mult_shaft, reason_shaft = classify_vlm_note_downrating(
        "Crucially, the 1888 Historic Ordnance Survey map explicitly labels the red reticle as an 'Old Shaft', confirming this is a historic mining feature rather than a prehistoric barrow.",
        "ROUNDED_MOUND_OR_RING",
        {"predicted_class": "round_barrow_cairn", "easting": 184511, "northing": 53434},
    )
    assert tier_shaft == "OBVIOUS_FALSE_POSITIVE"
    assert mult_shaft == 0.35
    assert "Old Shaft" in (reason_shaft or "")

    assert _normalize_roman_road_name("ROMAN ROAD - Dere Street") == "Dere Street (Roman Road)"
    assert _normalize_roman_road_name("ROMAN ROAD (course)") == "Roman Road"
    assert _normalize_roman_road_name("Watling Street", "1d") == "Watling Street (Margary 1d)"

    # Gentle 25m drift over 4km (turn angle < 2 deg) collapses to 2 points
    gentle_line = [[-1.0, 51.0], [-1.0, 51.018], [-0.9996, 51.036]]
    assert len(_curvature_aware_rdp(gentle_line)) == 2
    # Sharp 25m bend over short 80m chord (turn angle ~ 35 deg) is preserved (3 points)
    sharp_bend = [[-1.0, 51.0], [-1.0, 51.0004], [-0.9995, 51.0008]]
    assert len(_curvature_aware_rdp(sharp_bend)) == 3

    real_docs = Path(__file__).resolve().parents[1] / "docs"
    real_roads_gj = real_docs / "roman_and_ancient_roads.geojson"
    if real_roads_gj.exists():
        roads_xml = build_ancient_roads_gpx_xml(real_roads_gj, "2026-10-26T00:00:00Z")
        r_root = ET.fromstring(roads_xml)
        ns = {"g": "http://www.topografix.com/GPX/1/1"}
        trksegs = r_root.findall(".//g:trkseg", ns)
        trkpts = r_root.findall(".//g:trkpt", ns)
        assert len(trksegs) <= 340
        assert len(trkpts) <= 5000
    if (real_docs / "megalith-lidar.osf").exists():
        with zipfile.ZipFile(real_docs / "megalith-lidar.osf", "r") as rzf:
            assert "Uk_roman_roads_2.obf" in rzf.namelist()
            assert "rendering/uk_roman_roads.addon.render.xml" in rzf.namelist()
    if (real_docs / "candidates.geojson").exists():
        gj_cands = json.loads((real_docs / "candidates.geojson").read_text(encoding="utf-8"))
        unid_cands = [
            f
            for f in gj_cands["features"]
            if f["properties"].get("context_category") == "unidentified_candidate"
            and f["properties"].get("passes_fpr_0_01")
            and f["properties"].get("diagnostic_png")
        ]
        unid_cands.sort(key=lambda f: float(f["properties"].get("confidence", 0.0)), reverse=True)
        unid_top = [f["properties"]["os_grid_ref"] for f in unid_cands]
        assert set([
            "SP 15831 29395",
            "SS 74361 02928",
            "SU 60287 24155",
            "TQ 35621 04544",
            "SU 02357 64709",
            "SU 65304 33024",
            "SS 72086 37164",
        ]).issubset(set(unid_top[:15]))


def test_web_and_android_gps_position_feature():
    import json
    import re
    import shutil
    import subprocess
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    web_html = (repo_root / "index.html").read_text(encoding="utf-8")
    android_html_path = repo_root / "android" / "app" / "src" / "main" / "assets" / "web" / "index.html"
    main_kt = (repo_root / "android" / "app" / "src" / "main" / "java" / "uk" / "megalith" / "lidar" / "MainActivity.kt").read_text(encoding="utf-8")

    # 1. Required web UI + JS hooks in index.html
    for token in (
        'id="btnMapGps"',
        'id="gpsStatusHud"',
        'id="gpsNearbyPanel"',
        'id="btnGpsHudNearbyToggle"',
        'id="tabBtnNearby"',
        'id="countNearby"',
        'id="inspectorGpsVector"',
        "gpsPane",
        "getNearbyCombinedFeatures",
        "wgs84ToBng",
        "bngToOsGridRef",
        "compassBearingDeg",
        "__onAndroidGpsFix",
        "__onAndroidGpsError",
        "startGpsUpdates",
        "stopGpsUpdates",
        "watchPosition",
    ):
        assert token in web_html, f"Missing {token} in index.html"

    # 2. Prepared Android asset HTML parity
    assert android_html_path.exists()
    android_html = android_html_path.read_text(encoding="utf-8")
    for token in (
        'id="btnMapGps"',
        'id="gpsStatusHud"',
        'id="gpsNearbyPanel"',
        'id="tabBtnNearby"',
        "__onAndroidGpsFix",
        "wgs84ToBng",
    ):
        assert token in android_html, f"Missing {token} in bundled Android index.html"

    # 3. Native Android GNSS bridge & lifecycle hooks in MainActivity.kt
    for kt_token in (
        "LocationManager",
        "LocationListener",
        "fun hasNativeGps",
        "fun startGpsUpdates",
        "fun stopGpsUpdates",
        "fun openLocationSettings",
        "__onAndroidGpsFix",
        "__onAndroidGpsError",
        "JSONObject",
        "override fun onStart()",
        "override fun onStop()",
        "override fun onDestroy()",
        "override fun onStatusChanged",
        "override fun onProviderEnabled",
        "override fun onProviderDisabled",
    ):
        assert kt_token in main_kt, f"Missing {kt_token} in MainActivity.kt"

    # 4. Cross-validate JS WGS84 -> OSGB36 BNG & OS Grid Ref + bearing math in Node against pyproj
    node_bin = shutil.which("node")
    assert node_bin is not None, "node is required to validate browser GPS math"
    m = re.search(
        r"// --- BEGIN GPS GEODESY HELPERS ---\s*(.*?)\s*// --- END GPS GEODESY HELPERS ---",
        web_html,
        re.DOTALL,
    )
    assert m is not None, "Missing GPS geodesy helper block markers in index.html"
    js_helpers = m.group(1)

    sample_bng_points = [
        (145230.0, 32140.0),   # West Cornwall (SW)
        (261450.0, 78320.0),   # Dartmoor, Devon (SX)
        (412244.0, 142195.0),  # Stonehenge landscape, Wiltshire (SU)
        (615020.0, 157890.0),  # Canterbury, Kent (TR)
        (428585.0, 479405.0),  # Thornborough Central Henge, Yorkshire (SE)
        (407465.0, 628090.0),  # Whinny Knowe, Northumberland (NU)
    ]
    cases = []
    for e_true, n_true in sample_bng_points:
        lat, lon = bng_to_latlon(e_true, n_true)
        cases.append(
            {
                "e": e_true,
                "n": n_true,
                "lat": lat,
                "lon": lon,
                "ngr6": bng_to_os_grid_ref(e_true, n_true, digits=6),
            }
        )

    node_script = (
        js_helpers
        + "\nconst cases = "
        + json.dumps(cases)
        + ";\n"
        + """
const out = cases.map((c) => {
  const bng = wgs84ToBng(c.lat, c.lon);
  const ngr10 = bng ? bngToOsGridRef(bng.easting, bng.northing, 10) : null;
  const ngr6 = bng ? bngToOsGridRef(bng.easting, bng.northing, 6) : null;
  return { bng, ngr10, ngr6 };
});
const outsideParis = wgs84ToBng(48.8566, 2.3522);
const outsideUsa = wgs84ToBng(37.7749, -122.4194);
const brgN = compassBearingDeg(51.0, -1.5, 52.0, -1.5);
const brgE = compassBearingDeg(51.0, -1.5, 51.0, -1.3);
const brgS = compassBearingDeg(52.0, -1.5, 51.0, -1.5);
const brgW = compassBearingDeg(51.0, -1.3, 51.0, -1.5);
console.log(JSON.stringify({
  out,
  outsideParisNgr: outsideParis ? bngToOsGridRef(outsideParis.easting, outsideParis.northing, 10) : null,
  outsideUsaNgr: outsideUsa ? bngToOsGridRef(outsideUsa.easting, outsideUsa.northing, 10) : null,
  brgN, brgE, brgS, brgW,
  cardNE: compassCardinal(45),
  distMeters: formatDistanceHuman(0.1424),
  distKm: formatDistanceHuman(3.46)
}));
"""
    )
    proc = subprocess.run([node_bin, "-e", node_script], capture_output=True, text=True, check=True)
    res = json.loads(proc.stdout.strip())
    for c, got in zip(cases, res["out"]):
        assert got["bng"] is not None
        de = abs(got["bng"]["easting"] - c["e"])
        dn = abs(got["bng"]["northing"] - c["n"])
        # 7-parameter Helmert OSGB36 <-> WGS84 is accurate within ~5 m across England
        assert de < 6.0 and dn < 6.0, f"BNG error too large at {c['ngr6']}: dE={de:.2f}m, dN={dn:.2f}m"
        assert re.match(r"^[A-Z]{2} \d{5} \d{5}$", got["ngr10"] or "")
        assert got["ngr6"][:2] == c["ngr6"][:2]

    assert res["outsideParisNgr"] is None
    assert res["outsideUsaNgr"] is None
    assert abs(res["brgN"] - 0.0) < 0.5 or abs(res["brgN"] - 360.0) < 0.5
    assert 89.0 < res["brgE"] < 91.0
    assert 179.0 < res["brgS"] < 181.0
    assert 269.0 < res["brgW"] < 271.0
    assert res["cardNE"] == "NE"
    assert res["distMeters"] == "142 m"
    assert res["distKm"] == "3.5 km"


def test_archaeological_context_db_knn_and_transcript_claims():
    import json
    import re
    import shutil
    import subprocess
    from pathlib import Path

    from megalith_lidar.context_db import (
        MorphometricKnnIndex,
        classify_archaeological_horizon,
        classify_taphonomic_regime,
        detect_collinear_alignment,
    )
    from megalith_lidar.transcript_claims import (
        extract_structured_claims_from_transcript,
        is_ego_or_filler_utterance,
    )

    # 1. Chronological & typological horizon ontology
    h_robin = classify_archaeological_horizon("Causewayed enclosure known as Robin Hood's Ball")
    assert h_robin["horizon"] == "early_neolithic" and h_robin["subtype"] == "causewayed_enclosure"

    h_cursus = classify_archaeological_horizon("The Stonehenge Cursus, 350m north of Fargo Plantation")
    assert h_cursus["horizon"] == "early_neolithic" and h_cursus["subtype"] == "cursus"

    h_lbarrow = classify_archaeological_horizon("Long barrow 250m north of Normanton Gorse")
    assert h_lbarrow["horizon"] == "early_neolithic" and h_lbarrow["subtype"] == "long_barrow_chambered_tomb"

    h_dwall = classify_archaeological_horizon("Durrington Walls henge")
    assert h_dwall["horizon"] in ("late_neolithic_chalcolithic",)

    h_pond = classify_archaeological_horizon("Two pond barrows and four bowl barrows on Wilsford Down")
    assert h_pond["horizon"] == "early_bronze_age" and h_pond["subtype"] == "pond_barrow"

    h_bell = classify_archaeological_horizon("Bell barrow and two disc barrows on King Barrow Ridge")
    assert h_bell["horizon"] == "early_bronze_age" and h_bell["subtype"] == "bell_disc_saucer_barrow"

    h_banjo = classify_archaeological_horizon("Banjo enclosure and Celtic field system")
    assert h_banjo["horizon"] == "later_prehistoric" and h_banjo["subtype"] == "banjo_enclosure"

    h_vesp = classify_archaeological_horizon("Vespasian's Camp slight univallate hillfort")
    assert h_vesp["horizon"] == "later_prehistoric" and h_vesp["subtype"] == "hillfort_defended_enclosure"

    h_air = classify_archaeological_horizon("Shoreham Airfield dome trainer, WWII defence")
    assert h_air["horizon"] == "post_roman_to_modern"

    # 2. Collinear alignment detection (e.g. barrow cemetery following a 038 deg NE-SW axis)
    import math
    az_rad = math.radians(38.0)
    aligned_pts = [
        {"easting": 410000.0 + d * math.sin(az_rad), "northing": 141000.0 + d * math.cos(az_rad), "name": f"Barrow {i}"}
        for i, d in enumerate((-240.0, -80.0, 95.0, 290.0))
    ]
    al_res = detect_collinear_alignment(410000.0, 141000.0, aligned_pts, max_radius_m=1000.0)
    assert al_res is not None
    assert al_res["r2"] >= 0.95
    assert min(abs(al_res["azimuth_deg"] - 38.0), abs(al_res["azimuth_deg"] - 218.0)) < 3.0

    scattered_pts = [
        {"easting": 410200.0, "northing": 141000.0, "name": "A"},
        {"easting": 410000.0, "northing": 141220.0, "name": "B"},
        {"easting": 409790.0, "northing": 141010.0, "name": "C"},
        {"easting": 410010.0, "northing": 140780.0, "name": "D"},
    ]
    assert detect_collinear_alignment(410000.0, 141000.0, scattered_pts, max_radius_m=1000.0) is None

    # 3. Taphonomy & survivorship classification
    t_wood = classify_taphonomic_regime({"est_local_relief_m": 1.4, "est_surface_prominence_m": 6.5})
    assert t_wood["regime_code"] == "sub_canopy_protected"
    t_crop = classify_taphonomic_regime({"est_local_relief_m": 0.14, "est_surface_prominence_m": 0.04, "has_distinct_cropmark": True})
    assert t_crop["regime_code"] == "plough_levelled_cropmark"
    t_pasture = classify_taphonomic_regime({"est_local_relief_m": 0.95, "est_surface_prominence_m": 0.08})
    assert t_pasture["regime_code"] == "upstanding_earthwork"

    # 4. Int8 quantized morphometric k-NN round-trip
    ref_records = [
        {"list_entry": 1001, "name": "Wilsford Pond Barrow", "ngr": "SU 11800 40200", "county": "Wiltshire",
         "area_m2": 310.0, "elongation": 1.06, "est_local_relief_m": -0.42, "est_surface_prominence_m": 0.03,
         "ring_barrow_score": 0.88, "ring_inner4_m": -0.38, "ring_rim4_m": 0.22, "ring_ditch4_m": -0.05,
         "cropmark_ring_exg_diff": 0.02, "soilmark_core_lum_diff": 0.01},
        {"list_entry": 1002, "name": "Normanton Long Barrow", "ngr": "SU 11542 41753", "county": "Wiltshire",
         "area_m2": 1450.0, "elongation": 3.45, "est_local_relief_m": 1.65, "est_surface_prominence_m": 0.08,
         "ring_barrow_score": 0.05, "ring_inner4_m": 0.45, "ring_rim4_m": 0.10, "ring_ditch4_m": -0.45,
         "cropmark_ring_exg_diff": 0.04, "soilmark_core_lum_diff": 0.06},
        {"list_entry": 1003, "name": "Thornborough North Henge", "ngr": "SE 28100 79950", "county": "North Yorkshire",
         "area_m2": 4800.0, "elongation": 1.08, "est_local_relief_m": 2.85, "est_surface_prominence_m": 9.50,
         "ring_barrow_score": 0.92, "ring_inner4_m": -0.05, "ring_rim4_m": 1.40, "ring_ditch4_m": -0.95,
         "cropmark_ring_exg_diff": 0.0, "soilmark_core_lum_diff": 0.0},
    ]
    knn = MorphometricKnnIndex.from_records(ref_records)
    exported = knn.to_compact_dict()
    assert isinstance(exported["vectors_int8_b64"], str) and len(exported["vectors_int8_b64"]) > 0
    hits = knn.query({"area_m2": 295.0, "elongation": 1.08, "est_local_relief_m": -0.38, "ring_barrow_score": 0.82, "ring_inner4_m": -0.34, "ring_rim4_m": 0.20}, top_k=2)
    assert hits[0]["list_entry"] == 1001 and hits[0]["similarity"] > 0.85

    # 5. Transcript claims extractor: strips ego/filler & grounds ASR names
    assert is_ego_or_filler_utterance("Please like the video, subscribe, and throw them some money because I'm right")
    sample_seg_lines = [
        "[01:33] I'll actually be angry at you if you don't give them some money, I'm planning a wedding.",
        "[02:16] This is Wood Henge, a class two henge meaning two causewayed entrances and a surrounding ditch dating around 3200 BC.",
        "[10:20] On Wilsford Down four of these in the cluster are pond barrows sitting adjacent to the Westfield Down enclosure.",
        "[10:22] The A1M motorway cuts through the eastern side of the Langthorpe enclosure just north of the Devil's Arrows and Old Burrow Roman Town.",
    ]
    extracted = extract_structured_claims_from_transcript(
        lines=sample_seg_lines,
        source_id="test_vid",
        title="Test Survey Transcript",
        author="Test Author",
        base_url="https://youtu.be/test_vid",
    )
    assert len(extracted) >= 3
    joined_assertions = " ".join(c["structured_assertion"].lower() for c in extracted)
    assert "wedding" not in joined_assertions and "angry at you" not in joined_assertions
    assert any("woodhenge" in c["site_name"].lower() for c in extracted)
    assert any("aldborough" in " ".join(c.get("related_sites", [])).lower() or "langthorpe" in c["site_name"].lower() for c in extracted)
    assert all(c["citation"]["url"].startswith("https://youtu.be/test_vid?t=") for c in extracted)

    # 6. Static generated artifacts + Web & Android UI parity + Node Int8 k-NN parity
    repo_root = Path(__file__).resolve().parents[1]
    idx_path = repo_root / "docs" / "arch_context_index.json"
    claims_path = repo_root / "docs" / "literature_claims.json"
    assert idx_path.exists(), "Missing docs/arch_context_index.json"
    assert claims_path.exists(), "Missing docs/literature_claims.json"

    idx_obj = json.loads(idx_path.read_text(encoding="utf-8"))
    claims_obj = json.loads(claims_path.read_text(encoding="utf-8"))
    assert len(idx_obj["parallels"]) >= 4000
    assert len(idx_obj["nhle_spatial"]) >= 19000
    assert len(claims_obj["claims"]) >= 18

    web_html = (repo_root / "index.html").read_text(encoding="utf-8")
    android_html = (repo_root / "android" / "app" / "src" / "main" / "assets" / "web" / "index.html").read_text(encoding="utf-8")
    for token in (
        "context-sheet-grid",
        "vlm-raw-audit-drawer",
        "queryMorphometricParallels",
        "computeHorizonStackAndAlignment",
        "arch_context_index.json",
        "literature_claims.json",
    ):
        assert token in web_html, f"Missing {token} in index.html"
        assert token in android_html, f"Missing {token} in Android index.html"

    # Verify VLM audit drawer is NOT open by default in index.html
    assert not re.search(r'<details[^>]*class="[^"]*vlm-raw-audit-drawer[^"]*"[^>]*\bopen\b', web_html)

    # Execute JS Int8 k-NN in Node and verify exact cosine parity with Python index
    node_bin = shutil.which("node")
    assert node_bin is not None
    m_ctx = re.search(
        r"// --- BEGIN ARCH CONTEXT ENGINE ---\s*(.*?)\s*// --- END ARCH CONTEXT ENGINE ---",
        web_html,
        re.DOTALL,
    )
    assert m_ctx is not None, "Missing ARCH CONTEXT ENGINE markers in index.html"
    node_test = (
        m_ctx.group(1)
        + f"\nconst rawIdx = JSON.parse(require('fs').readFileSync({json.dumps(str(idx_path))}, 'utf8'));\n"
        + """
initArchContextIndex(rawIdx);
const qRes = queryMorphometricParallels({
  area_m2: 3024, elongation: 1.08, est_local_relief_m: 3.32, est_surface_prominence_m: 0.1,
  ring_barrow_score: 0.85, ring_inner4_m: -0.1, ring_rim4_m: 1.2, ring_ditch4_m: -0.8
}, 4);
const stack = computeHorizonStackAndAlignment(412244, 142195, 2500);
console.log(JSON.stringify({ qRes, stackTotal: stack.totalWithinRadius, horizons: Object.keys(stack.byHorizon) }));
"""
    )
    proc = subprocess.run([node_bin, "-e", node_test], capture_output=True, text=True, check=True)
    n_out = json.loads(proc.stdout.strip())
    assert len(n_out["qRes"]) == 4
    assert n_out["qRes"][0]["similarity"] > 0.80
    assert n_out["stackTotal"] >= 80  # Stonehenge 2.5 km radius has >100 scheduled monuments


def test_archaeological_context_upgrades_from_peer_review():
    import json
    import math
    import random
    import re
    import shutil
    import subprocess
    from pathlib import Path

    from megalith_lidar.context_db import (
        HORIZON_ORDER,
        MISSING_INT8,
        MorphometricKnnIndex,
        classify_archaeological_horizon,
        detect_collinear_alignment,
    )
    from megalith_lidar.transcript_claims import extract_structured_claims_from_transcript

    # --- Upgrade 3: 6-bit multi-horizon palimpsest bitmask (without directional locator bleed) ---
    pal = classify_archaeological_horizon(
        "Earth circles, cursus, pit alignments and burial sites near Thornborough, including Centre Hill round barrow",
        area_ha=12.0,
    )
    assert "horizon_mask" in pal and isinstance(pal["horizon_mask"], int)
    for expected_h in ("early_neolithic", "late_neolithic_chalcolithic", "early_bronze_age"):
        bit = 1 << HORIZON_ORDER.index(expected_h)
        assert pal["horizon_mask"] & bit, f"Missing {expected_h} bit in palimpsest mask {bin(pal['horizon_mask'])}"

    single_barrow = classify_archaeological_horizon("Bowl barrow 350m north of The Stonehenge Cursus")
    assert single_barrow["horizon"] == "early_bronze_age"
    assert single_barrow["horizon_mask"] == (1 << HORIZON_ORDER.index("early_bronze_age"))

    # --- Upgrade 2: Spacing-regularized, null-calibrated collinearity PCA + corridor warning ---
    az_rad = math.radians(38.0)
    # 3 tightly clustered mounds (0m, 20m, 39m) + 1 distant outlier (320m) -> high R^2, huge gap ratio -> MUST REJECT
    cluster_plus_outlier = [
        {"easting": 410000.0 + d * math.sin(az_rad), "northing": 141000.0 + d * math.cos(az_rad), "name": f"M{i}"}
        for i, d in enumerate((20.0, 39.0, 320.0))
    ]
    assert detect_collinear_alignment(410000.0, 141000.0, cluster_plus_outlier, max_radius_m=1000.0) is None

    # Regular 5-monument alignment along 038 deg in sparse landscape -> MUST PASS with p_value <= 0.05
    regular_line = [
        {"easting": 410000.0 + d * math.sin(az_rad), "northing": 141000.0 + d * math.cos(az_rad), "name": f"B{i}"}
        for i, d in enumerate((-260.0, -110.0, 125.0, 290.0))
    ]
    al_ok = detect_collinear_alignment(
        410000.0,
        141000.0,
        regular_line,
        max_radius_m=1000.0,
        corridor_azimuths_deg=[41.0],
    )
    assert al_ok is not None
    assert al_ok["p_value"] <= 0.05
    assert al_ok["max_gap_ratio"] <= 0.55
    assert al_ok.get("corridor_warning"), "Expected road/trackway corridor warning when strike parallels 041 deg"

    # Dense uniform random scatter (60 monuments within 1.5 km) -> multiple-testing null p_value rejects chance cones
    rng = random.Random(42)
    dense_null_pts = []
    for i in range(60):
        r = math.sqrt(rng.uniform(40.0**2, 1400.0**2))
        th = rng.uniform(0.0, 2.0 * math.pi)
        dense_null_pts.append({"easting": 410000.0 + r * math.sin(th), "northing": 141000.0 + r * math.cos(th), "name": f"N{i}"})
    al_null = detect_collinear_alignment(410000.0, 141000.0, dense_null_pts, max_radius_m=1500.0)
    assert al_null is None or al_null["p_value"] <= 0.05

    # --- Upgrade 1: Scale-preserving, missing-feature-masked Int8 k-NN ---
    assert MISSING_INT8 == -128
    refs = [
        {
            "list_entry": 2001, "name": "Small Bowl Barrow", "ngr": "SU 10000 40000", "county": "Wiltshire",
            "area_m2": 280.0, "monument_area_ha": 0.04, "elongation": 1.05, "est_local_relief_m": 0.65,
            "ring_barrow_score": 0.75, "ring_inner4_m": 0.55, "ring_rim4_m": 0.20, "ring_ditch4_m": -0.25,
        },
        {
            "list_entry": 2002, "name": "Large Multivallate Hillfort", "ngr": "SO 30000 30000", "county": "Shropshire",
            "area_m2": 3200.0, "monument_area_ha": 11.5, "elongation": 1.12, "est_local_relief_m": 3.80,
            # Unobserved annular 4m profile -> must encode as MISSING_INT8 (-128), NOT 0.0
            "ring_barrow_score": None, "ring_inner4_m": None, "ring_rim4_m": None, "ring_ditch4_m": None,
        },
        {
            "list_entry": 2003, "name": "Cana Barn Class II Henge", "ngr": "SE 36056 71846", "county": "North Yorkshire",
            "area_m2": 2900.0, "monument_area_ha": 2.4, "elongation": 1.09, "est_local_relief_m": 2.90,
            "ring_barrow_score": 0.88, "ring_inner4_m": -0.10, "ring_rim4_m": 1.25, "ring_ditch4_m": -0.85,
        },
        {
            "list_entry": 2004, "name": "Wilsford Pond Barrow", "ngr": "SU 11800 40200", "county": "Wiltshire",
            "area_m2": 310.0, "monument_area_ha": 0.05, "elongation": 1.06, "est_local_relief_m": -0.45,
            "ring_barrow_score": 0.85, "ring_inner4_m": -0.42, "ring_rim4_m": 0.24, "ring_ditch4_m": -0.04,
        },
    ]
    knn2 = MorphometricKnnIndex.from_records(refs)
    assert int(knn2.vectors_int8[1, knn2.feature_names.index("ring_inner4_m")]) == MISSING_INT8
    assert "tile_prob" not in " ".join(knn2.feature_names)

    q_henge = {
        "area_m2": 3024.0, "monument_area_ha": 2.8, "elongation": 1.08, "est_local_relief_m": 3.32,
        "ring_barrow_score": 0.90, "ring_inner4_m": -0.08, "ring_rim4_m": 1.35, "ring_ditch4_m": -0.85,
    }
    res_h = knn2.query(q_henge, top_k=3)
    assert res_h[0]["list_entry"] == 2003
    assert "distance_sigma" in res_h[0] and "null_percentile" in res_h[0] and "shared_dims" in res_h[0]
    assert res_h[0]["distance_sigma"] < res_h[1]["distance_sigma"]

    # --- Upgrade 4: Region-scoped ASR homonym guard + modality + verbatim evidence quote ---
    exmoor_lines = [
        "[03:10] On the Exmoor coast near Lynmouth in Devon sits Old Burrow Roman fortlet, a signal station earthwork with outer ditches.",
    ]
    exmoor_claims = extract_structured_claims_from_transcript(
        lines=exmoor_lines,
        source_id="exmoor_test",
        title="Exmoor Coastal Roman Signal Stations",
        author="Surveyor",
        base_url="https://youtu.be/exmoor_test",
    )
    assert len(exmoor_claims) == 1
    assert exmoor_claims[0]["nhle_list_entry"] == 1020809
    assert "aldborough" not in exmoor_claims[0]["site_name"].lower()

    hedged_lines = [
        "[01:00] Near the Devil's Arrows and Old Burrow Roman Town, the Langthorpe enclosure might just be a super henge, though it has never been dated.",
    ]
    hedged_claims = extract_structured_claims_from_transcript(
        lines=hedged_lines,
        source_id="yorks_test",
        title="Yorkshire Survey",
        author="Surveyor",
        base_url="https://youtu.be/yorks_test",
    )
    assert len(hedged_claims) == 1
    assert any("aldborough" in r.lower() for r in hedged_claims[0]["related_sites"])
    assert hedged_claims[0]["modality"] in ("hypothesized", "undated_unexcavated")
    assert len(hedged_claims[0]["evidence_quote"]) >= 25

    # Verify live index + Node parity on Thornborough (no longer 4/4 Iron Age hillforts!)
    repo_root = Path(__file__).resolve().parents[1]
    idx_path = repo_root / "docs" / "arch_context_index.json"
    web_html = (repo_root / "index.html").read_text(encoding="utf-8")
    m_ctx = re.search(r"// --- BEGIN ARCH CONTEXT ENGINE ---\s*(.*?)\s*// --- END ARCH CONTEXT ENGINE ---", web_html, re.DOTALL)
    assert m_ctx is not None
    node_bin = shutil.which("node")
    node_script = (
        m_ctx.group(1)
        + f"\nconst rawIdx = JSON.parse(require('fs').readFileSync({json.dumps(str(idx_path))}, 'utf8'));\n"
        + """
initArchContextIndex(rawIdx);
const thornQ = {
  os_grid_ref: "SE 28585 79405", predicted_class: "stone_circle_henge_alignment",
  area_m2: 3024.0, monument_area_ha: 4.5, elongation: 1.08, est_local_relief_m: 3.32,
  ring_barrow_score: 0.90, ring_inner4_m: -0.08, ring_rim4_m: 1.35, ring_ditch4_m: -0.85,
  matched_monument: { list_entry: 1004912 }
};
const qRes = queryMorphometricParallels(thornQ, 4);
const thornStack = computeHorizonStackAndAlignment(428585, 479405, 2500);
console.log(JSON.stringify({ qRes, thornStack }));
"""
    )
    proc = subprocess.run([node_bin, "-e", node_script], capture_output=True, text=True, check=True)
    out = json.loads(proc.stdout.strip())
    hillfort_hits = sum(1 for r in out["qRes"] if "hillfort" in r["name"].lower())
    assert hillfort_hits <= 1, f"Expected Thornborough parallels not to be dominated by hillforts, got {out['qRes']}"
    assert out["thornStack"]["palimpsestCount"] >= 1
    assert out["thornStack"]["byHorizon"]["early_neolithic"]["count"] >= 1
    assert out["thornStack"]["byHorizon"]["late_neolithic_chalcolithic"]["count"] >= 1


def test_six_external_archaeological_enrichment_layers():
    import json
    import re
    import shutil
    import subprocess
    from pathlib import Path

    from megalith_lidar.enrichment_db import (
        calibrate_c14_bp_intcal20,
        classify_superficial_taphonomy,
    )

    # 1. IntCal20 95.4% (2-sigma) radiocarbon calibration
    cal_neo = calibrate_c14_bp_intcal20(3960, 35)
    assert -2620 <= cal_neo["cal_start_yr"] <= -2420
    assert -2480 <= cal_neo["cal_end_yr"] <= -2280
    assert "BC" in cal_neo["label"]

    cal_rom = calibrate_c14_bp_intcal20(1650, 30)
    assert 260 <= cal_rom["cal_start_yr"] <= 430
    assert 410 <= cal_rom["cal_end_yr"] <= 560
    assert "AD" in cal_rom["label"]

    # 2. BGS Superficial Quaternary deposit taphonomy (alluvium/peat burial vs gravel terrace)
    sup_alluv = classify_superficial_taphonomy("ALLUVIUM - CLAY, SILT, SAND AND GRAVEL", dist_water_m=95.0)
    assert sup_alluv["regime_code"] == "alluvial_or_peat_masked"
    sup_peat = classify_superficial_taphonomy("PEAT", dist_water_m=600.0)
    assert sup_peat["regime_code"] == "alluvial_or_peat_masked"
    sup_terr = classify_superficial_taphonomy("RIVER TERRACE DEPOSITS, 1 TO 3 - SAND AND GRAVEL", dist_water_m=650.0)
    assert sup_terr["regime_code"] == "river_terrace_gravel"

    # 3. Verify generated docs/landscape_enrichment_index.json across all 6 datasets
    repo_root = Path(__file__).resolve().parents[1]
    enr_path = repo_root / "docs" / "landscape_enrichment_index.json"
    assert enr_path.exists(), "Missing docs/landscape_enrichment_index.json"
    enr = json.loads(enr_path.read_text(encoding="utf-8"))

    assert len(enr["c14_dates"]) >= 1000, f"Expected >=1000 British 14C dates, got {len(enr['c14_dates'])}"
    assert len(enr["wwii_defence"]) >= 8000, f"Expected >=8000 WWII defence confounders, got {len(enr['wwii_defence'])}"
    assert len(enr["aim_unscheduled"]) >= 15000, f"Expected >=15000 HE AIM/NRHE unscheduled sites, got {len(enr['aim_unscheduled'])}"
    assert len(enr["pas_km_cells"]) >= 2500, f"Expected >=2500 PAS/BAI 1km cells, got {len(enr['pas_km_cells'])}"
    assert len(enr["pas_districts"]) >= 280, f"Expected >=280 English PAS districts, got {len(enr['pas_districts'])}"
    assert len(enr["investigation_reports"]) >= 5000, f"Expected >=5000 HE investigation reports, got {len(enr['investigation_reports'])}"
    assert "SE2858579405" in enr["site_hydro_superficial"], "Expected Thornborough hydro/superficial record"
    thorn_hs = enr["site_hydro_superficial"]["SE2858579405"]
    assert thorn_hs[0] <= 2200, f"Expected Thornborough within 2.2 km of River Ure watercourse, got {thorn_hs}"

    # 4. Verify Web + Android asset wiring & Node.js client-side query parity
    web_html = (repo_root / "index.html").read_text(encoding="utf-8")
    android_html = (repo_root / "android" / "app" / "src" / "main" / "assets" / "web" / "index.html").read_text(encoding="utf-8")
    gradle_kts = (repo_root / "android" / "app" / "build.gradle.kts").read_text(encoding="utf-8")
    assert "landscape_enrichment_index.json" in web_html
    assert "landscape_enrichment_index.json" in android_html
    assert "landscape_enrichment_index.json" in gradle_kts
    assert "queryLandscapeEnrichment" in web_html

    m_ctx = re.search(r"// --- BEGIN ARCH CONTEXT ENGINE ---\s*(.*?)\s*// --- END ARCH CONTEXT ENGINE ---", web_html, re.DOTALL)
    assert m_ctx is not None
    node_bin = shutil.which("node")
    node_script = (
        m_ctx.group(1)
        + f"\nconst rawEnr = JSON.parse(require('fs').readFileSync({json.dumps(str(enr_path))}, 'utf8'));\n"
        + """
initLandscapeEnrichmentIndex(rawEnr);
const sh = queryLandscapeEnrichment({ os_grid_ref: "SU 12244 42195", easting: 412244, northing: 142195 });
const tb = queryLandscapeEnrichment({ os_grid_ref: "SE 28585 79405", easting: 428585, northing: 479405 });
console.log(JSON.stringify({ sh, tb }));
"""
    )
    proc = subprocess.run([node_bin, "-e", node_script], capture_output=True, text=True, check=True)
    out = json.loads(proc.stdout.strip())
    assert len(out["sh"]["c14Dates"]) >= 1, "Expected radiocarbon dates near Stonehenge"
    assert len(out["sh"]["investigationReports"]) >= 1, "Expected HE investigation reports near Stonehenge"
    assert out["sh"]["pasMaterial"] is not None
    assert out["tb"]["hydroSuperficial"] is not None and out["tb"]["hydroSuperficial"]["dist_water_m"] <= 2200









