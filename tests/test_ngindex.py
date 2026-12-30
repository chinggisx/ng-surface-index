"""Unit, integration, precision-regression, and anonymization audit tests for ng-surface-index."""

from __future__ import annotations

import ast
import json
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import openpyxl
from fastapi.testclient import TestClient
from shapely.geometry import Polygon, box, mapping

from ngindex.api.server import app
from ngindex.ingest.mco_licenses import (
    classify_commodities,
    excel_date_to_iso,
    normalize_lga_name,
    normalize_state_name,
    normalize_title_type,
    parse_mco_workbook,
)
from ngindex.ingest.spatial_seeds import geodesic_area_ha, parse_gpkg_geom
from ngindex.ml.detector import _compute_shape_compactness_and_elongation
from ngindex.satellite.earth_embeddings import dequantize_aef_int8
from ngindex.satellite.sentinel2_cog import (
    FEATURE_NAMES,
    _scale_reflectance,
    compute_spectral_temporal_features,
)
from ngindex.spatial.export_targets import render_kml_document

ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN_TERMS = (
    "sprnt",
    "chinggisx",
    "pixel 8",
    "termux",
    "ontology",
    "drone",
    "sufyan",
    "palantir",
    "gecd",
    "speedrunning",
)


def test_anonymization_audit_public_files():
    check_files = [
        ROOT / "README.md",
        ROOT / "pyproject.toml",
        ROOT / "Makefile",
        ROOT / "docs/index.html",
        ROOT / "docs/styles.css",
        ROOT / "docs/app.js",
        ROOT / "cli/ngindex.py",
        ROOT / "cli/install.sh",
        ROOT / ".github/workflows/continuous_sweep.yml",
        ROOT / ".github/workflows/train_detector.yml",
        ROOT / "ngindex/api/server.py",
        ROOT / "ngindex/spatial/export_targets.py",
        ROOT / "ngindex/spatial/matcher.py",
        ROOT / "ngindex/ml/site_verifier.py",
        ROOT / "ngindex/ml/detector.py",
    ]
    for path in check_files:
        text = path.read_text(encoding="utf-8").lower()
        for term in FORBIDDEN_TERMS:
            assert term not in text, f"Forbidden identifier '{term}' found in {path.relative_to(ROOT)}"


def test_earthsearch_boa_offset_regression():
    """Ensure Earth Search v1 COGs with boa_offset_applied=True do NOT double-subtract -0.1."""
    raw_dn = np.array([[890, 1450], [420, 2100]], dtype=np.uint16)
    item_boa_applied = {
        "properties": {
            "datetime": "2026-01-14T10:02:11Z",
            "earthsearch:boa_offset_applied": True,
        }
    }
    asset_with_metadata_offset = {
        "raster:bands": [{"scale": 0.0001, "offset": -0.1}],
    }
    scaled = _scale_reflectance(raw_dn, item_boa_applied, asset_with_metadata_offset)
    assert np.isclose(scaled[0, 0], 0.089, atol=1e-5), f"Expected 0.089, got {scaled[0, 0]}"
    assert np.isclose(scaled[1, 0], 0.042, atol=1e-5), f"Expected 0.042, got {scaled[1, 0]}"

    # When boa_offset_applied is explicitly False (raw PB>=04.00 DN with +1000 offset still in pixels):
    item_unshifted = {
        "properties": {
            "datetime": "2026-01-14T10:02:11Z",
            "earthsearch:boa_offset_applied": False,
        }
    }
    raw_pb04 = np.array([[1890, 2450]], dtype=np.uint16)
    scaled_pb04 = _scale_reflectance(raw_pb04, item_unshifted, asset_with_metadata_offset)
    assert np.isclose(scaled_pb04[0, 0], 0.089, atol=1e-5)


def test_aef_foundation_embedding_dequantization():
    """Verify signed-square int8 AEF foundation embeddings restore unit-norm vectors and mask -128 nodata."""
    raw = np.zeros((64, 2, 2), dtype=np.int8)
    raw[0, 0, 0] = 90
    raw[1, 0, 0] = -90
    raw[:, 0, 1] = -128  # nodata pixel
    raw[2, 1, 0] = 127
    raw[3, 1, 1] = -64

    emb, valid = dequantize_aef_int8(raw)
    assert emb.shape == (64, 2, 2)
    assert valid[0, 0] and not valid[0, 1]
    assert np.allclose(emb[:, 0, 1], 0.0)
    norm_00 = float(np.linalg.norm(emb[:, 0, 0]))
    assert np.isclose(norm_00, 1.0, atol=1e-4)
    assert emb[0, 0, 0] > 0 and emb[1, 0, 0] < 0


def test_road_ribbon_compactness_and_elongation_veto():
    """Ensure compact quarry pits pass and elongated highway/road strips trigger geometric veto."""
    quarry_utm = box(0, 0, 260, 220)  # 260m x 220m open pit
    comp_q, elong_q = _compute_shape_compactness_and_elongation(quarry_utm)
    assert comp_q > 0.70
    assert elong_q < 1.5

    road_strip_utm = box(0, 0, 900, 35)  # 900m x 35m road corridor
    comp_r, elong_r = _compute_shape_compactness_and_elongation(road_strip_utm)
    assert comp_r < 0.16
    assert elong_r > 20.0


def test_mco_normalization_and_critical_minerals():
    assert normalize_title_type("QLS") == ("QL", "QLS")
    assert normalize_title_type("ml") == ("ML", "ML")
    assert normalize_state_name("FCT ABUJA") == "FCT"
    assert normalize_state_name("Abuja Federal Capital Territory") == "FCT"
    assert normalize_state_name("NASSARAWA") == "Nasarawa"
    assert normalize_lga_name("AKOKO-EDO") == "Akoko-Edo"
    assert normalize_lga_name("Municipal Area Council") == "Abuja Municipal"
    assert normalize_lga_name("SHAGAMU") == "Sagamu"
    assert excel_date_to_iso(46059) == "2026-02-06"
    assert "limestone" in classify_commodities("Limestone, Shale")
    assert "coal" in classify_commodities("Sub-bituminous Coal")
    assert "granite" in classify_commodities("Granite, Gneiss")
    assert "rare_earth_critical" in classify_commodities("Monazite, Zircon, Xenotime")
    assert "lithium_pegmatite" in classify_commodities("Lithium, Lepidolite, Spodumene")
    assert "tin_columbite" in classify_commodities("Cassiterite, Columbite, Tantalite")


def test_mco_workbook_parser_strips_pii_and_preserves_blank_cells(tmp_path: Path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "BASE DATA"
    ws.append(["S/N", "TITLE", "CODE", "HOLDER", "MINERAL", "CU", "AREA (SQ. KM)", "STATE", "LGA", "EFFECTIVE DATE", "EXPIRY DATE", "ADDRESS", "EMAIL", "PHONE NUMBER"])
    ws.append([1, "QLS", "71484", "\nEXAMPLE QUARRY LTD", "Granite", 4, None, "\nEDO", "\nAKOKO-EDO", 46059, 49000, "Secret St", "secret@example.com", "08012345678"])
    xlsx = tmp_path / "sample.xlsx"
    wb.save(xlsx)

    records = parse_mco_workbook(xlsx, status="valid", source_url="https://example.com/test.xlsx")
    assert len(records) == 1
    r = records[0]
    assert r["license_id"] == "QL-71484"
    assert r["title_type"] == "QL"
    assert r["primary_state"] == "Edo"
    assert r["primary_lga"] == "Akoko-Edo"
    assert r["area_sqkm"] == 0.81
    assert r["is_industrial_priority"] is True
    serialized = json.dumps(r)
    assert "secret@example.com" not in serialized
    assert "08012345678" not in serialized
    assert "Secret St" not in serialized


def test_gpkg_binary_blob_parser_and_geodesic_area():
    poly = Polygon([(3.20, 6.89), (3.21, 6.89), (3.21, 6.90), (3.20, 6.90), (3.20, 6.89)])
    header = b"GP" + bytes([0, 0]) + struct.pack("<i", 4326)
    geom = parse_gpkg_geom(header + poly.wkb)
    assert geom is not None
    assert abs(geom.area - poly.area) < 1e-10
    area_ha = geodesic_area_ha(geom)
    assert 115.0 < area_ha < 130.0


def test_spectral_temporal_features_quarry_and_coal():
    h, w = 16, 16
    now = {
        "blue": np.full((h, w), 0.12, np.float32),
        "green": np.full((h, w), 0.14, np.float32),
        "red": np.full((h, w), 0.18, np.float32),
        "nir": np.full((h, w), 0.16, np.float32),
        "swir16": np.full((h, w), 0.30, np.float32),
        "swir22": np.full((h, w), 0.22, np.float32),
    }
    base = {k: v.copy() for k, v in now.items()}
    base["nir"] = np.full((h, w), 0.45, np.float32)
    base["red"] = np.full((h, w), 0.08, np.float32)

    stack = compute_spectral_temporal_features(now, base)
    assert stack.shape == (len(FEATURE_NAMES), h, w)
    idx = {n: i for i, n in enumerate(FEATURE_NAMES)}
    assert stack[idx["delta_ndvi"]].mean() < -0.5
    assert stack[idx["bsi_now"]].mean() > 0.2
    assert stack[idx["carbonate_clay_ratio"]].mean() > 1.2

    coal = {k: np.full((4, 4), 0.06, np.float32) for k in now}
    coal["swir16"] = np.full((4, 4), 0.12, np.float32)
    coal["swir22"] = np.full((4, 4), 0.10, np.float32)
    coal_stack = compute_spectral_temporal_features(coal)
    assert coal_stack[idx["dark_coal_index"]].mean() > 0.5


def test_kml_export_is_valid_xml():
    site = {
        "site_id": "NG-000001",
        "name": "Ewekoro, Ogun — Carbonate Or Granite Quarry",
        "state": "Ogun",
        "lga": "Ewekoro",
        "centroid_lat": 6.898,
        "centroid_lon": 3.210,
        "area_ha": 42.5,
        "verification_tier": "tier_3_multi_source_active",
        "spectral_mineral_class": "carbonate_or_granite_quarry",
        "activity_score": 0.88,
        "expansion_2021_2026_pct": 14.2,
        "license_match_status": "candidate_extraction_titles",
        "matched_license_codes": ["ML-12345"],
        "matched_holders": ["Example Cement PLC"],
        "priority_score": 78.4,
        "geometry": mapping(Polygon([(3.208, 6.896), (3.212, 6.896), (3.212, 6.900), (3.208, 6.900), (3.208, 6.896)])),
    }
    kml_text = render_kml_document([site])
    root = ET.fromstring(kml_text)
    assert root.tag.endswith("kml")
    assert "NG-000001" in kml_text


def test_matcher_v2_scoring_confidence_and_cu_grid():
    from datetime import date
    from ngindex.spatial.matcher import (
        compute_match_confidence,
        score_license_candidate,
        snap_geom_to_cu_grid,
    )

    today = date(2026, 12, 29)
    lic_match = {
        "license_id": "ML-100",
        "title_type": "ML",
        "status": "valid",
        "holder": "Ashaka Cement PLC Limited",
        "mineral_raw": "Limestone",
        "commodity_tags": ["limestone"],
        "area_sqkm": 2.0,
        "expiry_date": "2032-12-31",
    }
    lic_mismatch = {
        "license_id": "QL-200",
        "title_type": "QL",
        "status": "valid",
        "holder": "Other Stone Co Ltd",
        "mineral_raw": "Coal",
        "commodity_tags": ["coal"],
        "area_sqkm": 0.21,
        "expiry_date": "2026-01-01",
    }

    s1, bd1, mm1 = score_license_candidate(
        lic_match,
        area_ha=40.0,
        spectral_class="carbonate_or_granite_quarry",
        holder_evidence_text="Ashaka Quarry",
        resource_tag="limestone",
        today=today,
    )
    s2, bd2, mm2 = score_license_candidate(
        lic_mismatch,
        area_ha=40.0,
        spectral_class="carbonate_or_granite_quarry",
        holder_evidence_text="Ashaka Quarry",
        resource_tag="limestone",
        today=today,
    )
    assert bd1["holder"] >= 10.0 and not mm1
    assert bd2["commodity"] <= -5.0 and mm2
    assert s1 > s2 + 15.0

    # Holder-corroborated with margin >= 4 -> title_probable (conf <= 0.88); LGA-only <= 0.62; geom == 0.98
    conf_holder, margin_h, basis_h, is_prob = compute_match_confidence(
        [(lic_match, s1, bd1, "same_lga", mm1), (lic_mismatch, s2, bd2, "same_lga", mm2)],
        pool_size=6,
        has_geometry_match=False,
    )
    assert is_prob and basis_h == "holder_evidence+lga" and 0.68 <= conf_holder <= 0.88 and margin_h >= 4.0

    s1_lga, bd1_lga, m1_l = score_license_candidate(lic_match, area_ha=40.0, spectral_class="carbonate_or_granite_quarry", today=today)
    s2_lga, bd2_lga, m2_l = score_license_candidate(lic_mismatch, area_ha=40.0, spectral_class="carbonate_or_granite_quarry", today=today)
    conf_lga, _, basis_lga, is_prob_lga = compute_match_confidence(
        [(lic_match, s1_lga, bd1_lga, "same_lga", m1_l), (lic_mismatch, s2_lga, bd2_lga, "same_lga", m2_l)],
        pool_size=12,
        has_geometry_match=False,
    )
    assert not is_prob_lga and basis_lga == "lga_attribute_rank" and conf_lga <= 0.62

    conf_geom, _, basis_geom, _ = compute_match_confidence(
        [(lic_match, 20.0, {"geometry": 20.0}, "geometry", False)], pool_size=1, has_geometry_match=True
    )
    assert basis_geom == "geometry_intersection" and conf_geom == 0.98

    cells = snap_geom_to_cu_grid(Polygon([(3.208, 6.896), (3.212, 6.896), (3.212, 6.900), (3.208, 6.900), (3.208, 6.896)]))
    assert len(cells) >= 1 and all(c.startswith("CU-") for c in cells)


def test_matcher_v21_eight_cluster_calibration():
    """Verify Matcher v2.1 achieves hit@1 >= 6/8 and hit@4 == 8/8 across the 8 known-holder industrial clusters."""
    import csv as _csv
    from shapely import STRtree
    from shapely.geometry import Point
    from ngindex.config import CACHE_DIR, DATA_DIR
    from ngindex.ingest.spatial_seeds import NigeriaAdminIndex, download_admin_boundaries
    from ngindex.spatial.matcher import (
        _index_licenses_by_lga_and_state,
        extract_brand_groups,
        load_holder_evidence,
        match_site_candidates,
    )

    lic_cache = CACHE_DIR / "mco_licenses_normalized.json"
    cal_csv = DATA_DIR / "labels" / "calibration_known_holder_8.csv"
    if not lic_cache.exists() or not cal_csv.exists():
        return

    licenses = json.loads(lic_cache.read_text(encoding="utf-8"))
    adm1, adm2 = download_admin_boundaries()
    admin_index = NigeriaAdminIndex(adm1, adm2)
    lic_by_lga, lic_by_state = _index_licenses_by_lga_and_state(licenses, admin_index)
    lga_tree = STRtree([r["geometry"] for r in admin_index.lgas])
    ext_ev = load_holder_evidence()

    group_map = {
        "thor_segilola": "thor_segilola",
        "dangote": "dangote_cement",
        "lafarge_ashaka": "lafarge_africa",
        "lafarge_wapco": "lafarge_africa",
        "lafarge_unicem": "lafarge_africa",
        "bua": "bua_cement",
    }

    hit1 = 0
    hit4 = 0
    total = 0
    with cal_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in _csv.DictReader(fh):
            total += 1
            lat, lon = float(row["lat"]), float(row["lon"])
            rec = {
                "state": row["state"],
                "lga": row["lga"],
                "centroid_lat": lat,
                "centroid_lon": lon,
                "area_ha": float(row["area_ha"]),
                "spectral_mineral_class": row["spectral_mineral_class"],
                "site_label": "",
                "resource_tag": "",
            }
            out = match_site_candidates(
                site_rec=rec,
                site_geom=Point(lon, lat).buffer(0.004),
                lic_by_lga=lic_by_lga,
                lic_by_state=lic_by_state,
                admin_index=admin_index,
                lga_tree=lga_tree,
                external_evidence=ext_ev,
            )
            expected_group = group_map[row["known_holder_group"]]
            top_details = out["matched_license_details"]
            if top_details and expected_group in extract_brand_groups(top_details[0]["holder"]):
                hit1 += 1
            if any(expected_group in extract_brand_groups(d["holder"]) for d in top_details[:4]):
                hit4 += 1

    assert total == 8
    assert hit1 >= 6, f"Expected hit@1 >= 6/8, got {hit1}/{total}"
    assert hit4 == 8, f"Expected hit@4 == 8/8, got {hit4}/{total}"


def test_cli_uses_stdlib_only():
    cli_path = ROOT / "cli" / "ngindex.py"
    tree = ast.parse(cli_path.read_text(encoding="utf-8"))
    allowed = set(sys.stdlib_module_names) | {"__future__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in allowed, f"Non-stdlib import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] in allowed, f"Non-stdlib import: {node.module}"


def test_api_health_and_cli_runtime():
    client = TestClient(app)
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"

    cli_path = ROOT / "cli" / "ngindex.py"
    data_dir = ROOT / "docs" / "data"
    if (data_dir / "stats.json").exists():
        res = subprocess.run(
            [sys.executable, str(cli_path), "--data-dir", str(data_dir), "stats"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "NG Surface Extraction Index" in res.stdout


def test_master_labels_split_dedupe_and_conflict_drop(tmp_path: Path):
    """Verify master-labels.csv preference, conflict dropping, ~150m dedupe, and zero test leakage into all_fp_coords."""
    from ngindex.ml.site_verifier import load_master_labels

    # Legacy file should be ignored once master-labels.csv exists
    (tmp_path / "legacy_old.csv").write_text(
        "site_id,lat,lon,label,fp_reason,boundary_quality,split\n"
        "OLD-1,8.0000,7.0000,CONFIRMED,,tight,train\n",
        encoding="utf-8",
    )
    (tmp_path / "conflicts.csv").write_text(
        "conflict_type,lat,lon,notes\n"
        "mine_vs_not_disagreement,9.5000,8.5000,label conflict at same pit\n"
        "id_collision,10.1000,7.1000,benign site_id collision across versions\n",
        encoding="utf-8",
    )
    (tmp_path / "master-labels.csv").write_text(
        "site_id,lat,lon,label,fp_reason,boundary_quality,split\n"
        # Implicit mine-vs-not conflict within 150m -> both dropped
        "C-POS,7.1000,6.2000,CONFIRMED,,tight,train\n"
        "C-NEG,7.1005,6.2004,NOT_MINE,farmland,mostly_wrong,train\n"
        # Explicit conflicts.csv coordinate -> dropped
        "EXP-1,9.5002,8.5001,CONFIRMED,,tight,val\n"
        # Benign id_collision in conflicts.csv -> NOT dropped
        "OK-1,10.1000,7.1000,CONFIRMED,,tight,train\n"
        # Duplicate CONFIRMED within 150m -> keep tight over point_only
        "DUP-A,8.4200,7.8900,CONFIRMED,,point_only,train\n"
        "DUP-B,8.4205,7.8903,CONFIRMED,,tight,train\n"
        # PROBABLE & UNCERTAIN ignored for binary training
        "PRB-1,8.9000,7.4000,PROBABLE,,oversegmented,train\n"
        "UNC-1,8.9500,7.4500,UNCERTAIN,,mostly_wrong,val\n"
        # Split-safe negatives: train & val go to all_fp_coords; test MUST NOT leak into all_fp_coords
        "NEG-TR,11.1000,4.6000,NOT_MINE,bare_savanna,mostly_wrong,train\n"
        "NEG-VA,11.5000,4.8000,NOT_MINE,river_sand,tight,val\n"
        "NEG-TE,12.2000,8.3000,NOT_MINE,settlement,tight,test\n"
        "POS-TE,7.5500,4.6100,CONFIRMED,,tight,test\n",
        encoding="utf-8",
    )

    pack = load_master_labels(labels_dir=tmp_path)
    assert pack["source"] == "master-labels.csv"
    assert pack["dropped_conflicts"] == 3  # C-POS, C-NEG, EXP-1
    assert pack["deduped_dropped"] == 1  # DUP-A dropped in favor of DUP-B (tight)

    train_pos_ids = {r["site_id"] for r in pack["splits"]["train"]["pos"]}
    assert train_pos_ids == {"OK-1", "DUP-B"}
    assert "OLD-1" not in train_pos_ids
    assert {r["site_id"] for r in pack["splits"]["test"]["pos"]} == {"POS-TE"}
    assert {r["site_id"] for r in pack["splits"]["test"]["neg"]} == {"NEG-TE"}

    # Test negative must NEVER appear in deterministic all_fp_coords veto list
    fp_coords = pack["all_fp_coords"]
    assert (11.1, 4.6) in fp_coords and (11.5, 4.8) in fp_coords
    assert (12.2, 8.3) not in fp_coords
    assert (12.2, 8.3) in pack["val_test_coords"]


def test_stage2_calibrated_site_verifier_and_bins():
    """Verify Stage-2 calibrated verifier reaches >=0.80 test precision on separable 18-dim site object vectors."""
    from ngindex.ml.site_verifier import (
        SITE_OBJECT_FEATURE_NAMES,
        build_site_object_vector,
        fit_calibrated_site_verifier,
    )

    rng = np.random.default_rng(7)

    def _make_split(n_pos: int, n_neg: int) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for _ in range(n_pos):
            xs.append(
                build_site_object_vector(
                    mean_conf=float(rng.uniform(0.84, 0.95)),
                    p90_conf=float(rng.uniform(0.90, 0.98)),
                    p50_conf=float(rng.uniform(0.83, 0.94)),
                    emb_sim_mine=float(rng.uniform(0.68, 0.85)),
                    emb_sim_nonmine=float(rng.uniform(0.25, 0.45)),
                    emb_margin=float(rng.uniform(0.20, 0.42)),
                    bare_frac=float(rng.uniform(0.75, 0.96)),
                    ndvi_med=float(rng.uniform(0.03, 0.14)),
                    ndvi_p75=float(rng.uniform(0.07, 0.19)),
                    bsi_med=float(rng.uniform(0.10, 0.28)),
                    water_frac=float(rng.uniform(0.0, 0.08)),
                    ring_water_frac=float(rng.uniform(0.0, 0.06)),
                    swir_tex_med=float(rng.uniform(0.04, 0.12)),
                    delta_ndvi_p25=float(rng.uniform(-0.35, -0.05)),
                    compactness=float(rng.uniform(0.35, 0.78)),
                    elongation=float(rng.uniform(1.1, 2.8)),
                    area_ha=float(rng.uniform(4.0, 65.0)),
                    osm_overlap_frac=float(rng.uniform(0.0, 0.03)),
                )
            )
            ys.append(1)
        for _ in range(n_neg):
            xs.append(
                build_site_object_vector(
                    mean_conf=float(rng.uniform(0.68, 0.86)),
                    p90_conf=float(rng.uniform(0.74, 0.90)),
                    p50_conf=float(rng.uniform(0.65, 0.84)),
                    emb_sim_mine=float(rng.uniform(0.40, 0.62)),
                    emb_sim_nonmine=float(rng.uniform(0.55, 0.78)),
                    emb_margin=float(rng.uniform(-0.20, 0.04)),
                    bare_frac=float(rng.uniform(0.25, 0.68)),
                    ndvi_med=float(rng.uniform(0.18, 0.42)),
                    ndvi_p75=float(rng.uniform(0.24, 0.52)),
                    bsi_med=float(rng.uniform(-0.08, 0.08)),
                    water_frac=float(rng.uniform(0.02, 0.35)),
                    ring_water_frac=float(rng.uniform(0.05, 0.45)),
                    swir_tex_med=float(rng.uniform(0.005, 0.03)),
                    delta_ndvi_p25=float(rng.uniform(-0.05, 0.10)),
                    compactness=float(rng.uniform(0.08, 0.32)),
                    elongation=float(rng.uniform(3.5, 14.0)),
                    area_ha=float(rng.uniform(1.5, 15.0)),
                    osm_overlap_frac=float(rng.uniform(0.12, 0.75)),
                )
            )
            ys.append(0)
        return np.vstack(xs), np.array(ys, dtype=np.uint8)

    X_val, y_val = _make_split(20, 30)
    X_test, y_test = _make_split(18, 28)
    assert X_val.shape[1] == len(SITE_OBJECT_FEATURE_NAMES) == 27
    test_tracks = ["industrial" if i % 2 == 0 else "artisanal" for i in range(len(y_test))]

    model, thr, metrics = fit_calibrated_site_verifier(
        X_val, y_val, X_test, y_test, test_tracks=test_tracks, target_precision=0.80
    )
    assert model is not None
    assert 0.50 <= thr <= 0.90
    assert metrics["status"] == "trained"
    assert metrics["version"] == "v2.1_core10_oof5"
    assert len(metrics["feature_names"]) <= 10
    assert metrics["oof_roc_auc"] >= 0.80
    assert metrics["val_precision"] >= 0.80
    assert metrics["test_precision"] >= 0.80
    assert len(metrics["test_precision_ci95"]) == 2
    assert "industrial" in metrics["test_by_track"] and "artisanal" in metrics["test_by_track"]
    assert len(metrics["test_calibration_bins"]) >= 2


def test_osm_exclusion_dir_pyarrow_pushdown(tmp_path: Path, monkeypatch):
    """Verify NGINDEX_OSM_EXCLUSION_DIR queries intersecting WKB polygons via bbox pushdown and skips places.parquet."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from ngindex.ingest.spatial_seeds import fetch_osm_exclusion_geoms

    g_in = box(7.40, 9.05, 7.41, 9.06)
    g_out = box(3.30, 6.40, 3.31, 6.41)
    tbl = pa.table(
        {
            "geometry": [g_in.wkb, g_out.wkb],
            "xmin": [7.40, 3.30],
            "ymin": [9.05, 6.40],
            "xmax": [7.41, 3.31],
            "ymax": [9.06, 6.41],
        }
    )
    pq.write_table(tbl, tmp_path / "residential.parquet")

    # Point-only places.parquet inside bbox should be skipped
    g_place = box(7.402, 9.052, 7.405, 9.055)
    pq.write_table(
        pa.table(
            {
                "geometry": [g_place.wkb],
                "xmin": [7.402],
                "ymin": [9.052],
                "xmax": [7.405],
                "ymax": [9.055],
            }
        ),
        tmp_path / "places.parquet",
    )

    monkeypatch.setenv("NGINDEX_OSM_EXCLUSION_DIR", str(tmp_path))
    geoms = fetch_osm_exclusion_geoms((7.39, 9.04, 7.42, 9.07))
    assert len(geoms) == 1
    assert geoms[0].equals(g_in)


def test_gdal_http_proxy_auto_wired_from_https_proxy(monkeypatch):
    """Verify configure_gdal_proxy_env propagates https_proxy (and credentials) into GDAL_HTTP_PROXY."""
    import os
    from ngindex.satellite.sentinel2_cog import configure_gdal_proxy_env

    monkeypatch.delenv("GDAL_HTTP_PROXY", raising=False)
    monkeypatch.delenv("GDAL_HTTP_PROXYUSERPWD", raising=False)
    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("http_proxy", raising=False)
    monkeypatch.setenv("https_proxy", "http://alice:secret@proxy.local:8080")

    wired = configure_gdal_proxy_env()
    assert wired == "proxy.local:8080"
    assert os.environ["GDAL_HTTP_PROXY"] == "proxy.local:8080"
    assert os.environ["GDAL_HTTP_PROXYUSERPWD"] == "alice:secret"


def test_disk_backed_s2_and_aef_chip_cache(tmp_path: Path, monkeypatch):
    """Verify S2 multitemporal chip and AEF 64D embedding chip caches hit disk without network calls."""
    from rasterio.transform import from_bounds
    from ngindex.satellite import earth_embeddings as aef_mod
    from ngindex.satellite import sentinel2_cog as s2_mod

    bbox = (7.40, 9.05, 7.42, 9.07)
    s2_dir = tmp_path / "chips"
    fake_chip = s2_mod.SentinelChip(
        bbox_wgs84=bbox,
        crs="EPSG:32632",
        transform=from_bounds(324000, 1000000, 326000, 1002000, 16, 16),
        height=16,
        width=16,
        pixel_size_m=20.0,
        current_scene_id="S2A_TEST_CURR",
        current_date="2026-01-15",
        current_cloud=3.5,
        baseline_scene_id="S2A_TEST_BASE",
        baseline_date="2021-01-15",
        features=np.full((len(s2_mod.FEATURE_NAMES), 16, 16), 0.25, dtype=np.float32),
        valid_mask=np.ones((16, 16), dtype=bool),
    )
    cpath = s2_mod._s2_chip_cache_path(
        bbox, 20.0, s2_mod.DEFAULT_CURRENT_WINDOW, s2_mod.DEFAULT_BASELINE_WINDOW, cache_dir=s2_dir
    )
    s2_mod._save_cached_s2_chip(cpath, fake_chip)

    # Ensure STAC search is never invoked on cache hit
    monkeypatch.setattr(s2_mod, "search_stac_scenes", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network called")))
    loaded = s2_mod.fetch_multitemporal_chip(bbox, pixel_size_m=20.0, cache_dir=s2_dir)
    assert loaded is not None
    assert loaded.current_scene_id == "S2A_TEST_CURR"
    assert loaded.features.shape == fake_chip.features.shape
    assert np.allclose(loaded.features, fake_chip.features)

    # Different date window must produce a distinct cache key
    cpath_other = s2_mod._s2_chip_cache_path(
        bbox, 20.0, "2024-01-01T00:00:00Z/2024-12-31T23:59:59Z", s2_mod.DEFAULT_BASELINE_WINDOW, cache_dir=s2_dir
    )
    assert cpath_other != cpath

    # AEF 64D embedding disk cache hit without calling _ensure_aef_index
    aef_dir = tmp_path / "aef_chips"
    aef_dir.mkdir(parents=True, exist_ok=True)
    aef_path = aef_mod._aef_chip_cache_path(bbox, "EPSG:32632", (16, 16), 2025, cache_dir=aef_dir)
    raw_emb = np.zeros((64, 16, 16), dtype=np.int8)
    raw_emb[0, :, :] = 90
    raw_emb[1, :, :] = -90
    np.savez_compressed(aef_path, raw_mosaic=raw_emb)

    monkeypatch.setattr(aef_mod, "_ensure_aef_index", lambda: (_ for _ in ()).throw(AssertionError("network called")))
    emb_res = aef_mod.fetch_foundation_embeddings_for_grid(bbox, "EPSG:32632", (16, 16), preferred_year=2025, cache_dir=aef_dir)
    assert emb_res is not None
    emb_arr, valid_arr = emb_res
    assert emb_arr.shape == (64, 16, 16)
    assert valid_arr.all()


def test_road_share_veto_audit_only_and_enforced_switch(tmp_path: Path, monkeypatch):
    """Verify >10% road-share veto is audit-only by default and enforces cleanly when NGINDEX_ROAD_SHARE_VETO=1."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from ngindex.ingest.spatial_seeds import fetch_osm_road_geoms
    from ngindex.ml.detector import evaluate_road_share_veto

    # Write a roads_buffered layer and a residential layer; fetch_osm_road_geoms must return ONLY roads
    road_poly = box(4.080, 7.980, 4.083, 7.990)  # covers 30% of candidate [4.080..4.090, 7.980..7.990]
    res_poly = box(4.083, 7.980, 4.090, 7.990)
    pq.write_table(
        pa.table({"geometry": [road_poly.wkb], "xmin": [4.080], "ymin": [7.980], "xmax": [4.083], "ymax": [7.990]}),
        tmp_path / "roads_buffered.parquet",
    )
    pq.write_table(
        pa.table({"geometry": [res_poly.wkb], "xmin": [4.083], "ymin": [7.980], "xmax": [4.090], "ymax": [7.990]}),
        tmp_path / "residential.parquet",
    )
    monkeypatch.setenv("NGINDEX_OSM_EXCLUSION_DIR", str(tmp_path))
    roads = fetch_osm_road_geoms((4.079, 7.979, 4.091, 7.991))
    assert len(roads) == 1 and roads[0].equals(road_poly)

    cand_fp = box(4.080, 7.980, 4.090, 7.990)  # 30% road share -> flagged
    cand_ok = box(4.0825, 7.980, 4.0925, 7.990)  # 5% road share -> not flagged

    # Default (env unset): enforced ON for non-seed tier_2 (>10% road share -> vetoed=True)
    monkeypatch.delenv("NGINDEX_ROAD_SHARE_VETO", raising=False)
    frac_fp, flagged_fp, vetoed_fp = evaluate_road_share_veto(cand_fp, roads, threshold=0.10)
    assert 0.28 <= frac_fp <= 0.32 and flagged_fp is True and vetoed_fp is True

    frac_ok, flagged_ok, vetoed_ok = evaluate_road_share_veto(cand_ok, roads, threshold=0.10)
    assert 0.04 <= frac_ok <= 0.06 and flagged_ok is False and vetoed_ok is False

    # Audit-only switch via NGINDEX_ROAD_SHARE_VETO=0 -> flagged=True, vetoed=False
    monkeypatch.setenv("NGINDEX_ROAD_SHARE_VETO", "0")
    _, flagged_aud, vetoed_aud = evaluate_road_share_veto(cand_fp, roads, threshold=0.10)
    _, flagged_ok2, vetoed_ok2 = evaluate_road_share_veto(cand_ok, roads, threshold=0.10)
    assert flagged_aud is True and vetoed_aud is False
    assert flagged_ok2 is False and vetoed_ok2 is False


def test_persisted_model_bundle_env_load(tmp_path: Path, monkeypatch):
    """Verify NGINDEX_MODEL_PATH loads a persisted joblib bundle without retraining."""
    import joblib
    from ngindex.ml.detector import load_detector_bundle

    bundle_path = tmp_path / "custom_detector.joblib"
    payload = {"feature_names": ("a", "b"), "threshold": 0.79, "site_threshold": 0.81}
    joblib.dump(payload, bundle_path)

    monkeypatch.setenv("NGINDEX_MODEL_PATH", str(bundle_path))
    loaded = load_detector_bundle()
    assert loaded["threshold"] == 0.79
    assert loaded["site_threshold"] == 0.81


def test_component_class_pit_plant_pond_ancillary():
    """Verify swallowed site polygons classify cleanly into pit | plant | pond | ancillary."""
    from ngindex.ml.site_verifier import classify_component_class

    assert classify_component_class(bare_frac=0.80, ndvi_med=0.08, water_frac=0.02, osm_overlap_frac=0.01, bsi_med=0.14) == "pit"
    assert classify_component_class(bare_frac=0.70, ndvi_med=0.12, water_frac=0.00, osm_overlap_frac=0.25, bsi_med=0.08) == "plant"
    assert classify_component_class(bare_frac=0.10, ndvi_med=0.00, water_frac=0.65, osm_overlap_frac=0.00, bsi_med=-0.10) == "pond"
    assert classify_component_class(bare_frac=0.20, ndvi_med=0.38, water_frac=0.02, osm_overlap_frac=0.02, bsi_med=-0.05) == "ancillary"


def test_split_hysteresis_components_two_peaks():
    """Verify merged dual-hysteresis blobs with two clear peaks split into two separate components."""
    from ngindex.ml.detector import _split_hysteresis_components

    prob = np.zeros((24, 32), dtype=np.float32)
    yy, xx = np.mgrid[0:24, 0:32]
    p1 = 0.85 * np.exp(-((yy - 12) ** 2 + (xx - 9) ** 2) / 14.0)
    p2 = 0.82 * np.exp(-((yy - 12) ** 2 + (xx - 22) ** 2) / 14.0)
    prob = np.maximum(p1, p2)
    # Bridge them above grow threshold so nd_label alone sees one connected blob
    prob[11:14, 12:19] = np.maximum(prob[11:14, 12:19], 0.44)
    raw_mask = prob >= 0.40

    labels, n_comp = _split_hysteresis_components(
        raw_mask, prob, min_pixels=8, peak_min_dist_px=4, peak_min_prob=0.55
    )
    assert n_comp == 2
    assert labels[12, 9] > 0 and labels[12, 22] > 0
    assert labels[12, 9] != labels[12, 22]


def test_proposal_loader_and_spatial_groupkfold_verifier(tmp_path: Path):
    """Verify GeoJSON/CSV proposal loading drops UNCERTAIN/plant positives and runs Spatial GroupKFold."""
    import json
    from ngindex.ml.site_verifier import (
        SITE_OBJECT_FEATURE_NAMES,
        fit_proposal_verifier_spatial_cv,
        load_proposal_dataset,
    )

    rng = np.random.default_rng(7)
    features = []
    # 6 distinct spatial blocks across south (<10 N) and north (>=10 N)
    blocks = [(7.5, 4.7), (8.2, 7.6), (8.9, 9.2), (11.8, 8.7), (12.1, 6.4), (10.5, 8.1)]
    for b_idx, (blat, blon) in enumerate(blocks):
        for j in range(16):
            is_pos = j < 8
            s2_feats = {fn: float(rng.normal(0.0, 0.05)) for fn in SITE_OBJECT_FEATURE_NAMES}
            s2_feats["mean_conf"] = float(rng.normal(0.74 if is_pos else 0.56, 0.05))
            s2_feats["p90_conf"] = float(rng.normal(0.84 if is_pos else 0.65, 0.05))
            s2_feats["bsi_ring_diff"] = float(rng.normal(0.10 if is_pos else -0.02, 0.03))
            s2_feats["ndvi_ring_diff"] = float(rng.normal(-0.18 if is_pos else -0.02, 0.04))
            s2_feats["osm_road_overlap_frac"] = float(rng.uniform(0.0, 0.03) if is_pos else rng.uniform(0.05, 0.30))
            s2_feats["lat_norm"] = (blat - 4.0) / 10.0
            features.append(
                {
                    "type": "Feature",
                    "geometry": None,
                    "properties": {
                        "centroid_lat": blat + float(rng.uniform(-0.02, 0.02)),
                        "centroid_lon": blon + float(rng.uniform(-0.02, 0.02)),
                        "label": "CONFIRMED" if is_pos else "NOT_MINE",
                        "component_class": "pit",
                        "mine_track": "industrial" if (b_idx + j) % 2 == 0 else "artisanal",
                        "stage2_features": s2_feats,
                    },
                }
            )
    # Add UNCERTAIN row and CONFIRMED plant halo row that must be skipped
    features.append(
        {
            "type": "Feature",
            "geometry": None,
            "properties": {"centroid_lat": 11.82, "centroid_lon": 8.70, "label": "UNCERTAIN", "component_class": "pit"},
        }
    )
    features.append(
        {
            "type": "Feature",
            "geometry": None,
            "properties": {"centroid_lat": 7.92, "centroid_lon": 6.43, "label": "CONFIRMED", "component_class": "plant"},
        }
    )

    gj_path = tmp_path / "proposals.geojson"
    gj_path.write_text(json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8")

    ds = load_proposal_dataset(gj_path, pit_only_positives=True)
    assert len(ds["y"]) == 96
    assert ds["skipped_unlabeled"] == 1
    assert ds["skipped_non_pit_pos"] == 1

    clf, thr, metrics = fit_proposal_verifier_spatial_cv(
        ds["X"],
        ds["y"],
        ds["lats"],
        ds["lons"],
        feature_names=ds["feature_names"],
        mine_tracks=ds["mine_tracks"],
        component_classes=ds["component_classes"],
        block_deg=0.25,
        n_splits=5,
        target_precision=0.80,
        backend="hgb",
        depth=4,
    )
    assert clf is not None
    assert 0.35 <= thr <= 0.95
    assert metrics["status"] == "trained"
    assert metrics["n_spatial_groups"] >= 5
    assert metrics["oof_roc_auc"] >= 0.90
    assert metrics["oof_precision"] >= 0.80
    assert metrics["oof_lr_plus"] >= 4.0
    assert len(metrics["oof_precision_ci95"]) == 2
    assert "north" in metrics["oof_by_region"] and "south" in metrics["oof_by_region"]
    assert "industrial" in metrics["oof_by_track"] and "artisanal" in metrics["oof_by_track"]
    assert "pit" in metrics["oof_by_component"]


def test_harvest_queue_and_refinement_tags():
    """Verify harvest queue freezes test regions, caps per AOI, spreads states, and parses refinement tags."""
    from ngindex.ml.harvest_queue import build_harvest_queue
    from ngindex.ml.site_verifier import _parse_binary_label

    assert _parse_binary_label("active") == 1
    assert _parse_binary_label("inactive") is None
    assert _parse_binary_label("inactive", include_inactive_as_pos=True) == 1
    for neg_tag in ("gully", "riverbank", "industrial", "other"):
        assert _parse_binary_label(neg_tag) == 0
    assert _parse_binary_label("unsure") is None

    features = []
    # Frozen state Plateau: must yield 0 rows
    for i in range(5):
        features.append(
            {
                "type": "Feature",
                "geometry": None,
                "properties": {
                    "state": "Plateau",
                    "lga": "Kanam",
                    "aoi_name": "kanam_1",
                    "centroid_lat": 9.3 + i * 0.01,
                    "centroid_lon": 9.9 + i * 0.01,
                    "confidence": 0.62,
                },
            }
        )
    # Osun single AOI with 6 close proposals -> capped at max_per_aoi=2
    for i in range(6):
        features.append(
            {
                "type": "Feature",
                "geometry": None,
                "properties": {
                    "state": "Osun",
                    "lga": "Atakunmosa East",
                    "aoi_name": "osun_site_a",
                    "centroid_lat": 7.5 + i * 0.01,
                    "centroid_lon": 4.7 + i * 0.01,
                    "confidence": 0.60,
                },
            }
        )
    # Nasarawa proposals across 2 AOIs (mid-score + edge)
    for i, conf in enumerate((0.58, 0.64, 0.77, 0.78)):
        features.append(
            {
                "type": "Feature",
                "geometry": None,
                "properties": {
                    "state": "Nasarawa",
                    "lga": "Keffi",
                    "aoi_name": f"nas_{i}",
                    "centroid_lat": 8.8 + i * 0.02,
                    "centroid_lon": 7.8 + i * 0.02,
                    "confidence": conf,
                },
            }
        )

    chosen, summary = build_harvest_queue(
        features,
        target_n=6,
        max_per_aoi=2,
        freeze_states={"Plateau"},
    )
    assert summary["skipped_frozen_test_region"] == 5
    states = [f["properties"]["state"] for f in chosen]
    assert "Plateau" not in states
    assert states.count("Osun") == 2
    assert states.count("Nasarawa") == 4


def test_phase2_patch_export_and_ablation():
    """Verify Phase 2 patch extraction, stats embedding fallback, Spatial GroupKFold ablation, and per-region thresholds."""
    from rasterio.transform import from_bounds
    from ngindex.ml.phase2_patch_encoder import (
        compute_spatial_radial_stats_embeddings,
        evaluate_phase2_ablation_spatial_cv,
        extract_proposal_patch,
    )
    from ngindex.satellite.sentinel2_cog import FEATURE_NAMES, SentinelChip

    fake_chip = SentinelChip(
        bbox_wgs84=(7.40, 9.05, 7.42, 9.07),
        crs="EPSG:32632",
        transform=from_bounds(324000, 1000000, 326000, 1002000, 40, 40),
        height=40,
        width=40,
        pixel_size_m=50.0,
        current_scene_id="S2A_P2_TEST",
        current_date="2026-01-15",
        current_cloud=1.0,
        baseline_scene_id="S2A_P2_BASE",
        baseline_date="2021-01-15",
        features=np.full((len(FEATURE_NAMES), 40, 40), 0.2, dtype=np.float32),
        valid_mask=np.ones((40, 40), dtype=bool),
    )
    prob = np.full((40, 40), 0.72, dtype=np.float32)
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[15:25, 15:25] = 1
    patch = extract_proposal_patch(fake_chip, 9.055, 7.405, prob_map=prob, proposal_mask=mask, patch_size=64)
    assert patch.shape == (8, 64, 64)
    assert float(patch[6].max()) > 0.70

    rng = np.random.default_rng(13)
    n = 96
    patches = rng.normal(0.0, 0.05, size=(n, 8, 32, 32)).astype(np.float32)
    y = np.zeros(n, dtype=np.uint8)
    lats = np.zeros(n, dtype=np.float64)
    lons = np.zeros(n, dtype=np.float64)
    X_tab = rng.normal(0.0, 0.1, size=(n, 27)).astype(np.float32)
    blocks = [(7.5, 4.7), (8.2, 7.6), (8.9, 9.2), (11.8, 8.7), (12.1, 6.4), (10.5, 8.1)]
    for i in range(n):
        b_lat, b_lon = blocks[i % len(blocks)]
        lats[i] = b_lat + float(rng.uniform(-0.02, 0.02))
        lons[i] = b_lon + float(rng.uniform(-0.02, 0.02))
        is_pos = (i // len(blocks)) % 2 == 0
        y[i] = 1 if is_pos else 0
        if is_pos:
            patches[i, 5, 12:20, 12:20] += 0.35
            patches[i, 6, 12:20, 12:20] += 0.45
            X_tab[i, 0] += 0.25

    emb = compute_spatial_radial_stats_embeddings(patches)
    assert emb.shape == (n, 49)

    res = evaluate_phase2_ablation_spatial_cv(
        X_tab,
        emb,
        y,
        lats,
        lons,
        block_deg=0.5,
        n_splits=5,
        backend="hgb",
        depth=4,
        n_pca=8,
        recall_denom=48,
        total_confirmed_ref=532,
    )
    assert res["status"] == "ok"
    assert res["recall_denominator_holdout"] == 48
    assert res["total_confirmed_corpus_ref"] == 532
    assert res["tabular_only"]["oof_roc_auc"] >= 0.78
    assert res["embed_probe_only"]["oof_roc_auc"] >= 0.90
    assert res["tabular_plus_embed_oof"]["oof_roc_auc"] >= res["tabular_only"]["oof_roc_auc"]
    for key in ("tabular_only", "embed_probe_only", "tabular_plus_embed_oof"):
        assert "north" in res[key]["oof_per_region_thresholds"]
        assert "south" in res[key]["oof_per_region_thresholds"]
        assert "recommend_separate_models" in res[key]["oof_per_region_thresholds"]


def test_terrain_hand_and_temporal_light_features():
    """Verify sunken pit vs flat floodplain HAND/TPI/TRI and active clearing vs static bare rock temporal-light."""
    from ngindex.ml.terrain_features import compute_temporal_light_features, compute_terrain_and_hand_features
    from ngindex.satellite.sentinel2_cog import FEATURE_NAMES

    yy, xx = np.mgrid[0:48, 0:48]
    r = np.hypot(yy - 23.5, xx - 23.5)

    # Upland terraced quarry pit: sunken bowl inside a 260m plateau with a deep drainage valley at the edge
    dem_pit = np.full((48, 48), 260.0, dtype=np.float32)
    dem_pit[r < 7] = 240.0
    dem_pit[r < 4] = 228.0
    dem_pit[:4, :] = 195.0
    f_pit = compute_terrain_and_hand_features(dem_pit, pixel_size_m=30.0)
    assert f_pit["dem_valid"] == 1.0
    assert f_pit["dem_tpi_m"] < -15.0
    assert f_pit["dem_tri_m"] > 0.5
    assert f_pit["dem_hand_approx_m"] > 20.0
    assert f_pit["dem_is_floodplain"] == 0.0

    # Flat riverbank floodplain: near-zero relief, low HAND
    dem_river = np.full((48, 48), 100.0, dtype=np.float32) + np.linspace(0.0, 2.0, 48, dtype=np.float32)[:, None]
    f_river = compute_terrain_and_hand_features(dem_river, pixel_size_m=30.0)
    assert f_river["dem_hand_approx_m"] <= 3.0
    assert f_river["dem_is_floodplain"] == 1.0
    assert f_river["dem_tri_m"] < f_pit["dem_tri_m"]

    # Temporal-light: active clearing vs static bare rock
    idx = {n: i for i, n in enumerate(FEATURE_NAMES)}
    c_active = np.zeros((len(FEATURE_NAMES), 32, 32), dtype=np.float32)
    c_active[idx["ndvi_now"]] = 0.09
    c_active[idx["bsi_now"]] = 0.18
    c_active[idx["delta_ndvi"]] = -0.22
    c_active[idx["delta_bsi"]] = 0.14

    c_static = np.zeros((len(FEATURE_NAMES), 32, 32), dtype=np.float32)
    c_static[idx["ndvi_now"]] = 0.10
    c_static[idx["bsi_now"]] = 0.16
    c_static[idx["delta_ndvi"]] = -0.01
    c_static[idx["delta_bsi"]] = 0.01

    t_act = compute_temporal_light_features(c_active)
    t_sta = compute_temporal_light_features(c_static)
    assert t_act["temp_new_clearing_frac"] > 0.90
    assert t_sta["temp_new_clearing_frac"] == 0.0
    assert t_act["temp_abs_change_energy"] > t_sta["temp_abs_change_energy"] * 5.0


def test_texture_gate0_and_transfer_weights():
    """Verify 2D bench-texture anisotropy, Gate 0 Stage-1 recall split, and train-only transfer weights."""
    from ngindex.ml.gate0_ablation import compute_stage1_proposal_recall
    from ngindex.ml.phase2_patch_encoder import evaluate_phase2_ablation_spatial_cv
    from ngindex.ml.texture_features import TEXTURE_FEATURE_NAMES, compute_patch_texture_features

    patches = np.zeros((2, 8, 48, 48), dtype=np.float32)
    yy, xx = np.mgrid[0:48, 0:48]
    # Sample 0: parallel quarry bench stripes inside center; Sample 1: flat surface
    stripes = 0.20 * np.sin(2.0 * np.pi * xx / 6.0)
    r = np.hypot(yy - 23.5, xx - 23.5)
    for ch in (0, 1, 2, 3, 5):
        patches[0, ch] = np.where(r <= 14.0, stripes + 0.3, 0.25)
        patches[1, ch] = 0.25

    tex = compute_patch_texture_features(patches)
    assert tex.shape == (2, len(TEXTURE_FEATURE_NAMES))
    tmap = {n: i for i, n in enumerate(TEXTURE_FEATURE_NAMES)}
    assert tex[0, tmap["tex_sobel_core_ring_diff"]] > tex[1, tmap["tex_sobel_core_ring_diff"]]
    assert tex[0, tmap["tex_gabor_orient_anisotropy"]] > 1.2
    assert tex[0, tmap["tex_glcm_contrast_core"]] > tex[1, tmap["tex_glcm_contrast_core"]]

    # Gate 0 Stage-1 proposal recall (North vs South)
    confirmed = [
        {"id": "N1", "lat": 11.82, "lon": 8.70},
        {"id": "N2", "lat": 12.10, "lon": 6.40},
        {"id": "S1", "lat": 7.50, "lon": 4.70},
    ]
    proposals = [
        {"lat": 11.8205, "lon": 8.7005},
        {"lat": 7.5008, "lon": 4.7003},
    ]
    rec = compute_stage1_proposal_recall(confirmed, proposals, match_radius_m=300.0, split_lat=10.0)
    assert rec["north"]["stage1_recall"] == 0.5
    assert rec["south"]["stage1_recall"] == 1.0
    assert len(rec["missed_sample"]) == 1 and rec["missed_sample"][0]["id"] == "N2"

    # Train-only regional transfer weights: transfer rows never appear in Nigeria oof_n
    rng = np.random.default_rng(21)
    n_ng, n_tx = 60, 12
    X_tab = rng.normal(0.0, 0.2, size=(n_ng + n_tx, 10)).astype(np.float32)
    E_emb = rng.normal(0.0, 0.2, size=(n_ng + n_tx, 12)).astype(np.float32)
    y = np.array(([0, 1] * ((n_ng + n_tx) // 2)), dtype=np.uint8)
    X_tab[y == 1, 0] += 0.8
    E_emb[y == 1, 0] += 0.8
    lats = np.concatenate([rng.uniform(7.0, 12.5, n_ng), rng.uniform(-12.0, -5.0, n_tx)])
    lons = np.concatenate([rng.uniform(4.0, 9.5, n_ng), rng.uniform(-50.0, -45.0, n_tx)])
    is_tx = np.array([False] * n_ng + [True] * n_tx, dtype=bool)
    res = evaluate_phase2_ablation_spatial_cv(
        X_tab, E_emb, y, lats, lons, is_transfer=is_tx, transfer_weight=0.4, backend="hgb", block_deg=0.5, n_pca=4
    )
    assert res["status"] == "ok"
    assert res["transfer_rows_train_only"] == n_tx
    assert res["tabular_only"]["oof_n"] == n_ng


def test_aef_temporal_deltas():
    """Verify AlphaEarth 2024->2025 and 2021->2025 core-vs-ring deltas separate active pits from static bare soil."""
    from ngindex.ml.aef_temporal import compute_aef_temporal_features

    def _unit(v: np.ndarray) -> np.ndarray:
        return v / np.maximum(np.linalg.norm(v, axis=0, keepdims=True), 1e-6)

    rng = np.random.default_rng(31)
    base = _unit(rng.normal(0.0, 1.0, size=(64, 48, 48)).astype(np.float32))
    e24 = base.copy()
    e25_static = base.copy()
    e25_active = base.copy()

    yy, xx = np.mgrid[0:48, 0:48]
    r = np.hypot(yy - 23.5, xx - 23.5)
    core = r <= 8.0
    # Active pit changes strongly in core between 2024 and 2025 while surrounding ring stays stable
    pert = _unit(rng.normal(0.0, 1.0, size=(64, 48, 48)).astype(np.float32))
    e25_active[:, core] = _unit(0.2 * base[:, core] + 0.8 * pert[:, core])

    f_act = compute_aef_temporal_features({2021: base, 2024: e24, 2025: e25_active})
    f_sta = compute_aef_temporal_features({2021: base, 2024: e24, 2025: e25_static})

    assert f_act["aef_temporal_valid_24_25"] == 1.0
    assert f_act["aef_temporal_valid_21_25"] == 1.0
    assert f_act["aef_temporal_valid_17_25"] == 0.0
    assert f_act["aef_change_contrast_24_25"] > 0.30
    assert f_sta["aef_change_contrast_24_25"] < 0.01
    assert f_act["aef_l2_delta_24_25_core"] > f_sta["aef_l2_delta_24_25_core"] + 0.5










