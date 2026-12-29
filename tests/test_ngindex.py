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
        ROOT / "ngindex/api/server.py",
        ROOT / "ngindex/spatial/export_targets.py",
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
