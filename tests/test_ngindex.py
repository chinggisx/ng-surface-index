"""Unit, integration, and anonymization audit tests for ng-surface-index."""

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
from shapely.geometry import Polygon, mapping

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
from ngindex.satellite.sentinel2_cog import FEATURE_NAMES, compute_spectral_temporal_features
from ngindex.spatial.export_targets import render_kml_document

ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN_TERMS = ("sprnt", "chinggisx", "pixel 8", "termux", "ontology", "sufyan", "palantir", "gecd", "speedrunning")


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


def test_mco_normalization_helpers():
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
        "license_match_status": "matched_extraction_lease",
        "matched_license_codes": ["ML-12345"],
        "matched_holders": ["Example Cement PLC"],
        "priority_score": 78.4,
        "geometry": mapping(Polygon([(3.208, 6.896), (3.212, 6.896), (3.212, 6.900), (3.208, 6.900), (3.208, 6.896)])),
    }
    kml_text = render_kml_document([site])
    root = ET.fromstring(kml_text)
    assert root.tag.endswith("kml")
    assert "NG-000001" in kml_text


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
