"""Spatial index store and compact static JSON/GeoJSON shard compiler."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ngindex.config import DOCS_DATA_DIR, SQLITE_PATH, ensure_dirs
from ngindex.spatial.merge_guard import assert_never_shrink, union_features

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS mco_licenses (
    license_id TEXT NOT NULL,
    status TEXT NOT NULL,
    title_code TEXT,
    title_type TEXT,
    raw_title_type TEXT,
    holder TEXT,
    mineral_raw TEXT,
    commodity_tags_json TEXT,
    cu INTEGER,
    area_sqkm REAL,
    states_json TEXT,
    primary_state TEXT,
    lgas_json TEXT,
    primary_lga TEXT,
    effective_date TEXT,
    expiry_date TEXT,
    is_industrial_priority INTEGER,
    source_url TEXT,
    PRIMARY KEY (license_id, status)
);

CREATE TABLE IF NOT EXISTS mining_sites (
    site_id TEXT PRIMARY KEY,
    name TEXT,
    state TEXT,
    lga TEXT,
    centroid_lat REAL,
    centroid_lon REAL,
    area_ha REAL,
    geometry_json TEXT,
    detection_source TEXT,
    verification_tier TEXT,
    confidence REAL,
    activity_score REAL,
    is_active INTEGER,
    expansion_2021_2026_pct REAL,
    has_sump_water INTEGER,
    spectral_mineral_class TEXT,
    inferred_commodities_json TEXT,
    license_match_status TEXT,
    match_confidence REAL,
    match_margin REAL,
    match_basis TEXT,
    candidate_pool_size INTEGER,
    cu_grid_cells_json TEXT,
    cu_count_est INTEGER,
    matched_license_codes_json TEXT,
    matched_holders_json TEXT,
    matched_license_detail_json TEXT,
    priority_score REAL,
    first_observed TEXT,
    last_observed TEXT,
    scene_id TEXT,
    aoi_name TEXT
);

CREATE TABLE IF NOT EXISTS scan_queue (
    lga_id TEXT PRIMARY KEY,
    state_name TEXT,
    lga_name TEXT,
    centroid_lat REAL,
    centroid_lon REAL,
    bbox_json TEXT,
    area_sqkm REAL,
    industrial_lease_count INTEGER,
    total_lease_count INTEGER,
    seed_site_count INTEGER,
    priority_score REAL,
    last_scanned_at TEXT,
    scan_status TEXT DEFAULT 'queued'
);

CREATE TABLE IF NOT EXISTS verification_logs (
    obs_id INTEGER PRIMARY KEY AUTOINCREMENT,
    site_id TEXT NOT NULL,
    observer TEXT,
    method TEXT,
    verified_active INTEGER,
    observed_mineral TEXT,
    notes TEXT,
    created_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_sites_state ON mining_sites(state);
CREATE INDEX IF NOT EXISTS idx_sites_tier ON mining_sites(verification_tier);
CREATE INDEX IF NOT EXISTS idx_sites_match ON mining_sites(license_match_status);
CREATE INDEX IF NOT EXISTS idx_lic_state ON mco_licenses(primary_state);
CREATE INDEX IF NOT EXISTS idx_lic_type ON mco_licenses(title_type);
"""


def _round_coords(obj: Any, ndigits: int = 5) -> Any:
    if isinstance(obj, float):
        return round(obj, ndigits)
    if isinstance(obj, list):
        return [_round_coords(x, ndigits) for x in obj]
    if isinstance(obj, tuple):
        return [_round_coords(x, ndigits) for x in obj]
    return obj


def _compact_geom(geom: dict[str, Any]) -> dict[str, Any]:
    return {"type": geom["type"], "coordinates": _round_coords(geom["coordinates"], 5)}


def connect_db(db_path: Path = SQLITE_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_SQL)
    existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(mining_sites)").fetchall()}
    for col, col_type in (
        ("match_confidence", "REAL"),
        ("match_margin", "REAL"),
        ("match_basis", "TEXT"),
        ("candidate_pool_size", "INTEGER"),
        ("cu_grid_cells_json", "TEXT"),
        ("cu_count_est", "INTEGER"),
    ):
        if col not in existing_cols:
            conn.execute(f"ALTER TABLE mining_sites ADD COLUMN {col} {col_type}")
    conn.commit()
    return conn


def upsert_licenses(conn: sqlite3.Connection, licenses: list[dict[str, Any]]) -> None:
    conn.execute("DELETE FROM mco_licenses")
    conn.executemany(
        """
        INSERT OR REPLACE INTO mco_licenses (
            license_id, status, title_code, title_type, raw_title_type, holder,
            mineral_raw, commodity_tags_json, cu, area_sqkm, states_json, primary_state,
            lgas_json, primary_lga, effective_date, expiry_date, is_industrial_priority, source_url
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                r["license_id"],
                r["status"],
                r["title_code"],
                r["title_type"],
                r["raw_title_type"],
                r["holder"],
                r["mineral_raw"],
                json.dumps(r["commodity_tags"]),
                int(r["cu"]),
                float(r["area_sqkm"]),
                json.dumps(r["states"]),
                r["primary_state"],
                json.dumps(r["lgas"]),
                r["primary_lga"],
                r.get("effective_date"),
                r.get("expiry_date"),
                1 if r.get("is_industrial_priority") else 0,
                r.get("source_url", ""),
            )
            for r in licenses
        ],
    )
    conn.commit()


def upsert_sites(conn: sqlite3.Connection, sites: list[dict[str, Any]]) -> None:
    conn.execute("DELETE FROM mining_sites")
    conn.executemany(
        """
        INSERT OR REPLACE INTO mining_sites (
            site_id, name, state, lga, centroid_lat, centroid_lon, area_ha,
            geometry_json, detection_source, verification_tier, confidence,
            activity_score, is_active, expansion_2021_2026_pct, has_sump_water,
            spectral_mineral_class, inferred_commodities_json,
            license_match_status, match_confidence, match_margin, match_basis,
            candidate_pool_size, cu_grid_cells_json, cu_count_est,
            matched_license_codes_json, matched_holders_json,
            matched_license_detail_json, priority_score,
            first_observed, last_observed, scene_id, aoi_name
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                s["site_id"],
                s["name"],
                s["state"],
                s["lga"],
                float(s["centroid_lat"]),
                float(s["centroid_lon"]),
                float(s["area_ha"]),
                json.dumps(_compact_geom(s["geometry"])),
                s["detection_source"],
                s["verification_tier"],
                float(s["confidence"]),
                float(s["activity_score"]),
                1 if s["is_active"] else 0,
                float(s.get("expansion_2021_2026_pct", 0.0)),
                1 if s.get("has_sump_water") else 0,
                s.get("spectral_mineral_class", "industrial_quarry_pit"),
                json.dumps(s.get("inferred_commodities", [])),
                s["license_match_status"],
                float(s.get("match_confidence", 0.0)),
                float(s.get("match_margin", 0.0)),
                str(s.get("match_basis", "none")),
                int(s.get("candidate_pool_size", 0)),
                json.dumps(s.get("cu_grid_cells", [])),
                int(s.get("cu_count_est", 0)),
                json.dumps(s.get("matched_license_codes", [])),
                json.dumps(s.get("matched_holders", [])),
                json.dumps(s.get("matched_license_details", [])),
                float(s.get("priority_score", 0.0)),
                s.get("first_observed"),
                s.get("last_observed"),
                s.get("scene_id", ""),
                s.get("aoi_name", ""),
            )
            for s in sites
        ],
    )
    conn.commit()


def upsert_scan_queue(conn: sqlite3.Connection, queue_rows: list[dict[str, Any]]) -> None:
    for r in queue_rows:
        conn.execute(
            """
            INSERT INTO scan_queue (
                lga_id, state_name, lga_name, centroid_lat, centroid_lon, bbox_json,
                area_sqkm, industrial_lease_count, total_lease_count, seed_site_count,
                priority_score, last_scanned_at, scan_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(lga_id) DO UPDATE SET
                industrial_lease_count = excluded.industrial_lease_count,
                total_lease_count = excluded.total_lease_count,
                seed_site_count = excluded.seed_site_count,
                priority_score = excluded.priority_score,
                last_scanned_at = COALESCE(excluded.last_scanned_at, scan_queue.last_scanned_at),
                scan_status = CASE
                    WHEN excluded.scan_status = 'scanned' THEN 'scanned'
                    ELSE scan_queue.scan_status
                END
            """,
            (
                r["lga_id"],
                r["state_name"],
                r["lga_name"],
                float(r["centroid_lat"]),
                float(r["centroid_lon"]),
                json.dumps(r["bbox"]),
                float(r["area_sqkm"]),
                int(r["industrial_lease_count"]),
                int(r["total_lease_count"]),
                int(r["seed_site_count"]),
                float(r["priority_score"]),
                r.get("last_scanned_at"),
                r.get("scan_status", "queued"),
            ),
        )
    conn.commit()


def export_static_shards(
    sites: list[dict[str, Any]],
    licenses: list[dict[str, Any]],
    queue_rows: list[dict[str, Any]],
    model_metrics: dict[str, Any] | None = None,
    out_dir: Path = DOCS_DATA_DIR,
) -> dict[str, Any]:
    """Write compact static JSON and GeoJSON shards with 5-decimal coordinate rounding.

    Publishing is a union, never a replacement: sites already in
    ``out_dir/sites.geojson`` (verified / north / internal-visual-audit
    pointers published by hand) are preserved verbatim and incoming
    records are added only when they are not duplicates by id, centroid
    or geometry overlap.  The published total can never shrink; see
    ``ngindex.spatial.merge_guard``.
    """
    ensure_dirs()
    out_dir.mkdir(parents=True, exist_ok=True)

    existing_features: list[dict[str, Any]] = []
    sites_path = out_dir / "sites.geojson"
    if sites_path.exists():
        try:
            existing_features = json.loads(sites_path.read_text(encoding="utf-8")).get("features", [])
        except (ValueError, AttributeError):
            existing_features = []
    existing_stats: dict[str, Any] = {}
    stats_path = out_dir / "stats.json"
    if stats_path.exists():
        try:
            existing_stats = json.loads(stats_path.read_text(encoding="utf-8"))
        except ValueError:
            existing_stats = {}

    # Provenance fields carried by manually published pointers; pass them
    # through instead of stripping them with the property whitelist.
    passthrough = (
        "verified_eye", "component_class", "component_note", "track_basis",
        "north_split", "north_split_seed", "blind_split", "split_seed",
        "holder_witness", "holder_witness_distance_m", "holder_witness_source",
        "holder_witness_strength", "town_nearest", "town_distance_m",
        "town_place_type", "town_source", "belt", "region_tier",
        "candidate_note", "consolidated_id", "eye_audit_2026_12_30", "eye_audit_method",
        "confidence_raw_provenance_constant", "confidence_basis",
        "match_confidence_raw", "match_confidence_basis", "mustafa_confirmed", "landuse_quarry_area_ha",
        "landuse_quarry_overlap",
    )
    incoming_features = []
    for s in sites:
        props = {
            "site_id": s["site_id"],
            "name": s["name"],
            "state": s["state"],
            "lga": s["lga"],
            "centroid_lat": round(float(s["centroid_lat"]), 5),
            "centroid_lon": round(float(s["centroid_lon"]), 5),
            "area_ha": round(float(s["area_ha"]), 2),
            "detection_source": s["detection_source"],
            "verification_tier": s["verification_tier"],
            "mine_track": s.get("mine_track", "industrial"),
            "confidence": s.get("confidence"),
            "activity_score": s["activity_score"],
            "is_active": bool(s["is_active"]),
            "expansion_2021_2026_pct": s.get("expansion_2021_2026_pct", 0.0),
            "has_sump_water": bool(s.get("has_sump_water", False)),
            "spectral_mineral_class": s.get("spectral_mineral_class", "industrial_quarry_pit"),
            "inferred_commodities": s.get("inferred_commodities", []),
            "license_match_status": s["license_match_status"],
            "match_confidence": (round(float(s["match_confidence"]), 3) if s.get("match_confidence") is not None else None),
            "match_margin": round(float(s.get("match_margin", 0.0)), 3),
            "match_basis": s.get("match_basis", "none"),
            "candidate_pool_size": int(s.get("candidate_pool_size", 0)),
            "cu_grid_cells": s.get("cu_grid_cells", []),
            "cu_count_est": int(s.get("cu_count_est", 0)),
            "matched_license_codes": s.get("matched_license_codes", []),
            "matched_holders": s.get("matched_holders", []),
            "matched_license_details": s.get("matched_license_details", []),
            "priority_score": s.get("priority_score", 0.0),
            "first_observed": s.get("first_observed") or "",
            "last_observed": s.get("last_observed") or "",
            "scene_id": s.get("scene_id", ""),
        }
        for key in passthrough:
            if s.get(key) is not None:
                props[key] = s[key]
        incoming_features.append(
            {"type": "Feature", "geometry": _compact_geom(s["geometry"]), "properties": props}
        )

    blocked_ids: set[str] = set()
    audit_path = out_dir / "eye_audit_2026-12-30.json"
    if audit_path.exists():
        try:
            blocked_ids = {r["site_id"] for r in json.loads(audit_path.read_text(encoding="utf-8")).get("removed", [])}
        except (ValueError, AttributeError, KeyError):
            blocked_ids = set()
    features = union_features(existing_features, incoming_features, blocked_ids=blocked_ids)
    assert_never_shrink(len(existing_features), len(features))
    index_rows = [f.get("properties", {}) for f in features]

    sites_path.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}, separators=(",", ":")),
        encoding="utf-8",
    )
    (out_dir / "sites_index.json").write_text(
        json.dumps(index_rows, separators=(",", ":")),
        encoding="utf-8",
    )

    lic_compact = [
        {
            "id": r["license_id"],
            "t": r["title_type"],
            "h": r["holder"],
            "m": r["mineral_raw"],
            "c": r["commodity_tags"],
            "cu": r["cu"],
            "a": r["area_sqkm"],
            "s": r["primary_state"],
            "l": r["primary_lga"],
            "e": r.get("expiry_date") or "",
            "st": r["status"],
            "p": 1 if r.get("is_industrial_priority") else 0,
        }
        for r in licenses
    ]
    # Never blank out the cadastre/queue shards on an empty ingest.
    if licenses or not (out_dir / "licenses_registry.json").exists():
        (out_dir / "licenses_registry.json").write_text(
            json.dumps(lic_compact, separators=(",", ":")),
            encoding="utf-8",
        )
    if queue_rows or not (out_dir / "lga_priority_queue.json").exists():
        (out_dir / "lga_priority_queue.json").write_text(
            json.dumps(queue_rows, separators=(",", ":")),
            encoding="utf-8",
        )

    # Stats describe the merged published map, not just this run's input.
    merged_props = index_rows
    tier_counts: dict[str, int] = {}
    match_counts: dict[str, int] = {}
    state_counts: dict[str, int] = {}
    class_counts: dict[str, int] = {}
    for s in merged_props:
        tier = s.get("verification_tier", "unknown")
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
        match = s.get("license_match_status", "unknown")
        match_counts[match] = match_counts.get(match, 0) + 1
        st = s.get("state") or "Unknown"
        state_counts[st] = state_counts.get(st, 0) + 1
        sc = s.get("spectral_mineral_class", "unknown")
        class_counts[sc] = class_counts.get(sc, 0) + 1

    valid_lic = [r for r in licenses if r["status"] == "valid"]
    lic_by_type: dict[str, int] = {}
    for r in valid_lic:
        lic_by_type[r["title_type"]] = lic_by_type.get(r["title_type"], 0) + 1

    if model_metrics is None and (out_dir / "model_metrics.json").exists():
        model_metrics = json.loads((out_dir / "model_metrics.json").read_text(encoding="utf-8"))

    confirmed = sum(
        1
        for s in merged_props
        if s.get("verification_tier") in {"tier_3_multi_source_active", "tier_4_field_verified"}
    )
    # Preserve custom counters from manual publishes (north blind cohorts,
    # internal-visual-audit splits, ...) instead of wiping them each sweep.
    stats = dict(existing_stats)
    stats.update(
        {
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "total_sites": len(features),
            "confirmed_sites": confirmed,
            "multi_source_confirmed_sites": confirmed,
            "open_seed_sites": tier_counts.get("tier_1_open_satellite_seed", 0),
            "ai_candidate_leads": tier_counts.get("tier_2_ai_detected", 0),
            "active_sites": sum(1 for s in merged_props if s.get("is_active")),
            "total_area_ha": round(sum(float(s.get("area_ha") or 0) for s in merged_props), 2),
            "sites_by_tier": tier_counts,
            "sites_by_track": {
                "industrial": sum(1 for s in merged_props if s.get("mine_track", "industrial") == "industrial"),
                "artisanal": sum(1 for s in merged_props if s.get("mine_track") == "artisanal"),
            },
            "sites_by_match_status": match_counts,
            "sites_by_spectral_class": class_counts,
            "top_states": sorted(state_counts.items(), key=lambda kv: -kv[1])[:12],
            "model_roc_auc": model_metrics.get("roc_auc") if model_metrics else existing_stats.get("model_roc_auc"),
            "model_f1": model_metrics.get("f1") if model_metrics else existing_stats.get("model_f1"),
        }
    )
    if licenses:
        stats.update(
            {
                "total_mco_licenses": len(licenses),
                "valid_mco_licenses": len(valid_lic),
                "industrial_priority_licenses": sum(1 for r in valid_lic if r.get("is_industrial_priority")),
                "revoked_or_expired_licenses": sum(1 for r in licenses if r["status"] != "valid"),
                "licenses_by_type": lic_by_type,
            }
        )
    if queue_rows:
        stats.update(
            {
                "lgas_total": len(queue_rows),
                "lgas_scanned": sum(1 for q in queue_rows if q.get("scan_status") == "scanned"),
            }
        )
    assert_never_shrink(len(existing_features), stats["total_sites"])
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats
