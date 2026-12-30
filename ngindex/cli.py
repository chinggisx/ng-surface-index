"""End-to-end automated pipeline CLI for ng-surface-index."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from shapely.geometry import shape

from ngindex.config import (
    CACHE_DIR,
    DOCS_DATA_DIR,
    INDUSTRIAL_HOTSPOT_ANCHORS,
    MODEL_PATH,
    SQLITE_PATH,
    ensure_dirs,
)
from ngindex.ingest.mco_licenses import ingest_mco_licenses
from ngindex.ingest.spatial_seeds import NigeriaAdminIndex, download_admin_boundaries, ingest_spatial_seeds
from ngindex.ml.detector import load_detector_bundle, scan_aoi_list, train_nigeria_detector
from ngindex.spatial.db import connect_db, export_static_shards, upsert_licenses, upsert_scan_queue, upsert_sites
from ngindex.spatial.export_targets import export_priority_targets
from ngindex.spatial.matcher import _norm_key, build_lga_priority_queue, reconcile_spatial_index

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ngindex.cli")


def _load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _load_existing_features() -> list[dict[str, Any]]:
    """Every published site, all tiers.

    Filtering to tier_2/3/4 here (the old behaviour) dropped tier_1 seeds
    and, combined with reconcile renumbering/rewriting and a wholesale
    export, let the 30-minute sweep overwrite manually published
    verified/north/internal-visual-audit pointers (361 -> 352 on
    2026-12-30).  ``export_static_shards`` now unions against the
    published file and refuses to shrink the total; loading all tiers
    keeps the reconcile pool consistent with what is live.
    """
    sites_gj = _load_json(DOCS_DATA_DIR / "sites.geojson", {"features": []})
    return list(sites_gj.get("features", []))


# Backwards-compatible alias.
_load_existing_ai_features = _load_existing_features


def _build_mineral_belt_aois(
    seed_features: list[dict[str, Any]],
    priority_queue: list[dict[str, Any]],
    max_hotspots: int = 85,
) -> list[dict[str, Any]]:
    """Target verified mineral belts and multi-source seed clusters first (never dense urban town halls)."""
    aois: list[dict[str, Any]] = []

    def _too_close(lat: float, lon: float, min_deg: float = 0.055) -> bool:
        return any(abs(lat - a["lat"]) < min_deg and abs(lon - a["lon"]) < min_deg for a in aois)

    # 1. Verified major industrial & critical/rare-earth mineral belts
    for anc in INDUSTRIAL_HOTSPOT_ANCHORS:
        if len(aois) >= max_hotspots:
            break
        if not _too_close(anc["lat"], anc["lon"]):
            aois.append(dict(anc))

    # 2. All confirmed Nigerian academic + 2026 OSM seed complexes (sorted largest first)
    ranked_seeds = sorted(seed_features, key=lambda f: f["properties"]["area_ha"], reverse=True)
    for sf in ranked_seeds:
        if len(aois) >= max_hotspots:
            break
        sp = sf["properties"]
        lat = float(sp["centroid_lat"])
        lon = float(sp["centroid_lon"])
        if _too_close(lat, lon):
            continue
        aois.append(
            {
                "name": f"{sp.get('lga') or 'Mineral'} Belt ({sp.get('source', 'seed')})",
                "state": sp.get("state", ""),
                "lga": sp.get("lga", ""),
                "lat": lat,
                "lon": lon,
                "radius_km": 3.5,
            }
        )

    # 3. Remaining high-priority extractive LGAs (excluding tiny dense urban inner-city wards <65 sq.km)
    for q in priority_queue:
        if len(aois) >= max_hotspots:
            break
        if float(q.get("area_sqkm", 0.0)) < 65.0:
            continue
        lat, lon = float(q["centroid_lat"]), float(q["centroid_lon"])
        if _too_close(lat, lon, min_deg=0.08):
            continue
        aois.append(
            {
                "name": f"{q['lga_name']} Extractive Sector",
                "state": q["state_name"],
                "lga": q["lga_name"],
                "lat": lat,
                "lon": lon,
                "radius_km": 3.5,
            }
        )
    return aois


def cmd_ingest(force: bool = False) -> dict[str, Any]:
    mco_res = ingest_mco_licenses(force_download=force)
    seed_res = ingest_spatial_seeds(force_download=force)
    return {"mco": mco_res, "seeds": seed_res}


def cmd_train(
    max_pos: int = 15,
    max_neg: int = 18,
    max_label_pos: int = 24,
    max_label_neg: int = 36,
    max_site_eval: int = 60,
    refresh_seeds: bool = False,
) -> dict[str, Any]:
    seed_gj = _load_json(CACHE_DIR / "nigeria_seed_polygons.geojson", None)
    if not seed_gj:
        if refresh_seeds:
            ingest_spatial_seeds()
            seed_gj = _load_json(CACHE_DIR / "nigeria_seed_polygons.geojson", {"features": []})
        else:
            # Offline fallback: reuse tracked seed/confirmed polygons from docs/data/sites.geojson (no external seed downloads)
            local_sites = _load_json(DOCS_DATA_DIR / "sites.geojson", {"features": []})
            seed_feats = [
                f
                for f in local_sites.get("features", [])
                if f.get("properties", {}).get("verification_tier")
                in {"tier_1_open_satellite_seed", "tier_3_multi_source_active", "tier_4_field_verified"}
            ]
            logger.info("Using %d local tracked seed polygons from docs/data/sites.geojson (no external seed download)", len(seed_feats))
            seed_gj = {"features": seed_feats}
    return train_nigeria_detector(
        seed_gj["features"],
        max_pos_chips=max_pos,
        max_neg_chips=max_neg,
        max_label_pos_chips=max_label_pos,
        max_label_neg_chips=max_label_neg,
        max_site_eval_per_split=max_site_eval,
    )


def cmd_run_all(
    force: bool = False,
    max_hotspots: int = 85,
    pixel_size_m: float = 20.0,
) -> dict[str, Any]:
    ensure_dirs()
    logger.info("=== Phase 1: Ingesting Cadastre & Multi-Source Academic/OSM Seeds ===")
    ingest_summary = cmd_ingest(force=False)

    licenses = _load_json(CACHE_DIR / "mco_licenses_normalized.json", [])
    seed_gj = _load_json(CACHE_DIR / "nigeria_seed_polygons.geojson", {"features": []})
    seed_features = seed_gj.get("features", [])
    seed_geoms = [shape(f["geometry"]) for f in seed_features]

    adm1_path, adm2_path = download_admin_boundaries()
    admin_index = NigeriaAdminIndex(adm1_path, adm2_path)

    logger.info("=== Phase 2: Training / Loading 80-Feature Foundation-Embedding Detector ===")
    need_retrain = force or not MODEL_PATH.exists()
    if not need_retrain:
        existing_bundle = load_detector_bundle(MODEL_PATH)
        if len(existing_bundle.get("feature_names", ())) < 80:
            need_retrain = True
    if need_retrain:
        model_metrics = train_nigeria_detector(seed_features, max_pos_chips=15, max_neg_chips=18, max_ghana_chips=5)
    else:
        model_metrics = _load_json(DOCS_DATA_DIR / "model_metrics.json", {})

    bundle = load_detector_bundle(MODEL_PATH)
    initial_q = build_lga_priority_queue(admin_index=admin_index, licenses=licenses, seed_features=seed_features)
    aois = _build_mineral_belt_aois(seed_features, initial_q, max_hotspots=max_hotspots)

    logger.info("=== Phase 3: Parallel Foundation-Embedding + Sentinel-2 Sweep across %d Mineral Sectors ===", len(aois))
    ai_detections, scan_log = scan_aoi_list(
        aois=aois,
        bundle=bundle,
        admin_index=admin_index,
        seed_geoms_wgs84=seed_geoms,
        pixel_size_m=pixel_size_m,
        threshold=float(bundle.get("threshold", 0.72)),
        min_area_ha=2.0,
        max_workers=4,
    )
    scanned_pairs = {
        (_norm_key(s.get("state", "")), _norm_key(s.get("lga", "")))
        for s in scan_log
        if s.get("status") == "scanned"
    }
    (DOCS_DATA_DIR / "last_scan_log.json").write_text(json.dumps(scan_log, indent=2), encoding="utf-8")

    logger.info("=== Phase 4: Reconciling Spatial Index & Exporting Shards ===")
    sites = reconcile_spatial_index(
        seed_features=seed_features,
        ai_detections=ai_detections,
        licenses=licenses,
        admin_index=admin_index,
    )
    queue_rows = build_lga_priority_queue(
        admin_index=admin_index,
        licenses=licenses,
        seed_features=seed_features,
        scanned_lgas=scanned_pairs,
    )

    conn = connect_db(SQLITE_PATH)
    try:
        upsert_licenses(conn, licenses)
        upsert_sites(conn, sites)
        upsert_scan_queue(conn, queue_rows)
    finally:
        conn.close()

    stats = export_static_shards(sites, licenses, queue_rows, model_metrics=model_metrics)
    export_info = export_priority_targets(sites, top_n=100)

    logger.info(
        "=== DONE: %d sites (%d confirmed, %d unverified AI leads), %d valid titles, %d/%d LGAs scanned ===",
        stats["total_sites"],
        stats["confirmed_sites"],
        stats["ai_candidate_leads"],
        stats["valid_mco_licenses"],
        stats["lgas_scanned"],
        stats["lgas_total"],
    )
    return {
        "ingest": ingest_summary,
        "model_metrics": model_metrics,
        "scan_aois_attempted": len(aois),
        "raw_ai_detections": len(ai_detections),
        "stats": stats,
        "export": export_info,
    }


def cmd_update_batch(batch_size: int = 12, state_filter: str = "") -> dict[str, Any]:
    """Scheduled continuous updater: refresh cadastre + scan next queued mineral-belt LGAs."""
    ensure_dirs()
    ingest_mco_licenses(force_download=True)
    ingest_spatial_seeds(force_download=False)

    licenses = _load_json(CACHE_DIR / "mco_licenses_normalized.json", [])
    seed_features = _load_json(CACHE_DIR / "nigeria_seed_polygons.geojson", {"features": []}).get("features", [])
    seed_geoms = [shape(f["geometry"]) for f in seed_features]
    adm1_path, adm2_path = download_admin_boundaries()
    admin_index = NigeriaAdminIndex(adm1_path, adm2_path)

    existing_q_list = _load_json(DOCS_DATA_DIR / "lga_priority_queue.json", [])
    existing_q = {q["lga_id"]: q for q in existing_q_list}
    if not existing_q:
        existing_q_list = build_lga_priority_queue(admin_index, licenses, seed_features)
        existing_q = {q["lga_id"]: q for q in existing_q_list}

    candidates = [
        q
        for q in existing_q_list
        if q.get("scan_status") != "scanned"
        and float(q.get("area_sqkm", 100.0)) >= 55.0
        and (not state_filter or q["state_name"].lower() == state_filter.strip().lower())
    ]
    if not candidates:
        candidates = sorted(
            [q for q in existing_q_list if float(q.get("area_sqkm", 100.0)) >= 55.0],
            key=lambda q: (q.get("last_scanned_at") or "", -q.get("priority_score", 0.0)),
        )
    batch = candidates[:batch_size]

    aois = [
        {
            "name": f"{q['lga_name']} Sector",
            "state": q["state_name"],
            "lga": q["lga_name"],
            "lat": q["centroid_lat"],
            "lon": q["centroid_lon"],
            "radius_km": 3.5,
        }
        for q in batch
    ]

    bundle = load_detector_bundle(MODEL_PATH)
    new_dets, scan_log = scan_aoi_list(
        aois=aois,
        bundle=bundle,
        admin_index=admin_index,
        seed_geoms_wgs84=seed_geoms,
        pixel_size_m=20.0,
        threshold=float(bundle.get("threshold", 0.72)),
        min_area_ha=2.0,
        max_workers=4,
    )
    scanned_pairs = {
        (_norm_key(s.get("state", "")), _norm_key(s.get("lga", "")))
        for s in scan_log
        if s.get("status") == "scanned"
    }

    existing_ai = _load_existing_features()
    sites = reconcile_spatial_index(
        seed_features=seed_features,
        ai_detections=new_dets,
        licenses=licenses,
        admin_index=admin_index,
        existing_ai_features=existing_ai,
    )
    queue_rows = build_lga_priority_queue(
        admin_index=admin_index,
        licenses=licenses,
        seed_features=seed_features,
        existing_queue=existing_q,
        scanned_lgas=scanned_pairs,
    )

    stats = export_static_shards(sites, licenses, queue_rows)
    export_priority_targets(sites, top_n=100)
    prev_log = _load_json(DOCS_DATA_DIR / "last_scan_log.json", [])
    merged_log = (scan_log + prev_log)[:120]
    (DOCS_DATA_DIR / "last_scan_log.json").write_text(json.dumps(merged_log, indent=2), encoding="utf-8")
    return {"batch_scanned": len(scanned_pairs), "new_detections": len(new_dets), "stats": stats}


def main() -> None:
    parser = argparse.ArgumentParser(prog="ngindex", description="Automated Sentinel-2 + Earth-Embedding surface extraction pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="Download and normalize cadastre and multi-source academic/OSM seeds")
    p_ing.add_argument("--force", action="store_true")

    p_tr = sub.add_parser("train", help="Train 80-feature Foundation-Embedding + Sentinel-2 detector + Stage-2 verifier")
    p_tr.add_argument("--max-pos", type=int, default=15)
    p_tr.add_argument("--max-neg", type=int, default=18)
    p_tr.add_argument("--max-label-pos", type=int, default=45)
    p_tr.add_argument("--max-label-neg", type=int, default=60)
    p_tr.add_argument("--max-site-eval", type=int, default=90)
    p_tr.add_argument("--workers", type=int, default=5, help="Parallel COG chip fetch workers")
    p_tr.add_argument("--neg-spacing-deg", type=float, default=0.025, help="Min degree spacing between train hard-negative chips")
    p_tr.add_argument("--refresh-seeds", action="store_true", help="Re-download external academic/OSM seed archives if cache missing")

    p_all = sub.add_parser("run-all", help="Run ingestion, training, mineral-belt sweep, and export")
    p_all.add_argument("--force", action="store_true")
    p_all.add_argument("--max-hotspots", type=int, default=85)
    p_all.add_argument("--pixel-size", type=float, default=20.0)

    p_up = sub.add_parser("update-batch", help="Incremental batch updater for continuous CI sweep")
    p_up.add_argument("--batch-size", type=int, default=12)
    p_up.add_argument("--state", type=str, default="")

    args = parser.parse_args()
    if args.command == "ingest":
        res = cmd_ingest(force=args.force)
    elif args.command == "train":
        import os as _os

        _os.environ["NGINDEX_FETCH_WORKERS"] = str(max(1, args.workers))
        _os.environ["NGINDEX_NEG_SPACING_DEG"] = str(max(0.0, args.neg_spacing_deg))
        res = cmd_train(
            max_pos=args.max_pos,
            max_neg=args.max_neg,
            max_label_pos=args.max_label_pos,
            max_label_neg=args.max_label_neg,
            max_site_eval=args.max_site_eval,
            refresh_seeds=args.refresh_seeds,
        )
    elif args.command == "run-all":
        res = cmd_run_all(force=args.force, max_hotspots=args.max_hotspots, pixel_size_m=args.pixel_size)
    elif args.command == "update-batch":
        res = cmd_update_batch(batch_size=args.batch_size, state_filter=args.state)
    else:
        raise ValueError(args.command)
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
