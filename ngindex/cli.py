"""End-to-end automated pipeline CLI for ng-surface-index."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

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


def _load_existing_ai_features() -> list[dict[str, Any]]:
    sites_gj = _load_json(DOCS_DATA_DIR / "sites.geojson", {"features": []})
    out = []
    for f in sites_gj.get("features", []):
        tier = f.get("properties", {}).get("verification_tier", "")
        if tier in {"tier_2_ai_detected", "tier_3_multi_source_active", "tier_4_field_verified"}:
            out.append(f)
    return out


def cmd_ingest(force: bool = False) -> dict[str, Any]:
    mco_res = ingest_mco_licenses(force_download=force)
    seed_res = ingest_spatial_seeds(force_download=force)
    return {"mco": mco_res, "seeds": seed_res}


def cmd_train(max_pos: int = 12, max_neg: int = 6) -> dict[str, Any]:
    seed_gj = _load_json(CACHE_DIR / "nigeria_seed_polygons.geojson", None)
    if not seed_gj:
        ingest_spatial_seeds()
        seed_gj = _load_json(CACHE_DIR / "nigeria_seed_polygons.geojson", {"features": []})
    return train_nigeria_detector(seed_gj["features"], max_pos_chips=max_pos, max_neg_chips=max_neg)


def cmd_run_all(
    force: bool = False,
    max_hotspots: int = 90,
    pixel_size_m: float = 20.0,
) -> dict[str, Any]:
    ensure_dirs()
    logger.info("=== Phase 1: Ingesting Cadastre & Spatial Seeds ===")
    ingest_summary = cmd_ingest(force=force)

    licenses = _load_json(CACHE_DIR / "mco_licenses_normalized.json", [])
    seed_gj = _load_json(CACHE_DIR / "nigeria_seed_polygons.geojson", {"features": []})
    seed_features = seed_gj.get("features", [])

    adm1_path, adm2_path = download_admin_boundaries()
    admin_index = NigeriaAdminIndex(adm1_path, adm2_path)

    logger.info("=== Phase 2: Model Check / Training ===")
    if force or not MODEL_PATH.exists():
        model_metrics = train_nigeria_detector(seed_features, max_pos_chips=12, max_neg_chips=6)
    else:
        model_metrics = _load_json(DOCS_DATA_DIR / "model_metrics.json", None)
        if not model_metrics:
            model_metrics = train_nigeria_detector(seed_features, max_pos_chips=12, max_neg_chips=6)

    bundle = load_detector_bundle(MODEL_PATH)

    # Combine anchor sectors + top priority LGAs from all 774 LGAs up to max_hotspots
    initial_q = build_lga_priority_queue(admin_index=admin_index, licenses=licenses, seed_features=seed_features)
    aois: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    for anc in INDUSTRIAL_HOTSPOT_ANCHORS:
        k = (_norm_key(anc["state"]), _norm_key(anc["lga"]))
        if k not in seen_keys:
            aois.append(dict(anc))
            seen_keys.add(k)
        if len(aois) >= max_hotspots:
            break

    for q in initial_q:
        if len(aois) >= max_hotspots:
            break
        k = (_norm_key(q["state_name"]), _norm_key(q["lga_name"]))
        if k in seen_keys:
            continue
        aois.append(
            {
                "name": f"{q['lga_name']} Sector",
                "state": q["state_name"],
                "lga": q["lga_name"],
                "lat": q["centroid_lat"],
                "lon": q["centroid_lon"],
                "radius_km": 4.5,
            }
        )
        seen_keys.add(k)

    logger.info("=== Phase 3: Parallel Sentinel-2 AI Sweep across %d LGA Sectors ===", len(aois))
    ai_detections, scan_log = scan_aoi_list(
        aois=aois,
        bundle=bundle,
        admin_index=admin_index,
        pixel_size_m=pixel_size_m,
        threshold=float(bundle.get("threshold", 0.58)),
        min_area_ha=1.5,
        max_workers=5,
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
        "=== DONE: %d sites (%d live AI verified), %d valid titles, %d/%d LGAs scanned ===",
        stats["total_sites"],
        stats["live_ai_verified_sites"],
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


def cmd_update_batch(batch_size: int = 15, state_filter: str = "") -> dict[str, Any]:
    """Scheduled continuous updater: refresh cadastre + scan next queued priority LGAs."""
    ensure_dirs()
    ingest_mco_licenses(force_download=True)
    ingest_spatial_seeds(force_download=False)

    licenses = _load_json(CACHE_DIR / "mco_licenses_normalized.json", [])
    seed_features = _load_json(CACHE_DIR / "nigeria_seed_polygons.geojson", {"features": []}).get("features", [])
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
        and (not state_filter or q["state_name"].lower() == state_filter.strip().lower())
    ]
    if not candidates:
        # Cycle oldest-scanned LGAs continuously once all 774 have been swept
        candidates = sorted(
            existing_q_list,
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
            "radius_km": 4.5,
        }
        for q in batch
    ]

    bundle = load_detector_bundle(MODEL_PATH)
    new_dets, scan_log = scan_aoi_list(
        aois=aois,
        bundle=bundle,
        admin_index=admin_index,
        pixel_size_m=20.0,
        threshold=float(bundle.get("threshold", 0.58)),
        min_area_ha=1.5,
        max_workers=5,
    )
    scanned_pairs = {
        (_norm_key(s.get("state", "")), _norm_key(s.get("lga", "")))
        for s in scan_log
        if s.get("status") == "scanned"
    }

    existing_ai = _load_existing_ai_features()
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
    parser = argparse.ArgumentParser(prog="ngindex", description="Automated Sentinel-2 surface extraction pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="Download and normalize cadastre and spatial seeds")
    p_ing.add_argument("--force", action="store_true")

    p_tr = sub.add_parser("train", help="Train Sentinel-2 surface detector")
    p_tr.add_argument("--max-pos", type=int, default=12)
    p_tr.add_argument("--max-neg", type=int, default=6)

    p_all = sub.add_parser("run-all", help="Run ingestion, detection across top priority LGAs, and export")
    p_all.add_argument("--force", action="store_true")
    p_all.add_argument("--max-hotspots", type=int, default=90)
    p_all.add_argument("--pixel-size", type=float, default=20.0)

    p_up = sub.add_parser("update-batch", help="Incremental batch updater for continuous CI sweep")
    p_up.add_argument("--batch-size", type=int, default=15)
    p_up.add_argument("--state", type=str, default="")

    args = parser.parse_args()
    if args.command == "ingest":
        res = cmd_ingest(force=args.force)
    elif args.command == "train":
        res = cmd_train(max_pos=args.max_pos, max_neg=args.max_neg)
    elif args.command == "run-all":
        res = cmd_run_all(force=args.force, max_hotspots=args.max_hotspots, pixel_size_m=args.pixel_size)
    elif args.command == "update-batch":
        res = cmd_update_batch(batch_size=args.batch_size, state_filter=args.state)
    else:
        raise ValueError(args.command)
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
