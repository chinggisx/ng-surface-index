"""Reconcile satellite polygons against cadastre titles (with neighbor-LGA buffer) and rank scan queue."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from shapely import STRtree
from shapely.geometry import mapping, shape

from ngindex.config import INDUSTRIAL_COMMODITIES
from ngindex.ingest.spatial_seeds import NigeriaAdminIndex

CRITICAL_MINERAL_TAGS = frozenset(
    {"rare_earth_critical", "lithium_pegmatite", "tin_columbite", "gold", "lead_zinc"}
)

SPECTRAL_TO_COMMODITY_HINTS: dict[str, set[str]] = {
    "carbonate_or_granite_quarry": {"limestone", "granite", "marble_dolomite", "lithium_pegmatite"},
    "dark_coal_open_cut": {"coal", "lead_zinc"},
    "iron_laterite_cut": {"iron_laterite", "gold", "tin_columbite", "rare_earth_critical"},
    "water_sump_pit": {"tin_columbite", "gold", "rare_earth_critical", "sand_clay", "limestone"},
    "industrial_quarry_pit": {"limestone", "granite", "marble_dolomite", "coal", "iron_laterite", "tin_columbite"},
}


def _norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def build_lga_priority_queue(
    admin_index: NigeriaAdminIndex,
    licenses: list[dict[str, Any]],
    seed_features: list[dict[str, Any]],
    existing_queue: dict[str, dict[str, Any]] | None = None,
    scanned_lgas: set[tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Score all 774 LGAs weighting verified seed mines, rare-earth/critical leases, and industrial leases."""
    ind_counts: dict[str, int] = {}
    crit_counts: dict[str, int] = {}
    tot_counts: dict[str, int] = {}
    seed_counts: dict[str, int] = {}

    for r in licenses:
        if r.get("status") != "valid":
            continue
        matched_ids: set[str] = set()
        states = r.get("states") or ([r["primary_state"]] if r.get("primary_state") else [])
        lgas = r.get("lgas") or ([r["primary_lga"]] if r.get("primary_lga") else [])
        tags = set(r.get("commodity_tags") or [])
        is_crit = bool(r["title_type"] in {"QL", "ML", "SSML"} and (tags & CRITICAL_MINERAL_TAGS))
        for lga_name in lgas:
            for st_name in states or [""]:
                rec = admin_index.match_name(st_name, lga_name)
                if rec and rec["lga_id"] not in matched_ids:
                    matched_ids.add(rec["lga_id"])
                    tot_counts[rec["lga_id"]] = tot_counts.get(rec["lga_id"], 0) + 1
                    if r.get("is_industrial_priority"):
                        ind_counts[rec["lga_id"]] = ind_counts.get(rec["lga_id"], 0) + 1
                    if is_crit:
                        crit_counts[rec["lga_id"]] = crit_counts.get(rec["lga_id"], 0) + 1

    for f in seed_features:
        p = f["properties"]
        rec = admin_index.lookup_lga(float(p["centroid_lat"]), float(p["centroid_lon"]))
        if rec:
            seed_counts[rec["lga_id"]] = seed_counts.get(rec["lga_id"], 0) + 1

    now_iso = datetime.now(timezone.utc).isoformat()
    existing_queue = existing_queue or {}
    scanned_lgas = scanned_lgas or set()
    rows: list[dict[str, Any]] = []

    for rec in admin_index.lgas:
        lid = rec["lga_id"]
        ic = ind_counts.get(lid, 0)
        cc = crit_counts.get(lid, 0)
        tc = tot_counts.get(lid, 0)
        sc = seed_counts.get(lid, 0)
        priority = round(sc * 8.0 + cc * 7.5 + ic * 5.0 + tc * 0.35, 2)

        prev = existing_queue.get(lid, {})
        key_pair = (_norm_key(rec["state_name"]), _norm_key(rec["lga_name"]))
        is_newly_scanned = key_pair in scanned_lgas
        scan_status = "scanned" if is_newly_scanned else prev.get("scan_status", "queued")
        last_scanned = now_iso if is_newly_scanned else prev.get("last_scanned_at")

        rows.append(
            {
                "lga_id": lid,
                "state_name": rec["state_name"],
                "lga_name": rec["lga_name"],
                "centroid_lat": rec["centroid_lat"],
                "centroid_lon": rec["centroid_lon"],
                "bbox": rec["bbox"],
                "area_sqkm": rec["area_sqkm"],
                "industrial_lease_count": ic,
                "total_lease_count": tc,
                "seed_site_count": sc,
                "priority_score": priority,
                "last_scanned_at": last_scanned,
                "scan_status": scan_status,
            }
        )

    rows.sort(key=lambda r: (-r["priority_score"], -r["seed_site_count"], -r["industrial_lease_count"], r["state_name"], r["lga_name"]))
    return rows


def _index_licenses_by_lga(
    licenses: list[dict[str, Any]],
    admin_index: NigeriaAdminIndex,
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    by_lga: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in licenses:
        states = r.get("states") or ([r["primary_state"]] if r.get("primary_state") else [])
        lgas = r.get("lgas") or ([r["primary_lga"]] if r.get("primary_lga") else [])
        keys: set[tuple[str, str]] = set()
        for lga_name in lgas:
            for st_name in states or [""]:
                rec = admin_index.match_name(st_name, lga_name)
                if rec:
                    keys.add((_norm_key(rec["state_name"]), _norm_key(rec["lga_name"])))
                else:
                    keys.add((_norm_key(st_name), _norm_key(lga_name)))
        for k in keys:
            by_lga.setdefault(k, []).append(r)
    return by_lga


def _score_license_match(
    lic: dict[str, Any],
    area_ha: float,
    spectral_class: str,
    neighbor_penalty: float = 0.0,
) -> float:
    score = -neighbor_penalty
    tt = lic["title_type"]
    if lic["status"] == "valid":
        score += {"QL": 4.0, "ML": 4.2, "SSML": 3.4, "EL": 1.0}.get(tt, 0.5)
    else:
        score += {"QL": 1.5, "ML": 1.5, "SSML": 1.0, "EL": 0.3}.get(tt, 0.1)

    hints = SPECTRAL_TO_COMMODITY_HINTS.get(spectral_class, set())
    tags = set(lic.get("commodity_tags") or [])
    if tags & hints:
        score += 3.0
    if tags & CRITICAL_MINERAL_TAGS:
        score += 1.6
    elif tags & INDUSTRIAL_COMMODITIES:
        score += 1.2

    lic_area_ha = float(lic.get("area_sqkm") or 0.0) * 100.0
    if lic_area_ha > 0 and area_ha <= lic_area_ha * 1.5:
        score += 1.0
    return score


def reconcile_spatial_index(
    seed_features: list[dict[str, Any]],
    ai_detections: list[dict[str, Any]],
    licenses: list[dict[str, Any]],
    admin_index: NigeriaAdminIndex,
    existing_ai_features: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Fuse multi-source academic/OSM seeds + verified AI detections with trust-first ranking."""
    from shapely.ops import unary_union
    from ngindex.ingest.spatial_seeds import geodesic_area_ha

    combined_ai: list[dict[str, Any]] = []
    ai_pool = list(ai_detections) + list(existing_ai_features or [])
    if ai_pool:
        kept_geoms = []
        for feat in ai_pool:
            g = shape(feat["geometry"])
            if g.is_empty:
                continue
            dup = False
            for kg in kept_geoms:
                if g.intersects(kg):
                    inter = g.intersection(kg).area
                    if inter > 0.35 * min(g.area, kg.area):
                        dup = True
                        break
            if not dup:
                combined_ai.append(feat)
                kept_geoms.append(g)

    seed_geoms = [shape(f["geometry"]) for f in seed_features]
    seed_tree = STRtree(seed_geoms) if seed_geoms else None
    matched_seed_indices: set[int] = set()

    merged_records: list[dict[str, Any]] = []

    for ai_feat in combined_ai:
        ap = ai_feat["properties"]
        ag = shape(ai_feat["geometry"])
        overlapping_seeds: list[int] = []
        if seed_tree is not None:
            buf_ag = ag.buffer(0.0018)
            for cand in seed_tree.query(buf_ag):
                if buf_ag.intersects(seed_geoms[int(cand)]):
                    overlapping_seeds.append(int(cand))

        if overlapping_seeds:
            primary_idx = max(overlapping_seeds, key=lambda idx: seed_features[idx]["properties"]["area_ha"])
            for idx in overlapping_seeds:
                matched_seed_indices.add(idx)
            sp = seed_features[primary_idx]["properties"]
            # Union expert-delineated mine polygon with live 2026 AI active boundary!
            union_g = unary_union([ag] + [seed_geoms[idx] for idx in overlapping_seeds]).simplify(0.00007, preserve_topology=True)
            if union_g.is_empty:
                union_g = ag
            c = union_g.centroid
            tier = "tier_3_multi_source_active"
            det_source = f"verified_{sp.get('source', 'academic')}+live_ai"
            state = ap.get("state") or sp.get("state") or ""
            lga = ap.get("lga") or sp.get("lga") or ""
            area_ha = geodesic_area_ha(union_g)
            site_label = sp.get("site_label") or ""
            geom_dict = mapping(union_g)
            c_lat, c_lon = round(c.y, 5), round(c.x, 5)
            conf = round(min(0.99, max(float(ap.get("confidence", 0.80)), 0.88)), 3)
        else:
            tier = "tier_2_ai_detected"
            det_source = "sentinel2_aef_ai_new"
            state = ap.get("state") or ""
            lga = ap.get("lga") or ""
            area_ha = float(ap["area_ha"])
            site_label = ""
            geom_dict = mapping(ag)
            c_lat, c_lon = float(ap["centroid_lat"]), float(ap["centroid_lon"])
            conf = float(ap.get("confidence", 0.78))

        merged_records.append(
            {
                "geometry": geom_dict,
                "state": state,
                "lga": lga,
                "site_label": site_label,
                "centroid_lat": c_lat,
                "centroid_lon": c_lon,
                "area_ha": area_ha,
                "detection_source": det_source,
                "verification_tier": tier,
                "confidence": conf,
                "activity_score": float(ap.get("activity_score", 0.72)),
                "is_active": bool(ap.get("is_active", True)),
                "expansion_2021_2026_pct": float(ap.get("expansion_2021_2026_pct", 0.0)),
                "has_sump_water": bool(ap.get("has_sump_water", False)),
                "spectral_mineral_class": ap.get("spectral_mineral_class", "industrial_quarry_pit"),
                "first_observed": ap.get("first_observed", ""),
                "last_observed": ap.get("last_observed", ""),
                "scene_id": ap.get("scene_id", ""),
                "aoi_name": ap.get("aoi_name", ""),
            }
        )

    for idx, sf in enumerate(seed_features):
        if idx in matched_seed_indices:
            continue
        sp = sf["properties"]
        area_ha = float(sp["area_ha"])
        src_cnt = int(sp.get("source_count", 1))
        merged_records.append(
            {
                "geometry": sf["geometry"],
                "state": sp.get("state", ""),
                "lga": sp.get("lga", ""),
                "site_label": sp.get("site_label") or "",
                "centroid_lat": float(sp["centroid_lat"]),
                "centroid_lon": float(sp["centroid_lon"]),
                "area_ha": area_ha,
                "detection_source": sp.get("source", "academic_seed"),
                "verification_tier": "tier_1_open_satellite_seed",
                "confidence": 0.90 if src_cnt >= 2 else 0.84,
                "activity_score": round(min(0.76, 0.48 + 0.015 * min(area_ha, 20.0)), 3),
                "is_active": True,
                "expansion_2021_2026_pct": 0.0,
                "has_sump_water": False,
                "spectral_mineral_class": "industrial_quarry_pit" if area_ha >= 3.0 else "open_seed_site",
                "first_observed": "2020-01-01",
                "last_observed": "2026-01-01" if "osm_2026" in str(sp.get("corroborated_sources", "")) else "2022-07-01",
                "scene_id": "",
                "aoi_name": "",
            }
        )

    lic_by_lga = _index_licenses_by_lga(licenses, admin_index)
    # Build STRtree of ADM2 polygons to check neighboring LGAs for border-straddling pits (~2.2 km / 0.02 deg)
    lga_geoms = [rec["geometry"] for rec in admin_index.lgas]
    lga_tree = STRtree(lga_geoms)

    sites: list[dict[str, Any]] = []
    for rec in merged_records:
        key = (_norm_key(rec["state"]), _norm_key(rec["lga"]))
        local_pairs: list[tuple[dict[str, Any], float]] = [(l, 0.0) for l in lic_by_lga.get(key, [])]

        # Neighbor fallback (~2.2 km buffer) so border-straddling quarries match adjoining LGA extraction leases
        buf_geom = shape(rec["geometry"]).buffer(0.025)
        neighbor_keys: set[tuple[str, str]] = set()
        for lidx in lga_tree.query(buf_geom):
            lrec = admin_index.lgas[int(lidx)]
            if lrec["geometry"].intersects(buf_geom):
                nk = (_norm_key(lrec["state_name"]), _norm_key(lrec["lga_name"]))
                if nk != key:
                    neighbor_keys.add(nk)

        seen_ids = {l["license_id"] for l, _ in local_pairs}
        for nk in neighbor_keys:
            for l in lic_by_lga.get(nk, []):
                if l["license_id"] not in seen_ids and l["status"] == "valid" and l["title_type"] in {"QL", "ML", "SSML"}:
                    local_pairs.append((l, 1.5))
                    seen_ids.add(l["license_id"])

        local_lics = [l for l, _ in local_pairs]
        valid_extraction = [
            l for l in local_lics if l["status"] == "valid" and l["title_type"] in {"QL", "ML", "SSML"}
        ]
        valid_exploration = [l for l in local_lics if l["status"] == "valid" and l["title_type"] == "EL"]
        revoked_or_exp = [l for l in local_lics if l["status"] != "valid"]

        ranked_cands = sorted(
            local_pairs,
            key=lambda pair: _score_license_match(pair[0], rec["area_ha"], rec["spectral_mineral_class"], pair[1]),
            reverse=True,
        )
        top_cands = [pair[0] for pair in ranked_cands[:4]]

        if valid_extraction:
            match_status = "matched_extraction_lease"
        elif valid_exploration:
            match_status = "exploration_only_in_lga"
        elif revoked_or_exp:
            match_status = "revoked_or_expired_match"
        else:
            match_status = "unmatched_off_cadastre"

        inferred_comms: list[str] = []
        for l in top_cands:
            for c in l.get("commodity_tags") or []:
                if c not in inferred_comms and c != "other":
                    inferred_comms.append(c)
        if not inferred_comms:
            inferred_comms = sorted(SPECTRAL_TO_COMMODITY_HINTS.get(rec["spectral_mineral_class"], {"quarry"}))[:2]

        tier_bonus = {
            "tier_4_field_verified": 52.0,
            "tier_3_multi_source_active": 44.0,
            "tier_1_open_satellite_seed": 34.0,
            "tier_2_ai_detected": 16.0,
        }.get(rec["verification_tier"], 10.0)
        crit_bonus = 6.0 if (set(inferred_comms) & CRITICAL_MINERAL_TAGS) else 0.0
        anomaly_bonus = {
            "unmatched_off_cadastre": 10.0,
            "exploration_only_in_lga": 8.0,
            "revoked_or_expired_match": 7.0,
            "matched_extraction_lease": 5.0,
        }.get(match_status, 4.0)
        size_bonus = min(14.0, rec["area_ha"] * 0.35)
        expansion_bonus = min(8.0, rec["expansion_2021_2026_pct"] * 0.20)
        p_score = round(
            max(
                5.0,
                min(
                    100.0,
                    tier_bonus + crit_bonus + anomaly_bonus + 16.0 * rec["activity_score"] + size_bonus + expansion_bonus,
                ),
            ),
            1,
        )

        rec["license_match_status"] = match_status
        rec["matched_license_codes"] = [l["license_id"] for l in top_cands]
        rec["matched_holders"] = list(dict.fromkeys(l["holder"] for l in top_cands if l.get("holder")))[:3]
        rec["matched_license_details"] = [
            {
                "id": l["license_id"],
                "type": l["title_type"],
                "holder": l["holder"],
                "mineral": l["mineral_raw"],
                "status": l["status"],
                "area_sqkm": l["area_sqkm"],
                "expiry": l.get("expiry_date") or "",
            }
            for l in top_cands
        ]
        rec["inferred_commodities"] = inferred_comms[:4]
        rec["priority_score"] = p_score
        sites.append(rec)

    sites.sort(key=lambda s: (-s["priority_score"], -s["area_ha"], s["centroid_lat"], s["centroid_lon"]))
    for i, s in enumerate(sites, start=1):
        s["site_id"] = f"NG-{i:06d}"
        label_cls = s["spectral_mineral_class"].replace("_", " ").title()
        loc = f"{s['lga']}, {s['state']}".strip(", ") or "Nigeria"
        custom_lbl = s.get("site_label", "")
        s["name"] = f"{loc} — {custom_lbl}" if custom_lbl else f"{loc} — {label_cls}"
    return sites
