"""Matcher v2: Honest candidate-title ranking, holder-evidence fusion, CU-grid indexing, and LGA queue."""

from __future__ import annotations

import csv
import difflib
import json
import math
import re
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from shapely import STRtree
from shapely.geometry import mapping, shape

from ngindex.config import DATA_DIR, INDUSTRIAL_COMMODITIES
from ngindex.ingest.spatial_seeds import NigeriaAdminIndex

CRITICAL_MINERAL_TAGS = frozenset(
    {"rare_earth_critical", "lithium_pegmatite", "tin_columbite", "gold", "lead_zinc"}
)

SPECTRAL_TO_COMMODITY_HINTS: dict[str, set[str]] = {
    "carbonate_or_granite_quarry": {"limestone", "granite", "marble_dolomite", "lithium_pegmatite"},
    "dark_coal_open_cut": {"coal", "lead_zinc"},
    "iron_laterite_cut": {"iron_laterite", "gold", "tin_columbite", "rare_earth_critical", "sand_clay"},
    "water_sump_pit": {"tin_columbite", "gold", "rare_earth_critical", "sand_clay", "limestone"},
    "industrial_quarry_pit": {"limestone", "granite", "marble_dolomite", "coal", "iron_laterite", "tin_columbite"},
}

# Explicit commodity incompatibilities (penalized when pit spectral/resource signature contradicts title)
SPECTRAL_MISMATCH_COMMODITIES: dict[str, set[str]] = {
    "dark_coal_open_cut": {"granite", "marble_dolomite", "sand_clay"},
    "carbonate_or_granite_quarry": {"coal"},
}

HOLDER_STOPWORDS = frozenset(
    {
        "ltd",
        "limited",
        "plc",
        "nig",
        "nigeria",
        "nigerian",
        "company",
        "co",
        "corp",
        "corporation",
        "mining",
        "minerals",
        "mineral",
        "quarry",
        "quarries",
        "resources",
        "resource",
        "ventures",
        "enterprises",
        "enterprise",
        "industries",
        "industry",
        "global",
        "international",
        "integrated",
        "construction",
        "engineering",
        "services",
        "group",
        "holdings",
        "investment",
        "investments",
        "multi",
        "purpose",
        "cooperative",
        "society",
        "and",
        "the",
        "of",
        "for",
    }
)

# Nigerian MCO Cadastre Unit (CU) grid is 15 arc-seconds x 15 arc-seconds (~20 ha / 0.21 km^2)
CU_CELL_DEG = 15.0 / 3600.0


def _norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def _distinctive_tokens(text: str) -> set[str]:
    raw = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {t for t in raw if len(t) >= 3 and t not in HOLDER_STOPWORDS}


def snap_geom_to_cu_grid(geom: Any) -> list[str]:
    """Snap a WGS84 pit polygon to Nigeria's 15\"x15\" (~20 ha) MCO Cadastre Unit grid cell IDs."""
    if geom is None or geom.is_empty:
        return []
    minx, miny, maxx, maxy = geom.bounds
    c0 = int(math.floor(minx / CU_CELL_DEG))
    c1 = int(math.floor(maxx / CU_CELL_DEG))
    r0 = int(math.floor(miny / CU_CELL_DEG))
    r1 = int(math.floor(maxy / CU_CELL_DEG))
    # Cap enumeration for safety on extreme geometries
    if (c1 - c0 + 1) * (r1 - r0 + 1) > 256:
        c = geom.centroid
        return [f"CU-{int(math.floor(c.x / CU_CELL_DEG))}_{int(math.floor(c.y / CU_CELL_DEG))}"]
    cells: list[str] = []
    for ci in range(c0, c1 + 1):
        for ri in range(r0, r1 + 1):
            cells.append(f"CU-{ci}_{ri}")
    return cells


def load_holder_evidence(labels_dir: Path | None = None) -> list[dict[str, Any]]:
    """Load optional external holder-evidence overrides from data/labels/holder_evidence.{json,csv}."""
    base = labels_dir or (DATA_DIR / "labels")
    if not base.exists():
        return []
    records: list[dict[str, Any]] = []
    for jp in sorted(base.glob("*holder_evidence*.json")):
        try:
            payload = json.loads(jp.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                records.extend(r for r in payload if isinstance(r, dict))
        except Exception:
            pass
    for cp in sorted(base.glob("*holder_evidence*.csv")):
        try:
            with cp.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    if row.get("holder") or row.get("operator") or row.get("license_id"):
                        records.append(dict(row))
        except Exception:
            pass
    return records


def _find_holder_evidence_for_site(
    site_label: str,
    lat: float,
    lon: float,
    external_evidence: list[dict[str, Any]],
) -> tuple[str, str]:
    """Return (evidence_holder_text, explicit_license_id) combining OSM label + optional holder-evidence table."""
    parts: list[str] = []
    if site_label:
        parts.append(site_label)
    explicit_lic = ""
    for ev in external_evidence:
        try:
            ev_lat = float(ev.get("lat") or ev.get("centroid_lat") or 0.0)
            ev_lon = float(ev.get("lon") or ev.get("centroid_lon") or 0.0)
        except (TypeError, ValueError):
            continue
        if abs(lat - ev_lat) <= 0.015 and abs(lon - ev_lon) <= 0.015:
            if ev.get("holder"):
                parts.append(str(ev["holder"]))
            if ev.get("operator"):
                parts.append(str(ev["operator"]))
            if ev.get("license_id"):
                explicit_lic = str(ev["license_id"]).strip().upper()
    return " ".join(parts).strip(), explicit_lic


def score_holder_evidence(evidence_text: str, explicit_lic: str, lic: dict[str, Any]) -> float:
    """Compute holder-name evidence score (strongest matcher v2 signal, 0.0 to 12.0)."""
    if explicit_lic and str(lic.get("license_id", "")).strip().upper() == explicit_lic:
        return 12.0
    if not evidence_text:
        return 0.0
    ev_tokens = _distinctive_tokens(evidence_text)
    h_tokens = _distinctive_tokens(lic.get("holder", ""))
    if not ev_tokens or not h_tokens:
        return 0.0

    overlap = ev_tokens & h_tokens
    if overlap:
        # Distinctive brand/operator overlap (e.g. Dangote, Lafarge, Ashaka, BUA, Julius, Berger, Setraco)
        frac = len(overlap) / max(1, min(len(ev_tokens), len(h_tokens)))
        return round(min(12.0, 7.5 + 4.5 * frac), 3)

    # Fuzzy fallback for spelling variations (e.g., Ashakacem vs Ashaka Cement)
    ev_norm = _norm_key(" ".join(sorted(ev_tokens)))
    h_norm = _norm_key(" ".join(sorted(h_tokens)))
    if len(ev_norm) >= 4 and len(h_norm) >= 4:
        if ev_norm in h_norm or h_norm in ev_norm:
            return 8.5
        sim = difflib.SequenceMatcher(None, ev_norm, h_norm).ratio()
        if sim >= 0.78:
            return round(10.0 * sim, 3)
    return 0.0


def score_license_candidate(
    lic: dict[str, Any],
    area_ha: float,
    spectral_class: str,
    neighbor_penalty: float = 0.0,
    holder_evidence_text: str = "",
    explicit_license_id: str = "",
    resource_tag: str = "",
    today: date | None = None,
) -> tuple[float, dict[str, float]]:
    """Score a candidate cadastre title with transparent factor breakdown (Matcher v2)."""
    today = today or datetime.now(timezone.utc).date()

    # 1. Holder-name evidence (strongest signal)
    s_holder = score_holder_evidence(holder_evidence_text, explicit_license_id, lic)

    # 2. Title type + status + expiry dynamics
    tt = lic["title_type"]
    status = lic.get("status", "valid")
    if status == "valid":
        s_status = {"ML": 4.2, "QL": 4.0, "SSML": 3.4, "EL": 0.8}.get(tt, 0.5)
    else:
        s_status = {"ML": -0.8, "QL": -0.8, "SSML": -1.2, "EL": -2.0}.get(tt, -1.8)

    s_expiry = 0.0
    exp_str = str(lic.get("expiry_date") or "").strip()[:10]
    if len(exp_str) == 10:
        try:
            exp_dt = date.fromisoformat(exp_str)
            days_left = (exp_dt - today).days
            if days_left < 0:
                s_expiry = -1.6 if status == "valid" else -0.5
            elif days_left >= 730:
                s_expiry = 0.6
            elif days_left >= 180:
                s_expiry = 0.3
            else:
                s_expiry = -0.2
        except ValueError:
            pass

    # 3. Commodity specificity & mismatch penalties
    tags = {t for t in (lic.get("commodity_tags") or []) if t and t != "other"}
    hints = SPECTRAL_TO_COMMODITY_HINTS.get(spectral_class, set())
    mismatches = SPECTRAL_MISMATCH_COMMODITIES.get(spectral_class, set())
    s_comm = 0.0
    if resource_tag:
        rt_norm = _norm_key(resource_tag)
        min_norm = _norm_key(lic.get("mineral_raw", ""))
        if rt_norm and (rt_norm in min_norm or any(rt_norm in _norm_key(t) for t in tags)):
            s_comm += 4.5
        elif rt_norm and min_norm:
            s_comm -= 2.2
    if tags & hints:
        # Specificity weighting: single-mineral title beats generic 10-mineral grab-bag title
        specificity = 1.0 / math.sqrt(max(1, len(tags)))
        s_comm += 2.8 * specificity + 0.8
    elif tags and mismatches and tags.issubset(mismatches):
        s_comm -= 3.0
    if tags & CRITICAL_MINERAL_TAGS:
        s_comm += 0.9
    elif tags & INDUSTRIAL_COMMODITIES:
        s_comm += 0.5

    # 4. Area-ratio scoring (pit footprint vs licensed lease area)
    lic_area_ha = float(lic.get("area_sqkm") or 0.0) * 100.0
    s_area = 0.0
    if lic_area_ha > 0 and area_ha > 0:
        ratio = area_ha / lic_area_ha
        if 0.03 <= ratio <= 1.25:
            # Peak around realistic 10%-65% pit-to-lease utilization
            dist = abs(math.log10(max(ratio, 0.01) / 0.25))
            s_area = max(0.4, 2.2 - 1.1 * dist)
        elif ratio < 0.03:
            s_area = 0.1  # Huge lease / EL relative to small pit
        elif ratio <= 2.2:
            s_area = -0.6
        else:
            s_area = -2.0  # Pit far exceeds licensed lease boundary

    s_neighbor = -float(neighbor_penalty)
    total = round(s_holder + s_status + s_expiry + s_comm + s_area + s_neighbor, 3)
    breakdown = {
        "holder": round(s_holder, 2),
        "status": round(s_status, 2),
        "expiry": round(s_expiry, 2),
        "commodity": round(s_comm, 2),
        "area": round(s_area, 2),
        "neighbor": round(s_neighbor, 2),
    }
    return total, breakdown


def compute_match_confidence(
    ranked_scored: list[tuple[dict[str, Any], float, dict[str, float], float]],
    pool_size: int,
    has_geometry_match: bool = False,
) -> tuple[float, float, str]:
    """Compute calibrated match_confidence (0..1), top-2 uniqueness margin, and match_basis."""
    if has_geometry_match:
        return 0.98, 10.0, "geometry_intersection"
    if not ranked_scored:
        return 0.0, 0.0, "none"

    top_lic, top_score, top_bd, _ = ranked_scored[0]
    second_score = ranked_scored[1][1] if len(ranked_scored) >= 2 else (top_score - 4.0)
    margin = round(max(0.0, top_score - second_score), 3)
    has_holder_ev = top_bd.get("holder", 0.0) >= 6.0

    # Smooth logistic-like scaling of margin + pool dilution
    margin_sig = 1.0 / (1.0 + math.exp(-0.55 * (margin - 1.5)))
    pool_factor = 1.0 / math.sqrt(max(1, pool_size))

    if has_holder_ev:
        # Holder-name corroborated inside same/adjacent LGA (still <0.90 without title geometry!)
        conf = 0.58 + 0.24 * margin_sig + 0.06 * pool_factor
        return round(min(0.88, conf), 3), margin, "holder_evidence+lga"

    # Pure LGA attribute ranking — explicitly capped <= 0.62 so guesses never masquerade as confirmed titles
    conf = 0.16 + 0.28 * margin_sig + 0.18 * pool_factor
    if top_lic.get("status") != "valid":
        conf *= 0.85
    return round(min(0.62, max(0.08, conf)), 3), margin, "lga_attribute_rank"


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


def reconcile_spatial_index(
    seed_features: list[dict[str, Any]],
    ai_detections: list[dict[str, Any]],
    licenses: list[dict[str, Any]],
    admin_index: NigeriaAdminIndex,
    existing_ai_features: list[dict[str, Any]] | None = None,
    title_geometries: dict[str, Any] | None = None,
    holder_evidence: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Fuse multi-source seeds + AI leads and rank candidate cadastre titles (Matcher v2)."""
    from shapely.ops import unary_union
    from ngindex.ingest.spatial_seeds import geodesic_area_ha

    external_evidence = holder_evidence if holder_evidence is not None else load_holder_evidence()
    lic_by_id = {r["license_id"]: r for r in licenses}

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
            buf_ag = ag.buffer(0.0030)
            for cand in seed_tree.query(buf_ag):
                if buf_ag.intersects(seed_geoms[int(cand)]):
                    overlapping_seeds.append(int(cand))

        if overlapping_seeds:
            primary_idx = max(overlapping_seeds, key=lambda idx: seed_features[idx]["properties"]["area_ha"])
            for idx in overlapping_seeds:
                matched_seed_indices.add(idx)
            sp = seed_features[primary_idx]["properties"]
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
            resource_tag = sp.get("resource_tag") or ""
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
            resource_tag = ""
            geom_dict = mapping(ag)
            c_lat, c_lon = float(ap["centroid_lat"]), float(ap["centroid_lon"])
            conf = float(ap.get("confidence", 0.78))

        merged_records.append(
            {
                "geometry": geom_dict,
                "state": state,
                "lga": lga,
                "site_label": site_label,
                "resource_tag": resource_tag,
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
                "resource_tag": sp.get("resource_tag") or "",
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
    lga_geoms = [rec["geometry"] for rec in admin_index.lgas]
    lga_tree = STRtree(lga_geoms)

    # Optional geometry-verified title spatial index (reserved for future official title polygons / CU-grid polygons)
    geom_lic_ids: list[str] = []
    geom_lic_shapes: list[Any] = []
    if title_geometries:
        for lid, tgeom in title_geometries.items():
            g = shape(tgeom) if isinstance(tgeom, dict) else tgeom
            if g is not None and not g.is_empty:
                geom_lic_ids.append(lid)
                geom_lic_shapes.append(g)
    title_geom_tree = STRtree(geom_lic_shapes) if geom_lic_shapes else None

    sites: list[dict[str, Any]] = []
    for rec in merged_records:
        site_geom = shape(rec["geometry"])
        cu_cells = snap_geom_to_cu_grid(site_geom)

        # Check geometry-verified title intersections first (promotes to title_confirmed ONLY when geometry exists!)
        geom_matched_lics: list[dict[str, Any]] = []
        if title_geom_tree is not None:
            for tidx in title_geom_tree.query(site_geom):
                if site_geom.intersects(geom_lic_shapes[int(tidx)]):
                    lid = geom_lic_ids[int(tidx)]
                    if lid in lic_by_id:
                        geom_matched_lics.append(lic_by_id[lid])

        key = (_norm_key(rec["state"]), _norm_key(rec["lga"]))
        local_pairs: list[tuple[dict[str, Any], float]] = [(l, 0.0) for l in lic_by_lga.get(key, [])]

        buf_geom = site_geom.buffer(0.025)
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
                    local_pairs.append((l, 2.2))
                    seen_ids.add(l["license_id"])

        ev_text, explicit_lic = _find_holder_evidence_for_site(
            rec.get("site_label", ""),
            float(rec["centroid_lat"]),
            float(rec["centroid_lon"]),
            external_evidence,
        )

        local_lics = [l for l, _ in local_pairs]
        valid_extraction = [
            l for l in local_lics if l["status"] == "valid" and l["title_type"] in {"QL", "ML", "SSML"}
        ]
        valid_exploration = [l for l in local_lics if l["status"] == "valid" and l["title_type"] == "EL"]
        revoked_or_exp = [l for l in local_lics if l["status"] != "valid"]

        scored: list[tuple[dict[str, Any], float, dict[str, float], float]] = []
        for lic_obj, nb_pen in local_pairs:
            sc, bd = score_license_candidate(
                lic=lic_obj,
                area_ha=rec["area_ha"],
                spectral_class=rec["spectral_mineral_class"],
                neighbor_penalty=nb_pen,
                holder_evidence_text=ev_text,
                explicit_license_id=explicit_lic,
                resource_tag=rec.get("resource_tag", ""),
            )
            scored.append((lic_obj, sc, bd, nb_pen))
        scored.sort(key=lambda t: (-t[1], -float(t[0].get("area_sqkm") or 0.0), t[0]["license_id"]))

        if geom_matched_lics:
            match_status = "title_confirmed"
            top_scored = [(l, 20.0, {"geometry": 20.0}, 0.0) for l in geom_matched_lics[:4]]
            pool_size = len(geom_matched_lics)
            match_conf, match_margin, match_basis = compute_match_confidence(top_scored, pool_size, has_geometry_match=True)
        else:
            top_scored = scored[:4]
            pool_size = len(valid_extraction) if valid_extraction else len(local_lics)
            if valid_extraction:
                match_status = "candidate_extraction_titles"
            elif valid_exploration:
                match_status = "exploration_only_in_lga"
            elif revoked_or_exp:
                match_status = "revoked_or_expired_match"
            else:
                match_status = "unmatched_off_cadastre"
            match_conf, match_margin, match_basis = compute_match_confidence(scored, pool_size, has_geometry_match=False)

        top_cands = [t[0] for t in top_scored]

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
            "candidate_extraction_titles": 5.0,
            "title_confirmed": 6.0,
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
        rec["match_confidence"] = match_conf
        rec["match_margin"] = match_margin
        rec["match_basis"] = match_basis
        rec["candidate_pool_size"] = pool_size
        rec["cu_grid_cells"] = cu_cells[:24]
        rec["cu_count_est"] = len(cu_cells)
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
                "rank_score": sc,
                "neighbor_lga": nb_pen > 0,
                "score_breakdown": bd,
            }
            for l, sc, bd, nb_pen in top_scored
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
