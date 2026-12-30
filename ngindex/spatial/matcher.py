"""Matcher v2.1: Holder-evidence pool widening, brand aliases, title_probable gate, CU-grid schema."""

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

# Canonical brand-alias groups mapping Nigerian mining/cement parent brands to MCO subsidiary names
BRAND_ALIAS_GROUPS: dict[str, tuple[str, ...]] = {
    "lafarge_africa": (
        "lafarge africa",
        "west african portland cement",
        "wapco",
        "ashaka cement",
        "ashakacem",
        "united cement",
        "unicem",
        "lafarge",
    ),
    "dangote_cement": (
        "dangote cement",
        "dangote industries",
        "obajana cement",
        "benue cement",
        "dangote",
    ),
    "thor_segilola": (
        "thor explorations",
        "segilola resources operating",
        "segilola gold",
        "segilola",
    ),
    "bua_cement": (
        "bua international",
        "bua cement",
        "edo cement",
        "obu cement",
        "bua",
    ),
}

# Narrow sub-brand tokens used to break ties within the same conglomerate (e.g., WAPCO vs Ashaka vs Unicem)
SUBBRAND_TOKENS = frozenset({"ashaka", "portland", "wapco", "united", "unicem", "obajana", "benue", "segilola", "obu", "edo"})

SPECTRAL_TO_COMMODITY_HINTS: dict[str, set[str]] = {
    "carbonate_or_granite_quarry": {"limestone", "granite", "marble_dolomite", "lithium_pegmatite"},
    "dark_coal_open_cut": {"coal", "lead_zinc"},
    "iron_laterite_cut": {"iron_laterite", "gold", "tin_columbite", "rare_earth_critical", "sand_clay"},
    "water_sump_pit": {"tin_columbite", "gold", "rare_earth_critical", "sand_clay", "limestone"},
    "industrial_quarry_pit": set(),  # Unspecified generic quarry: neutral (0.0) unless resource_tag given
    "open_seed_site": set(),
}

# Hard commodity mismatches (-5.0 penalty & blocks title_probable)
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
        "cement",
        "plant",
        "site",
        "and",
        "the",
        "of",
        "for",
    }
)

# Nigerian MCO Cadastre Unit (CU) grid is 15 arc-seconds x 15 arc-seconds (~20 ha / 0.21 km^2)
CU_CELL_DEG = 15.0 / 3600.0
STRENGTH_WEIGHTS: dict[str, float] = {"strong": 12.0, "medium": 8.0, "weak": 4.0}


def _norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def _norm_space(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _distinctive_tokens(text: str) -> set[str]:
    raw = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {t for t in raw if len(t) >= 3 and t not in HOLDER_STOPWORDS}


def extract_brand_groups(text: str) -> set[str]:
    """Return canonical parent brand group keys matched in text."""
    norm = _norm_space(text)
    if not norm:
        return set()
    groups: set[str] = set()
    for group_key, aliases in BRAND_ALIAS_GROUPS.items():
        for alias in aliases:
            if alias in norm:
                groups.add(group_key)
                break
    return groups


def snap_geom_to_cu_grid(geom: Any) -> list[str]:
    """Snap a WGS84 pit polygon to Nigeria's 15\"x15\" (~20 ha) MCO Cadastre Unit grid cell IDs."""
    if geom is None or geom.is_empty:
        return []
    minx, miny, maxx, maxy = geom.bounds
    c0 = int(math.floor(minx / CU_CELL_DEG))
    c1 = int(math.floor(maxx / CU_CELL_DEG))
    r0 = int(math.floor(miny / CU_CELL_DEG))
    r1 = int(math.floor(maxy / CU_CELL_DEG))
    if (c1 - c0 + 1) * (r1 - r0 + 1) > 256:
        c = geom.centroid
        return [f"CU-{int(math.floor(c.x / CU_CELL_DEG))}_{int(math.floor(c.y / CU_CELL_DEG))}"]
    cells: list[str] = []
    for ci in range(c0, c1 + 1):
        for ri in range(r0, r1 + 1):
            cells.append(f"CU-{ci}_{ri}")
    return cells


def load_holder_evidence(labels_dir: Path | None = None) -> list[dict[str, Any]]:
    """Load external holder-evidence overrides from data/labels/*holder_evidence*.{json,csv}."""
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
                    if row.get("holder_name") or row.get("holder") or row.get("operator") or row.get("license_id"):
                        records.append(dict(row))
        except Exception:
            pass
    return records


def _find_holder_evidence_entries(
    site_label: str,
    lat: float,
    lon: float,
    external_evidence: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return weighted holder-evidence entries within 2 km (strong/medium) or 4 km (weak) of site."""
    entries: list[dict[str, Any]] = []
    if site_label:
        entries.append(
            {
                "holder_name": site_label,
                "strength": "medium",
                "distance_m": 0.0,
                "license_id": "",
            }
        )
    for ev in external_evidence:
        try:
            ev_lat = float(ev.get("lat") or ev.get("centroid_lat") or 0.0)
            ev_lon = float(ev.get("lon") or ev.get("centroid_lon") or 0.0)
        except (TypeError, ValueError):
            continue
        if ev_lat == 0.0 and ev_lon == 0.0:
            continue
        # Quick degree distance (~111 km/deg)
        dist_m = math.hypot(lat - ev_lat, (lon - ev_lon) * math.cos(math.radians(lat))) * 111320.0
        strength = str(ev.get("strength") or "medium").strip().lower()
        max_dist = 2200.0 if strength == "strong" else (2500.0 if strength == "medium" else 4500.0)
        if dist_m <= max_dist:
            hname = str(ev.get("holder_name") or ev.get("holder") or ev.get("operator") or "").strip()
            lic_id = str(ev.get("license_id") or "").strip().upper()
            ev_dist = float(ev.get("distance_m") or 0.0)
            eff_strength = strength
            if eff_strength == "strong" and ev_dist > 2000.0:
                eff_strength = "medium"
            entries.append(
                {
                    "holder_name": hname,
                    "strength": eff_strength,
                    "distance_m": max(dist_m, ev_dist),
                    "license_id": lic_id,
                }
            )
    return entries


def score_holder_evidence_entries(entries: list[dict[str, Any]], lic: dict[str, Any]) -> tuple[float, str]:
    """Return (best_holder_score, best_strength) across weighted evidence entries using brand aliases (+12/+8/+4)."""
    if not entries:
        return 0.0, ""
    lic_id = str(lic.get("license_id", "")).strip().upper()
    lic_holder = str(lic.get("holder", ""))
    lic_groups = extract_brand_groups(lic_holder)
    lic_tokens = _distinctive_tokens(lic_holder)
    lic_sub = lic_tokens & SUBBRAND_TOKENS
    lic_norm = _norm_key(" ".join(sorted(lic_tokens)))

    best_score = 0.0
    best_strength = ""

    for ev in entries:
        strength = ev.get("strength", "medium")
        base_w = STRENGTH_WEIGHTS.get(strength, 8.0)
        ev_lic = ev.get("license_id", "")
        if ev_lic and ev_lic == lic_id:
            if base_w > best_score:
                best_score, best_strength = base_w, strength
            continue

        hname = ev.get("holder_name", "")
        if not hname:
            continue
        ev_groups = extract_brand_groups(hname)
        ev_tokens = _distinctive_tokens(hname)
        ev_sub = ev_tokens & SUBBRAND_TOKENS

        matched = False
        sub_bonus = 0.0
        # 1. Canonical brand-alias group match (e.g., Thor <-> Segilola, Lafarge <-> WAPCO/Ashaka/Unicem, Dangote <-> Obajana/Benue)
        if ev_groups and lic_groups and (ev_groups & lic_groups):
            matched = True
            # Small tie-breaker (+1.2) when exact sub-brand also matches (e.g., WAPCO vs Ashaka inside Lafarge)
            if ev_sub and lic_sub and (ev_sub & lic_sub):
                sub_bonus = 1.2
            elif ev_sub and lic_sub and not (ev_sub & lic_sub):
                # Different subsidiary of same conglomerate in another region (e.g. Ashaka vs WAPCO)
                sub_bonus = -1.5
        # 2. Direct distinctive token overlap
        elif ev_tokens and lic_tokens and (ev_tokens & lic_tokens):
            matched = True
        # 3. Fuzzy string similarity fallback
        elif len(lic_norm) >= 5:
            ev_norm = _norm_key(" ".join(sorted(ev_tokens)))
            if len(ev_norm) >= 5 and (
                ev_norm in lic_norm
                or lic_norm in ev_norm
                or difflib.SequenceMatcher(None, ev_norm, lic_norm).ratio() >= 0.80
            ):
                matched = True

        if matched:
            sc = round(max(0.0, base_w + sub_bonus), 3)
            if sc > best_score:
                best_score = sc
                best_strength = strength

    return best_score, best_strength


def score_license_candidate(
    lic: dict[str, Any],
    area_ha: float,
    spectral_class: str,
    pool_basis: str = "same_lga",
    holder_entries: list[dict[str, Any]] | None = None,
    holder_evidence_text: str = "",
    explicit_license_id: str = "",
    resource_tag: str = "",
    today: date | None = None,
) -> tuple[float, dict[str, float], bool]:
    """Score a candidate cadastre title (Matcher v2.1) -> (total_score, breakdown, has_commodity_mismatch)."""
    today = today or datetime.now(timezone.utc).date()

    entries = list(holder_entries or [])
    if holder_evidence_text or explicit_license_id:
        entries.append(
            {
                "holder_name": holder_evidence_text,
                "strength": "strong",
                "distance_m": 0.0,
                "license_id": explicit_license_id,
            }
        )

    # 1. Holder-name evidence (+12 strong / +8 medium / +4 weak + sub-brand tie-break)
    s_holder, _ = score_holder_evidence_entries(entries, lic)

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

    # 3. Commodity specificity (+4 exact / +2 family / 0 unspecified / -5 hard mismatch)
    tags = {t for t in (lic.get("commodity_tags") or []) if t and t != "other"}
    hints = SPECTRAL_TO_COMMODITY_HINTS.get(spectral_class, set())
    mismatches = SPECTRAL_MISMATCH_COMMODITIES.get(spectral_class, set())
    s_comm = 0.0
    has_mismatch = False

    if resource_tag:
        rt_norm = _norm_key(resource_tag)
        min_norm = _norm_key(lic.get("mineral_raw", ""))
        if rt_norm and (rt_norm in min_norm or any(rt_norm in _norm_key(t) for t in tags)):
            s_comm += 4.0
        elif rt_norm and min_norm:
            s_comm -= 5.0
            has_mismatch = True
    elif hints:
        if tags & hints:
            specificity = 1.0 / math.sqrt(max(1, len(tags)))
            s_comm += round(2.0 + 2.0 * specificity, 2)
        elif tags and mismatches and tags.issubset(mismatches):
            s_comm -= 5.0
            has_mismatch = True

    if not has_mismatch:
        if tags & CRITICAL_MINERAL_TAGS:
            s_comm += 0.6
        elif tags & INDUSTRIAL_COMMODITIES:
            s_comm += 0.3

    # 4. Log-ratio area scoring (pit footprint vs licensed lease area)
    lic_area_ha = float(lic.get("area_sqkm") or 0.0) * 100.0
    s_area = 0.0
    if lic_area_ha > 0 and area_ha > 0:
        ratio = area_ha / lic_area_ha
        log_err = abs(math.log10(max(ratio, 1e-4) / 0.25))
        if ratio <= 1.35:
            s_area = max(-0.5, 2.2 - 1.15 * log_err)
        elif ratio <= 2.4:
            s_area = -0.8
        else:
            s_area = -2.2

    # 5. Pool-basis spatial penalty (same_lga 0.0, state_holder_widened -1.0, neighbor_lga -2.2)
    pool_penalty = {
        "same_lga": 0.0,
        "state_holder_widened": -1.0,
        "neighbor_lga": -2.2,
    }.get(pool_basis, -2.0)

    total = round(s_holder + s_status + s_expiry + s_comm + s_area + pool_penalty, 3)
    breakdown = {
        "holder": round(s_holder, 2),
        "status": round(s_status, 2),
        "expiry": round(s_expiry, 2),
        "commodity": round(s_comm, 2),
        "area": round(s_area, 2),
        "pool": round(pool_penalty, 2),
    }
    return total, breakdown, has_mismatch


def compute_match_confidence(
    ranked_scored: list[tuple[dict[str, Any], float, dict[str, float], str, bool]],
    pool_size: int,
    has_geometry_match: bool = False,
) -> tuple[float, float, str, bool]:
    """Compute calibrated match_confidence (0..1), top-2 margin, match_basis, and is_title_probable."""
    if has_geometry_match:
        return 0.98, 10.0, "geometry_intersection", False
    if not ranked_scored:
        return 0.0, 0.0, "none", False

    top_lic, top_score, top_bd, top_pool, top_mismatch = ranked_scored[0]
    # Compare #1 against #2 from a DIFFERENT holder group (multiple leases of same operator shouldn't shrink margin!)
    top_groups = extract_brand_groups(top_lic.get("holder", ""))
    top_holder_norm = _norm_key(top_lic.get("holder", ""))
    rival_score = None
    for cand_lic, cand_sc, _, _, _ in ranked_scored[1:]:
        c_groups = extract_brand_groups(cand_lic.get("holder", ""))
        c_norm = _norm_key(cand_lic.get("holder", ""))
        same_org = (top_groups and c_groups and bool(top_groups & c_groups)) or (
            top_holder_norm and top_holder_norm == c_norm
        )
        if not same_org:
            rival_score = cand_sc
            break
    if rival_score is None:
        rival_score = top_score - 5.0

    margin = round(max(0.0, top_score - rival_score), 3)
    holder_score = top_bd.get("holder", 0.0)
    has_strong_or_med_ev = holder_score >= 7.5
    is_title_probable = bool(has_strong_or_med_ev and margin >= 4.0 and not top_mismatch and top_lic.get("status") == "valid")

    margin_sig = 1.0 / (1.0 + math.exp(-0.55 * (margin - 1.5)))
    pool_factor = 1.0 / math.sqrt(max(1, pool_size))

    if is_title_probable:
        conf = 0.68 + 0.16 * margin_sig + 0.04 * pool_factor
        basis = "holder_evidence+state_widened" if top_pool == "state_holder_widened" else "holder_evidence+lga"
        return round(min(0.88, conf), 3), margin, basis, True

    if holder_score >= 4.0:
        conf = 0.45 + 0.22 * margin_sig + 0.05 * pool_factor
        return round(min(0.72, conf), 3), margin, "holder_evidence_weak", False

    # Pure LGA attribute ranking — strictly capped <= 0.62
    conf = 0.16 + 0.28 * margin_sig + 0.18 * pool_factor
    if top_lic.get("status") != "valid":
        conf *= 0.85
    return round(min(0.62, max(0.08, conf)), 3), margin, "lga_attribute_rank", False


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


def _index_licenses_by_lga_and_state(
    licenses: list[dict[str, Any]],
    admin_index: NigeriaAdminIndex,
) -> tuple[dict[tuple[str, str], list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    by_lga: dict[tuple[str, str], list[dict[str, Any]]] = {}
    by_state: dict[str, list[dict[str, Any]]] = {}
    for r in licenses:
        states = r.get("states") or ([r["primary_state"]] if r.get("primary_state") else [])
        lgas = r.get("lgas") or ([r["primary_lga"]] if r.get("primary_lga") else [])
        lga_keys: set[tuple[str, str]] = set()
        state_keys: set[str] = set()
        for st_name in states:
            sk = _norm_key(st_name)
            if sk:
                state_keys.add(sk)
        for lga_name in lgas:
            for st_name in states or [""]:
                rec = admin_index.match_name(st_name, lga_name)
                if rec:
                    lga_keys.add((_norm_key(rec["state_name"]), _norm_key(rec["lga_name"])))
                    state_keys.add(_norm_key(rec["state_name"]))
                else:
                    lga_keys.add((_norm_key(st_name), _norm_key(lga_name)))
        for k in lga_keys:
            by_lga.setdefault(k, []).append(r)
        for sk in state_keys:
            by_state.setdefault(sk, []).append(r)
    return by_lga, by_state


def match_site_candidates(
    site_rec: dict[str, Any],
    site_geom: Any,
    lic_by_lga: dict[tuple[str, str], list[dict[str, Any]]],
    lic_by_state: dict[str, list[dict[str, Any]]],
    admin_index: NigeriaAdminIndex,
    lga_tree: STRtree,
    external_evidence: list[dict[str, Any]],
    title_geom_tree: STRtree | None = None,
    geom_lic_ids: list[str] | None = None,
    geom_lic_shapes: list[Any] | None = None,
    lic_by_id: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run Matcher v2.1 on a single site (same-LGA + neighbor-LGA + state-wide holder-evidence pool widening)."""
    cu_cells = snap_geom_to_cu_grid(site_geom)

    # 1. Geometry-verified title intersection (reserved for future official title polygons)
    geom_matched_lics: list[dict[str, Any]] = []
    if title_geom_tree is not None and geom_lic_ids and geom_lic_shapes and lic_by_id:
        for tidx in title_geom_tree.query(site_geom):
            if site_geom.intersects(geom_lic_shapes[int(tidx)]):
                lid = geom_lic_ids[int(tidx)]
                if lid in lic_by_id:
                    geom_matched_lics.append(lic_by_id[lid])

    st_key = _norm_key(site_rec.get("state", ""))
    lga_key = _norm_key(site_rec.get("lga", ""))
    key = (st_key, lga_key)

    # 2. Same-LGA pool
    local_pairs: list[tuple[dict[str, Any], str]] = [(l, "same_lga") for l in lic_by_lga.get(key, [])]
    seen_ids = {l["license_id"] for l, _ in local_pairs}

    # 3. Neighbor-LGA pool (~2.5 km buffer for border-straddling pits)
    buf_geom = site_geom.buffer(0.025)
    for lidx in lga_tree.query(buf_geom):
        lrec = admin_index.lgas[int(lidx)]
        if lrec["geometry"].intersects(buf_geom):
            nk = (_norm_key(lrec["state_name"]), _norm_key(lrec["lga_name"]))
            if nk != key:
                for l in lic_by_lga.get(nk, []):
                    if l["license_id"] not in seen_ids and l["status"] == "valid" and l["title_type"] in {"QL", "ML", "SSML"}:
                        local_pairs.append((l, "neighbor_lga"))
                        seen_ids.add(l["license_id"])

    # 4. State-wide holder-evidence pool widening (fixes MCO LGA-field typos / missing LGA rows like Segilola ML-41 & Gboko!)
    holder_entries = _find_holder_evidence_entries(
        site_rec.get("site_label", ""),
        float(site_rec["centroid_lat"]),
        float(site_rec["centroid_lon"]),
        external_evidence,
    )
    has_strong_or_med = any(e.get("strength") in {"strong", "medium"} for e in holder_entries)
    if has_strong_or_med and st_key:
        for l in lic_by_state.get(st_key, []):
            if l["license_id"] in seen_ids:
                continue
            if l["status"] != "valid" or l["title_type"] not in {"QL", "ML", "SSML"}:
                continue
            h_sc, _ = score_holder_evidence_entries(holder_entries, l)
            if h_sc >= 7.5:
                local_pairs.append((l, "state_holder_widened"))
                seen_ids.add(l["license_id"])

    local_lics = [l for l, _ in local_pairs]
    valid_extraction = [l for l in local_lics if l["status"] == "valid" and l["title_type"] in {"QL", "ML", "SSML"}]
    valid_exploration = [l for l in local_lics if l["status"] == "valid" and l["title_type"] == "EL"]
    revoked_or_exp = [l for l in local_lics if l["status"] != "valid"]

    scored: list[tuple[dict[str, Any], float, dict[str, float], str, bool]] = []
    for lic_obj, p_basis in local_pairs:
        sc, bd, has_mm = score_license_candidate(
            lic=lic_obj,
            area_ha=float(site_rec["area_ha"]),
            spectral_class=site_rec.get("spectral_mineral_class", "industrial_quarry_pit"),
            pool_basis=p_basis,
            holder_entries=holder_entries,
            resource_tag=site_rec.get("resource_tag", ""),
        )
        scored.append((lic_obj, sc, bd, p_basis, has_mm))
    scored.sort(key=lambda t: (-t[1], -float(t[0].get("area_sqkm") or 0.0), t[0]["license_id"]))

    if geom_matched_lics:
        match_status = "title_confirmed"
        top_scored = [(l, 20.0, {"geometry": 20.0}, "geometry", False) for l in geom_matched_lics[:4]]
        pool_size = len(geom_matched_lics)
        match_conf, match_margin, match_basis, _ = compute_match_confidence(top_scored, pool_size, has_geometry_match=True)
    else:
        top_scored = scored[:4]
        pool_size = len(valid_extraction) if valid_extraction else len(local_lics)
        match_conf, match_margin, match_basis, is_prob = compute_match_confidence(scored, pool_size, has_geometry_match=False)
        if valid_extraction:
            match_status = "title_probable" if is_prob else "candidate_extraction_titles"
        elif valid_exploration:
            match_status = "exploration_only_in_lga"
        elif revoked_or_exp:
            match_status = "revoked_or_expired_match"
        else:
            match_status = "unmatched_off_cadastre"

    top_cands = [t[0] for t in top_scored]
    inferred_comms: list[str] = []
    for l in top_cands:
        for c in l.get("commodity_tags") or []:
            if c not in inferred_comms and c != "other":
                inferred_comms.append(c)
    if not inferred_comms:
        inferred_comms = sorted(
            SPECTRAL_TO_COMMODITY_HINTS.get(site_rec.get("spectral_mineral_class", ""), {"quarry"}) or {"quarry"}
        )[:2]

    return {
        "license_match_status": match_status,
        "match_confidence": match_conf,
        "match_margin": match_margin,
        "match_basis": match_basis,
        "candidate_pool_size": pool_size,
        "cu_grid_cells": cu_cells[:24],
        "cu_count_est": len(cu_cells),
        "matched_license_codes": [l["license_id"] for l in top_cands],
        "matched_holders": list(dict.fromkeys(l["holder"] for l in top_cands if l.get("holder")))[:3],
        "matched_license_details": [
            {
                "id": l["license_id"],
                "type": l["title_type"],
                "holder": l["holder"],
                "mineral": l["mineral_raw"],
                "status": l["status"],
                "area_sqkm": l["area_sqkm"],
                "expiry": l.get("expiry_date") or "",
                "rank_score": sc,
                "pool_basis": p_basis,
                "neighbor_lga": p_basis != "same_lga",
                "score_breakdown": bd,
            }
            for l, sc, bd, p_basis, _ in top_scored
        ],
        "inferred_commodities": inferred_comms[:4],
    }


def reconcile_spatial_index(
    seed_features: list[dict[str, Any]],
    ai_detections: list[dict[str, Any]],
    licenses: list[dict[str, Any]],
    admin_index: NigeriaAdminIndex,
    existing_ai_features: list[dict[str, Any]] | None = None,
    title_geometries: dict[str, Any] | None = None,
    holder_evidence: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Fuse multi-source seeds + AI leads and rank candidate cadastre titles (Matcher v2.1)."""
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

    # Load optional tier_1 seed audit overrides (demote NOT_MINE seeds, mark audited active/inactive status)
    seed_not_mine_coords: list[tuple[float, float]] = []
    seed_active_coords: list[tuple[float, float]] = []
    labels_dir = DATA_DIR / "labels"
    if labels_dir.exists():
        for sp_csv in sorted(labels_dir.glob("*seed_audit*.csv")):
            try:
                with sp_csv.open("r", encoding="utf-8", newline="") as fh:
                    for row in csv.DictReader(fh):
                        lbl = str(row.get("label") or "").strip().upper()
                        lat_s = row.get("lat") or row.get("centroid_lat")
                        lon_s = row.get("lon") or row.get("centroid_lon")
                        if not lat_s or not lon_s:
                            continue
                        lat_v, lon_v = float(lat_s), float(lon_s)
                        if lbl == "NOT_MINE":
                            seed_not_mine_coords.append((lat_v, lon_v))
                        elif lbl == "CONFIRMED":
                            act = str(row.get("activity") or row.get("active") or "").strip().lower()
                            if act in {"active", "true", "1", "yes"}:
                                seed_active_coords.append((lat_v, lon_v))
            except Exception as exc:
                logger.warning("Failed reading seed audit CSV %s: %s", sp_csv, exc)

    for idx, sf in enumerate(seed_features):
        if idx in matched_seed_indices:
            continue
        sp = sf["properties"]
        s_lat = float(sp["centroid_lat"])
        s_lon = float(sp["centroid_lon"])
        if any(abs(s_lat - nlat) <= 0.0014 and abs(s_lon - nlon) <= 0.0014 for nlat, nlon in seed_not_mine_coords):
            continue
        seed_is_active = any(
            abs(s_lat - alat) <= 0.0014 and abs(s_lon - alon) <= 0.0014 for alat, alon in seed_active_coords
        )
        area_ha = float(sp["area_ha"])
        src_cnt = int(sp.get("source_count", 1))
        merged_records.append(
            {
                "geometry": sf["geometry"],
                "state": sp.get("state", ""),
                "lga": sp.get("lga", ""),
                "site_label": sp.get("site_label") or "",
                "resource_tag": sp.get("resource_tag") or "",
                "centroid_lat": s_lat,
                "centroid_lon": s_lon,
                "area_ha": area_ha,
                "detection_source": sp.get("source", "academic_seed"),
                "verification_tier": "tier_1_open_satellite_seed",
                "confidence": 0.90 if src_cnt >= 2 else 0.84,
                "activity_score": round(min(0.76, 0.48 + 0.015 * min(area_ha, 20.0)), 3),
                "is_active": seed_is_active,
                "expansion_2021_2026_pct": 0.0,
                "has_sump_water": False,
                "spectral_mineral_class": "industrial_quarry_pit" if area_ha >= 3.0 else "open_seed_site",
                "first_observed": "2020-01-01",
                "last_observed": "2026-01-01" if "osm_2026" in str(sp.get("corroborated_sources", "")) else "2022-07-01",
                "scene_id": "",
                "aoi_name": "",
            }
        )

    lic_by_lga, lic_by_state = _index_licenses_by_lga_and_state(licenses, admin_index)
    lga_tree = STRtree([rec["geometry"] for rec in admin_index.lgas])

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
        match_out = match_site_candidates(
            site_rec=rec,
            site_geom=site_geom,
            lic_by_lga=lic_by_lga,
            lic_by_state=lic_by_state,
            admin_index=admin_index,
            lga_tree=lga_tree,
            external_evidence=external_evidence,
            title_geom_tree=title_geom_tree,
            geom_lic_ids=geom_lic_ids,
            geom_lic_shapes=geom_lic_shapes,
            lic_by_id=lic_by_id,
        )
        rec.update(match_out)

        tier_bonus = {
            "tier_4_field_verified": 52.0,
            "tier_3_multi_source_active": 44.0,
            "tier_1_open_satellite_seed": 34.0,
            "tier_2_ai_detected": 16.0,
        }.get(rec["verification_tier"], 10.0)
        crit_bonus = 6.0 if (set(rec["inferred_commodities"]) & CRITICAL_MINERAL_TAGS) else 0.0
        anomaly_bonus = {
            "unmatched_off_cadastre": 10.0,
            "exploration_only_in_lga": 8.0,
            "revoked_or_expired_match": 7.0,
            "candidate_extraction_titles": 5.0,
            "title_probable": 5.5,
            "title_confirmed": 6.0,
        }.get(rec["license_match_status"], 4.0)
        size_bonus = min(14.0, rec["area_ha"] * 0.35)
        expansion_bonus = min(8.0, rec["expansion_2021_2026_pct"] * 0.20)
        rec["priority_score"] = round(
            max(
                5.0,
                min(
                    100.0,
                    tier_bonus + crit_bonus + anomaly_bonus + 16.0 * rec["activity_score"] + size_bonus + expansion_bonus,
                ),
            ),
            1,
        )
        rec["mine_track"] = classify_mine_track(rec)
        sites.append(rec)

    sites.sort(key=lambda s: (-s["priority_score"], -s["area_ha"], s["centroid_lat"], s["centroid_lon"]))
    for i, s in enumerate(sites, start=1):
        s["site_id"] = f"NG-{i:06d}"
        label_cls = s["spectral_mineral_class"].replace("_", " ").title()
        loc = f"{s['lga']}, {s['state']}".strip(", ") or "Nigeria"
        custom_lbl = s.get("site_label", "")
        s["name"] = f"{loc} — {custom_lbl}" if custom_lbl else f"{loc} — {label_cls}"
    return sites


def classify_mine_track(rec: dict[str, Any]) -> str:
    """Classify a site/cluster as 'artisanal' (ASM) or 'industrial' without overclaiming."""
    explicit = str(rec.get("mine_track") or "").strip().lower()
    if explicit in {"artisanal", "industrial"}:
        return explicit
    src = str(rec.get("detection_source") or "").lower()
    if any(tok in src for tok in ("amw", "artisanal", "asm", "small_scale")):
        return "artisanal"
    area_ha = float(rec.get("area_ha") or 0.0)
    comms = set(rec.get("inferred_commodities") or [])
    asm_comms = {"gold", "tin_columbite", "lithium_pegmatite", "rare_earth_critical"}
    if area_ha < 3.5 and (comms & asm_comms or rec.get("spectral_mineral_class") == "open_seed_site"):
        return "artisanal"
    return "industrial"

