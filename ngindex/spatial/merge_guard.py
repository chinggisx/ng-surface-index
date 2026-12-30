"""Never-shrink union merge for published map sites.

Root cause of the 2026-12-30 overwrite (361 -> 352, tier_3 292 -> 86):
the 30-minute sweep rebuilt ``docs/data/sites.geojson`` from scratch.
Existing features were filtered to tier_2/3/4, fed through
``reconcile_spatial_index`` (which renumbers every site ``NG-######``,
rewrites ``detection_source`` to ``sentinel2_aef_ai_new`` /
``verified_<seed>+live_ai``, demotes eye-verified pointers that do not
overlap a seed polygon to tier_2, and drops near-duplicates by geometry
overlap), then ``export_static_shards`` overwrote the published shards
wholesale with a property whitelist.  Manually published verified /
north / internal-visual-audit pointers therefore lost their ids, names,
tiers and provenance, and 18 sites vanished outright.

The invariant enforced here: publishing is a UNION.  Every site already
on the map is preserved verbatim (id, geometry, properties); incoming
records are only *added* when they are not duplicates of an existing
site by id, centroid, or geometry overlap.  The merged total can never
shrink below the existing total; attempting to export fewer sites than
are already published raises instead of writing.
"""

from __future__ import annotations

import copy
import math
from typing import Any

# Distinct published pits sit as close as ~143 m, so the centroid
# duplicate radius must stay well under that.  Sweep rewrites whose
# centroids drift further are caught by the geometry-overlap test.
CENTROID_DEDUPE_M = 100.0
# Same id within this distance is the same site (centroid may have been
# refined); same id further away is an id collision from renumbering and
# the incoming record is kept under a fresh id instead of dropped.
SAME_ID_DEDUPE_M = 1000.0
OVERLAP_DEDUPE_FRAC = 0.10


class ShrinkGuardError(RuntimeError):
    """Raised when an export would publish fewer sites than already live."""


def assert_never_shrink(existing_count: int, merged_count: int) -> None:
    if merged_count < existing_count:
        raise ShrinkGuardError(
            f"refusing to publish {merged_count} sites: {existing_count} are "
            "already published and the map total must never shrink"
        )


def feature_centroid(feature: dict[str, Any]) -> tuple[float, float] | None:
    props = feature.get("properties") or {}
    lat, lon = props.get("centroid_lat"), props.get("centroid_lon")
    if lat is None or lon is None:
        return None
    try:
        return float(lat), float(lon)
    except (TypeError, ValueError):
        return None


def haversine_m(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1 = math.radians(a[0]), math.radians(a[1])
    lat2, lon2 = math.radians(b[0]), math.radians(b[1])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * 6_371_000.0 * math.asin(min(1.0, math.sqrt(h)))


def _outer_rings(geometry: dict[str, Any]) -> list[list[list[float]]]:
    coords = geometry.get("coordinates") or []
    if geometry.get("type") == "Polygon" and coords:
        return [coords[0]]
    if geometry.get("type") == "MultiPolygon":
        return [poly[0] for poly in coords if poly]
    return []


def _point_in_rings(lat: float, lon: float, rings: list[list[list[float]]]) -> bool:
    for ring in rings:
        inside = False
        pts = [(float(p[0]), float(p[1])) for p in ring if len(p) >= 2]
        for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
            if (y1 > lat) != (y2 > lat):
                x_cross = x1 + (lat - y1) * (x2 - x1) / (y2 - y1)
                if lon < x_cross:
                    inside = not inside
        if inside:
            return True
    return False


def _geometry_overlap_frac(a: dict[str, Any], b: dict[str, Any]) -> float:
    """Intersection area as a fraction of the smaller geometry (0 if unknown)."""
    try:
        from shapely.geometry import shape

        ga, gb = shape(a.get("geometry") or {}), shape(b.get("geometry") or {})
        if ga.is_empty or gb.is_empty or not ga.intersects(gb):
            return 0.0
        smaller = min(ga.area, gb.area)
        if smaller <= 0:
            return 0.0
        return ga.intersection(gb).area / smaller
    except ImportError:
        # No shapely: a centroid of either site inside the other's polygon
        # still catches cluster-union rewrites swallowing a published pit.
        a_c, b_c = feature_centroid(a), feature_centroid(b)
        if a_c and _point_in_rings(a_c[0], a_c[1], _outer_rings(b.get("geometry") or {})):
            return 1.0
        if b_c and _point_in_rings(b_c[0], b_c[1], _outer_rings(a.get("geometry") or {})):
            return 1.0
        return 0.0
    except Exception:
        return 0.0


def is_duplicate(
    incoming: dict[str, Any],
    existing: dict[str, Any],
    *,
    centroid_dedupe_m: float = CENTROID_DEDUPE_M,
    overlap_dedupe_frac: float = OVERLAP_DEDUPE_FRAC,
) -> bool:
    """True when ``incoming`` is the same site as ``existing``.

    Duplicate by (a) same site_id at a nearby centroid, (b) centroid
    within ``centroid_dedupe_m``, or (c) geometry overlap above
    ``overlap_dedupe_frac`` of the smaller polygon (catches sweep
    cluster-union rewrites whose centroid drifted hundreds of metres).
    """
    in_id = (incoming.get("properties") or {}).get("site_id")
    ex_id = (existing.get("properties") or {}).get("site_id")
    in_c, ex_c = feature_centroid(incoming), feature_centroid(existing)
    dist = haversine_m(in_c, ex_c) if in_c and ex_c else None
    if in_id and ex_id and in_id == ex_id:
        return dist is None or dist <= SAME_ID_DEDUPE_M
    if dist is not None and dist <= centroid_dedupe_m:
        return True
    # Cheap pre-filter: overlap is impossible if centroids are far apart
    # relative to both polygons' extents; 2 km covers every published pit.
    if dist is not None and dist > 2000.0:
        return False
    return _geometry_overlap_frac(incoming, existing) > overlap_dedupe_frac


class PublishGateError(RuntimeError):
    """Raised when an uneyed algorithm/water pointer tries to publish."""


WORKINGS_EYE_AUDIT_PREFIXES = ("workings_spoil_bench_haul", "mustafa_confirmed")


def assert_publishable(feature: dict[str, Any]) -> None:
    """Freeze rule (2026-12-30): no algorithm pointer publishes without
    an eye check recording spoil/bench/haul workings at the pointer.
    Water/pond/lake signature alone, farm, plant/rock and unclear
    pointers are blocked, however high the model score."""
    props = feature.get("properties") or {}
    audit = str(props.get("eye_audit_2026_12_30") or props.get("eye_audit") or "")
    if props.get("verified_eye") is not True or not audit.startswith(WORKINGS_EYE_AUDIT_PREFIXES):
        raise PublishGateError(
            f"refusing to publish {props.get('site_id')}: no eye-verified "
            "spoil/bench/haul workings recorded (publishing frozen for "
            "uneyed algorithm/water pointers)"
        )


def union_features(
    existing_features: list[dict[str, Any]],
    incoming_features: list[dict[str, Any]],
    *,
    centroid_dedupe_m: float = CENTROID_DEDUPE_M,
    overlap_dedupe_frac: float = OVERLAP_DEDUPE_FRAC,
    blocked_ids: set[str] | None = None,
    require_eye_verified_new: bool = True,
) -> list[dict[str, Any]]:
    """Union by id/coords/geometry; existing features preserved verbatim.

    Incoming duplicates of existing (or of already-accepted incoming)
    features are dropped.  An incoming feature whose site_id collides
    with a *different* existing site (renumbering artefact) is kept
    under a fresh ``<id>-R<n>`` id rather than silently dropped.
    """
    merged: list[dict[str, Any]] = [copy.deepcopy(f) for f in existing_features]
    used_ids = {
        (f.get("properties") or {}).get("site_id")
        for f in merged
        if (f.get("properties") or {}).get("site_id")
    }
    blocked = blocked_ids or set()
    for feat in incoming_features:
        if (feat.get("properties") or {}).get("site_id") in blocked:
            continue  # eye-audit removed: never resurrect via sweep
        if any(
            is_duplicate(
                feat,
                kept,
                centroid_dedupe_m=centroid_dedupe_m,
                overlap_dedupe_frac=overlap_dedupe_frac,
            )
            for kept in merged
        ):
            continue
        if require_eye_verified_new:
            assert_publishable(feat)
        new_feat = copy.deepcopy(feat)
        props = new_feat.setdefault("properties", {})
        site_id = props.get("site_id")
        if site_id and site_id in used_ids:
            n = 2
            while f"{site_id}-R{n}" in used_ids:
                n += 1
            props["site_id"] = f"{site_id}-R{n}"
            site_id = props["site_id"]
        if site_id:
            used_ids.add(site_id)
        merged.append(new_feat)
    assert_never_shrink(len(existing_features), len(merged))
    return merged
