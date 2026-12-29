#!/usr/bin/env python3
"""Portable stdlib-only Python 3 CLI for querying ng-surface-index shards offline."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

DEFAULT_REMOTE_BASE = os.environ.get("NG_INDEX_URL", "")
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "ngindex"
SYNC_FILES = (
    "stats.json",
    "sites_index.json",
    "sites.geojson",
    "licenses_registry.json",
    "model_metrics.json",
)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2.0) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2.0) ** 2
    return r * 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def _data_path(filename: str, data_dir: str | None) -> Path:
    base = Path(data_dir) if data_dir else DEFAULT_CACHE_DIR
    return base / filename


def _load_json(filename: str, data_dir: str | None, remote_base: str) -> Any:
    p = _data_path(filename, data_dir)
    if not p.exists():
        if data_dir or not remote_base:
            raise FileNotFoundError(f"Missing {p}. Provide --data-dir or NG_INDEX_URL.")
        sync_data(remote_base, p.parent)
    return json.loads(p.read_text(encoding="utf-8"))


def sync_data(remote_base: str, cache_dir: Path = DEFAULT_CACHE_DIR) -> None:
    if not remote_base:
        raise ValueError("Set --remote-base or NG_INDEX_URL to sync remote shards.")
    cache_dir.mkdir(parents=True, exist_ok=True)
    for name in SYNC_FILES:
        url = f"{remote_base.rstrip('/')}/{name}"
        dest = cache_dir / name
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        req = urllib.request.Request(url, headers={"User-Agent": "ngindex-cli/0.2"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            tmp.write_bytes(resp.read())
        tmp.replace(dest)
        print(f"Synced {name} ({dest.stat().st_size / 1024:.1f} KB)")


def _build_single_kml(feature: dict[str, Any]) -> str:
    p = feature["properties"]
    geom = feature.get("geometry") or {}
    sid = escape(str(p["site_id"]))
    name = escape(str(p.get("name", sid)))
    desc = escape(
        f"ID: {p['site_id']}\n"
        f"Location: {p.get('lga', '')}, {p.get('state', '')}\n"
        f"Area: {p.get('area_ha', 0)} ha\n"
        f"Tier: {p.get('verification_tier', '')}\n"
        f"Signature: {p.get('spectral_mineral_class', '')}\n"
        f"Cadastre Status: {p.get('license_match_status', '')}\n"
        f"Titles: {', '.join(p.get('matched_license_codes', [])) or 'None'}\n"
        f"Priority: {p.get('priority_score', 0)}/100"
    )
    lat = float(p["centroid_lat"])
    lon = float(p["centroid_lon"])

    ring = []
    if geom.get("type") == "Polygon" and geom.get("coordinates"):
        ring = geom["coordinates"][0]
    elif geom.get("type") == "MultiPolygon" and geom.get("coordinates"):
        rings = [poly[0] for poly in geom["coordinates"] if poly and poly[0]]
        if rings:
            ring = max(rings, key=len)

    poly_xml = ""
    if len(ring) >= 3:
        coords = " ".join(f"{float(pt[0]):.5f},{float(pt[1]):.5f},0" for pt in ring)
        poly_xml = (
            f"\n    <Placemark><name>{sid} Boundary</name><description>{desc}</description>"
            f"<Polygon><outerBoundaryIs><LinearRing>"
            f"<coordinates>{coords}</coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark>"
        )

    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<kml xmlns="http://www.opengis.net/kml/2.2">\n'
        f"  <Document><name>{name}</name>\n"
        f"    <Placemark><name>{sid}</name><description>{desc}</description>"
        f"<Point><coordinates>{lon:.5f},{lat:.5f},0</coordinates></Point></Placemark>"
        f"{poly_xml}\n"
        "  </Document>\n</kml>\n"
    )


def _print_site_row(s: dict[str, Any], dist_km: float | None = None) -> None:
    dist_str = f" | {dist_km:5.1f} km" if dist_km is not None else ""
    tier_short = {
        "tier_4_field_verified": "VERIF",
        "tier_3_multi_source_active": "AI+SEED",
        "tier_2_ai_detected": "NEW-AI",
        "tier_1_open_satellite_seed": "SEED",
    }.get(s.get("verification_tier", ""), "SITE")
    holders = ", ".join(s.get("matched_holders", [])[:1]) or s.get("license_match_status", "")
    print(
        f"{s['site_id']} [{tier_short:7s}] {s.get('area_ha', 0):6.1f}ha | "
        f"{s.get('state', ''):11s} / {s.get('lga', ''):16s} | "
        f"({s['centroid_lat']:.5f}, {s['centroid_lon']:.5f}){dist_str} | {holders}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ngindex", description="Portable stdlib CLI for NG Surface Extraction Index")
    parser.add_argument("--data-dir", default=os.environ.get("NG_INDEX_DATA_DIR"), help="Local JSON shard directory")
    parser.add_argument("--remote-base", default=DEFAULT_REMOTE_BASE, help="Remote data base URL")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("sync", help="Download latest shards for offline access")
    sub.add_parser("stats", help="Show summary metrics")

    ps = sub.add_parser("search", help="Search detected polygons")
    ps.add_argument("--query", "-q", default="")
    ps.add_argument("--state", default="")
    ps.add_argument("--mineral", default="")
    ps.add_argument("--min-area", type=float, default=0.0)
    ps.add_argument("--active-only", action="store_true")
    ps.add_argument("--unmatched-only", action="store_true")
    ps.add_argument("--limit", type=int, default=20)

    pl = sub.add_parser("licenses", help="Search cadastre registry")
    pl.add_argument("--holder", default="")
    pl.add_argument("--mineral", default="")
    pl.add_argument("--state", default="")
    pl.add_argument("--type", default="", dest="title_type")
    pl.add_argument("--limit", type=int, default=20)

    pn = sub.add_parser("near", help="Find closest polygons to coordinates")
    pn.add_argument("--lat", type=float, required=True)
    pn.add_argument("--lon", type=float, required=True)
    pn.add_argument("--km", type=float, default=40.0)
    pn.add_argument("--limit", type=int, default=20)

    pe = sub.add_parser("export-kml", help="Export standalone KML for a site ID")
    pe.add_argument("--site", required=True)
    pe.add_argument("--out", default="")

    args = parser.parse_args(argv)

    if args.cmd == "sync":
        sync_data(args.remote_base, Path(args.data_dir) if args.data_dir else DEFAULT_CACHE_DIR)
        return 0

    if args.cmd == "stats":
        st = _load_json("stats.json", args.data_dir, args.remote_base)
        print("NG Surface Extraction Index")
        print(f"  Updated:       {st.get('updated_at_utc', '')}")
        print(f"  Sites:         {st.get('total_sites', 0)} ({st.get('total_area_ha', 0):,.1f} ha)")
        print(
            f"  Confirmed:     {st.get('confirmed_sites', 0)} "
            f"(Multi-source: {st.get('multi_source_confirmed_sites', 0)}, AI Leads: {st.get('ai_candidate_leads', 0)})"
        )
        print(f"  Valid Titles:  {st.get('valid_mco_licenses', 0):,} (Priority: {st.get('industrial_priority_licenses', 0):,})")
        print(f"  Sectors Swept: {st.get('lgas_scanned', 0)} / {st.get('lgas_total', 0)}")
        print(f"  ROC-AUC / F1:  {st.get('model_roc_auc')} / {st.get('model_f1')}")
        return 0

    if args.cmd == "search":
        sites = _load_json("sites_index.json", args.data_dir, args.remote_base)
        q_low = args.query.lower()
        st_low = args.state.lower()
        min_low = args.mineral.lower()
        hits = []
        for s in sites:
            if st_low and (s.get("state") or "").lower() != st_low:
                continue
            if float(s.get("area_ha", 0.0)) < args.min_area:
                continue
            if args.active_only and not s.get("is_active"):
                continue
            if args.unmatched_only and s.get("license_match_status") not in {
                "unmatched_off_cadastre",
                "exploration_only_in_lga",
                "revoked_or_expired_match",
            }:
                continue
            if min_low:
                m_blob = f"{s.get('spectral_mineral_class','')} {' '.join(s.get('inferred_commodities',[]))}".lower()
                if min_low not in m_blob:
                    continue
            if q_low:
                blob = f"{s.get('site_id','')} {s.get('name','')} {s.get('state','')} {s.get('lga','')} {' '.join(s.get('matched_holders',[]))}".lower()
                if q_low not in blob:
                    continue
            hits.append(s)
        print(f"Found {len(hits)} matching site(s) (showing {min(len(hits), args.limit)}):")
        for s in hits[: args.limit]:
            _print_site_row(s)
        return 0

    if args.cmd == "licenses":
        lics = _load_json("licenses_registry.json", args.data_dir, args.remote_base)
        h_low = args.holder.lower()
        m_low = args.mineral.lower()
        s_low = args.state.lower()
        t_up = args.title_type.upper()
        hits = []
        for r in lics:
            if s_low and (r.get("s") or "").lower() != s_low:
                continue
            if t_up and (r.get("t") or "").upper() != t_up:
                continue
            if h_low and h_low not in (r.get("h") or "").lower():
                continue
            if m_low and m_low not in (r.get("m") or "").lower() and m_low not in " ".join(r.get("c", [])).lower():
                continue
            hits.append(r)
        print(f"Found {len(hits)} title(s) (showing {min(len(hits), args.limit)}):")
        for r in hits[: args.limit]:
            print(f"{r['id']:12s} [{r['st']:7s}] {r['a']:6.2f} km2 | {r['s']:11s} / {r['l']:16s} | {r['h']} | {r['m']}")
        return 0

    if args.cmd == "near":
        sites = _load_json("sites_index.json", args.data_dir, args.remote_base)
        found = []
        for s in sites:
            d = _haversine_km(args.lat, args.lon, float(s["centroid_lat"]), float(s["centroid_lon"]))
            if d <= args.km:
                found.append((d, s))
        found.sort(key=lambda pair: pair[0])
        print(f"Found {len(found)} site(s) within {args.km:.1f} km of ({args.lat:.4f}, {args.lon:.4f}):")
        for d, s in found[: args.limit]:
            _print_site_row(s, dist_km=d)
        return 0

    if args.cmd == "export-kml":
        gj = _load_json("sites.geojson", args.data_dir, args.remote_base)
        target = next((f for f in gj.get("features", []) if f.get("properties", {}).get("site_id") == args.site), None)
        if not target:
            print(f"ERROR: site '{args.site}' not found.", file=sys.stderr)
            return 1
        kml = _build_single_kml(target)
        out_path = Path(args.out) if args.out else Path(f"{args.site}.kml")
        out_path.write_text(kml, encoding="utf-8")
        print(f"Wrote KML to {out_path.resolve()}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
