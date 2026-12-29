"""Priority target exporter generating valid KML, GeoJSON, and CSV files."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from ngindex.config import DOCS_DATA_DIR, ensure_dirs


def build_site_kml_placemarks(site: dict[str, Any]) -> str:
    """Return KML Folder snippet containing target centroid point and perimeter polygon."""
    sid = escape(site["site_id"])
    name = escape(site["name"])
    desc = escape(
        f"ID: {site['site_id']}\n"
        f"Location: {site.get('lga', '')}, {site.get('state', '')}\n"
        f"Area: {site.get('area_ha', 0)} ha\n"
        f"Tier: {site.get('verification_tier', '')}\n"
        f"Signature: {site.get('spectral_mineral_class', '')}\n"
        f"Activity Score: {site.get('activity_score', 0)}\n"
        f"2021-2026 Cleared: {site.get('expansion_2021_2026_pct', 0)}%\n"
        f"Cadastre Status: {site.get('license_match_status', '')}\n"
        f"Titles: {', '.join(site.get('matched_license_codes', [])) or 'None'}\n"
        f"Holders: {', '.join(site.get('matched_holders', [])) or 'Unknown'}\n"
        f"Priority: {site.get('priority_score', 0)}/100"
    )

    lat = float(site["centroid_lat"])
    lon = float(site["centroid_lon"])

    geom = site.get("geometry") or {}
    ring_coords: list[tuple[float, float]] = []
    if geom.get("type") == "Polygon" and geom.get("coordinates"):
        ring_coords = [(float(p[0]), float(p[1])) for p in geom["coordinates"][0]]
    elif geom.get("type") == "MultiPolygon" and geom.get("coordinates"):
        rings = [poly[0] for poly in geom["coordinates"] if poly and poly[0]]
        if rings:
            largest = max(rings, key=len)
            ring_coords = [(float(p[0]), float(p[1])) for p in largest]

    poly_kml = ""
    if len(ring_coords) >= 3:
        coord_str = " ".join(f"{x:.5f},{y:.5f},0" for x, y in ring_coords)
        poly_kml = f"""
      <Placemark>
        <name>{sid} Perimeter</name>
        <description>{desc}</description>
        <styleUrl>#ngPoly</styleUrl>
        <Polygon>
          <outerBoundaryIs><LinearRing><coordinates>{coord_str}</coordinates></LinearRing></outerBoundaryIs>
        </Polygon>
      </Placemark>"""

    return f"""
    <Folder>
      <name>{sid} — {name}</name>
      <Placemark>
        <name>{sid} (P{site.get('priority_score', 0)})</name>
        <description>{desc}</description>
        <styleUrl>#ngPin</styleUrl>
        <Point><coordinates>{lon:.5f},{lat:.5f},0</coordinates></Point>
      </Placemark>{poly_kml}
    </Folder>"""


def render_kml_document(sites: list[dict[str, Any]], doc_name: str = "NG Surface Index — Priority Targets") -> str:
    body = "\n".join(build_site_kml_placemarks(s) for s in sites)
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
  <Document>
    <name>{escape(doc_name)}</name>
    <description>Automated Sentinel-2 L2A surface extraction polygons and cadastre cross-references.</description>
    <Style id="ngPoly">
      <LineStyle><color>ff344ed9</color><width>2.5</width></LineStyle>
      <PolyStyle><color>44344ed9</color></PolyStyle>
    </Style>
    <Style id="ngPin">
      <IconStyle>
        <color>ff344ed9</color>
        <scale>1.1</scale>
      </IconStyle>
    </Style>{body}
  </Document>
</kml>
"""


def export_priority_targets(
    sites: list[dict[str, Any]],
    top_n: int = 100,
    out_dir: Path = DOCS_DATA_DIR,
) -> dict[str, str]:
    """Export top-priority sites as GeoJSON, KML, and CSV."""
    ensure_dirs()
    out_dir.mkdir(parents=True, exist_ok=True)
    top_sites = sorted(sites, key=lambda s: (-s["priority_score"], -s["area_ha"]))[:top_n]

    gj_path = out_dir / "priority_targets_top100.geojson"
    gj = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": s["geometry"],
                "properties": {k: v for k, v in s.items() if k not in {"geometry", "matched_license_details"}},
            }
            for s in top_sites
        ],
    }
    gj_path.write_text(json.dumps(gj, separators=(",", ":")), encoding="utf-8")

    kml_path = out_dir / "priority_targets_top100.kml"
    kml_path.write_text(render_kml_document(top_sites), encoding="utf-8")

    csv_path = out_dir / "priority_targets_top100.csv"
    fieldnames = [
        "site_id",
        "priority_score",
        "state",
        "lga",
        "centroid_lat",
        "centroid_lon",
        "area_ha",
        "verification_tier",
        "spectral_mineral_class",
        "activity_score",
        "expansion_2021_2026_pct",
        "license_match_status",
        "match_confidence",
        "match_basis",
        "candidate_pool_size",
        "cu_count_est",
        "matched_license_codes",
        "matched_holders",
        "last_observed",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for s in top_sites:
            writer.writerow(
                {
                    "site_id": s["site_id"],
                    "priority_score": s["priority_score"],
                    "state": s["state"],
                    "lga": s["lga"],
                    "centroid_lat": s["centroid_lat"],
                    "centroid_lon": s["centroid_lon"],
                    "area_ha": s["area_ha"],
                    "verification_tier": s["verification_tier"],
                    "spectral_mineral_class": s["spectral_mineral_class"],
                    "activity_score": s["activity_score"],
                    "expansion_2021_2026_pct": s.get("expansion_2021_2026_pct", 0.0),
                    "license_match_status": s["license_match_status"],
                    "match_confidence": round(float(s.get("match_confidence", 0.0)), 3),
                    "match_basis": s.get("match_basis", "none"),
                    "candidate_pool_size": int(s.get("candidate_pool_size", 0)),
                    "cu_count_est": int(s.get("cu_count_est", 0)),
                    "matched_license_codes": ";".join(s.get("matched_license_codes", [])),
                    "matched_holders": ";".join(s.get("matched_holders", [])),
                    "last_observed": s.get("last_observed", ""),
                }
            )

    return {
        "geojson": str(gj_path),
        "kml": str(kml_path),
        "csv": str(csv_path),
        "count": str(len(top_sites)),
    }
