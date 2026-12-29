"""FastAPI server exposing surface extraction index, cadastre search, and KML/GeoJSON exports."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ngindex.config import DOCS_DATA_DIR, DOCS_DIR, SQLITE_PATH
from ngindex.spatial.db import connect_db
from ngindex.spatial.export_targets import render_kml_document

app = FastAPI(
    title="NG Surface Extraction Index API",
    version="0.2.0",
)


class VerificationInput(BaseModel):
    site_id: str
    observer: str = Field(default="operator", max_length=100)
    method: str = Field(default="imagery_review", max_length=60)
    verified_active: bool = True
    observed_mineral: str = Field(default="", max_length=120)
    notes: str = Field(default="", max_length=1000)


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/v1/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "ng-surface-index"}


@app.get("/api/v1/stats")
def get_stats() -> dict[str, Any]:
    return _read_json(DOCS_DATA_DIR / "stats.json", {"total_sites": 0, "total_mco_licenses": 0})


@app.get("/api/v1/sites")
def search_sites(
    q: str = Query(default=""),
    state: str = Query(default=""),
    tier: str = Query(default=""),
    spectral_class: str = Query(default=""),
    match_status: str = Query(default=""),
    min_area_ha: float = Query(default=0.0, ge=0.0),
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, Any]:
    sites = _read_json(DOCS_DATA_DIR / "sites_index.json", [])
    q_low = q.strip().lower()
    st_low = state.strip().lower()
    out = []
    for s in sites:
        if st_low and (s.get("state") or "").lower() != st_low:
            continue
        if tier and s.get("verification_tier") != tier:
            continue
        if spectral_class and s.get("spectral_mineral_class") != spectral_class:
            continue
        if match_status and s.get("license_match_status") != match_status:
            continue
        if float(s.get("area_ha", 0.0)) < min_area_ha:
            continue
        if q_low:
            blob = " ".join(
                [
                    s.get("site_id", ""),
                    s.get("name", ""),
                    s.get("state", ""),
                    s.get("lga", ""),
                    " ".join(s.get("inferred_commodities", [])),
                    " ".join(s.get("matched_holders", [])),
                    " ".join(s.get("matched_license_codes", [])),
                ]
            ).lower()
            if q_low not in blob:
                continue
        out.append(s)
    return {"total": len(out), "items": out[:limit]}


@app.get("/api/v1/licenses")
def search_licenses(
    q: str = Query(default=""),
    state: str = Query(default=""),
    title_type: str = Query(default=""),
    commodity: str = Query(default=""),
    status: str = Query(default=""),
    industrial_only: bool = Query(default=False),
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, Any]:
    lics = _read_json(DOCS_DATA_DIR / "licenses_registry.json", [])
    q_low = q.strip().lower()
    st_low = state.strip().lower()
    comm_low = commodity.strip().lower()
    out = []
    for r in lics:
        if st_low and (r.get("s") or "").lower() != st_low:
            continue
        if title_type and r.get("t") != title_type.upper():
            continue
        if status and r.get("st") != status.lower():
            continue
        if industrial_only and not r.get("p"):
            continue
        if comm_low and comm_low not in " ".join(r.get("c", [])).lower() and comm_low not in (r.get("m") or "").lower():
            continue
        if q_low:
            blob = f"{r.get('id','')} {r.get('h','')} {r.get('m','')} {r.get('s','')} {r.get('l','')}".lower()
            if q_low not in blob:
                continue
        out.append(r)
    return {"total": len(out), "items": out[:limit]}


@app.get("/api/v1/priority-targets")
def get_priority_targets(fmt: str = Query(default="geojson")) -> Any:
    if fmt == "kml":
        kml_path = DOCS_DATA_DIR / "priority_targets_top100.kml"
        if not kml_path.exists():
            raise HTTPException(status_code=404, detail="Target KML not generated yet")
        return FileResponse(kml_path, media_type="application/vnd.google-earth.kml+xml", filename="priority_targets_top100.kml")
    return _read_json(DOCS_DATA_DIR / "priority_targets_top100.geojson", {"type": "FeatureCollection", "features": []})


@app.get("/api/v1/priority-targets/{site_id}.kml", response_class=PlainTextResponse)
def get_single_site_kml(site_id: str) -> PlainTextResponse:
    gj = _read_json(DOCS_DATA_DIR / "sites.geojson", {"features": []})
    for f in gj.get("features", []):
        p = f.get("properties", {})
        if p.get("site_id") == site_id:
            site = dict(p)
            site["geometry"] = f.get("geometry")
            kml = render_kml_document([site], doc_name=f"NG Target {site_id}")
            return PlainTextResponse(
                content=kml,
                media_type="application/vnd.google-earth.kml+xml",
                headers={"Content-Disposition": f'attachment; filename="{site_id}.kml"'},
            )
    raise HTTPException(status_code=404, detail=f"Site '{site_id}' not found")


@app.post("/api/v1/verify")
def record_verification(obs: VerificationInput) -> dict[str, Any]:
    conn = connect_db(SQLITE_PATH)
    try:
        row = conn.execute("SELECT site_id FROM mining_sites WHERE site_id = ?", (obs.site_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"Site '{obs.site_id}' not found")
        now_iso = datetime.now(timezone.utc).isoformat()
        conn.execute(
            """
            INSERT INTO verification_logs
            (site_id, observer, method, verified_active, observed_mineral, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (obs.site_id, obs.observer, obs.method, 1 if obs.verified_active else 0, obs.observed_mineral, obs.notes, now_iso),
        )
        conn.execute(
            "UPDATE mining_sites SET verification_tier = 'tier_4_field_verified', is_active = ?, last_observed = ? WHERE site_id = ?",
            (1 if obs.verified_active else 0, now_iso[:10], obs.site_id),
        )
        conn.commit()
    finally:
        conn.close()
    return {"status": "recorded", "site_id": obs.site_id, "new_tier": "tier_4_field_verified"}


if DOCS_DIR.exists():
    app.mount("/", StaticFiles(directory=str(DOCS_DIR), html=True), name="static")
