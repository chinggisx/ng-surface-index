"""Ingest Nigeria boundaries, multi-source academic mine polygons (Maus v2, Merged OSM, Live 2026 OSM, Ghana IIASA/Tang), and OSM urban/road/farm exclusion masks."""

from __future__ import annotations

import difflib
import hashlib
import json
import logging
import re
import sqlite3
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

import httpx
from pyproj import Geod
from shapely import STRtree, wkb
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box, mapping, shape
from shapely.ops import polygonize, unary_union

from ngindex.config import (
    CACHE_DIR,
    GEOBOUNDARIES_ADM1_API,
    GEOBOUNDARIES_ADM2_API,
    OVERPASS_URLS,
    PANGAEA_MAUS_V2_URL,
    RAW_DIR,
    ZENODO_MERGED_POLYGONS_API,
    ZENODO_ML_READY_API,
    ensure_dirs,
)
from ngindex.ingest.mco_licenses import download_file, normalize_lga_name, normalize_state_name

logger = logging.getLogger(__name__)
GEOD = Geod(ellps="WGS84")
HEADERS = {"User-Agent": "NG-Surface-Index/0.3"}


def parse_gpkg_geom(blob: bytes | None):
    """Decode a GeoPackage binary geometry BLOB into a Shapely geometry without Fiona/GDAL."""
    if not blob or len(blob) < 8 or blob[:2] != b"GP":
        return None
    flags = blob[3]
    env_code = (flags >> 1) & 0x07
    env_len = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}.get(env_code)
    if env_len is None or len(blob) <= 8 + env_len:
        return None
    try:
        return wkb.loads(blob[8 + env_len :])
    except Exception:
        return None


def geodesic_area_ha(geom) -> float:
    """Compute exact WGS84 geodesic polygon area in hectares."""
    if geom is None or geom.is_empty:
        return 0.0
    try:
        area_sqm, _ = GEOD.geometry_area_perimeter(geom)
        return round(abs(area_sqm) / 10000.0, 3)
    except Exception:
        return 0.0


def _norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def _download_geoboundaries(api_url: str, dest: Path, force: bool = False) -> Path:
    if dest.exists() and not force:
        return dest
    meta = httpx.get(api_url, headers=HEADERS, timeout=25.0, follow_redirects=True).json()
    gj_url = meta.get("gjDownloadURL") or meta.get("simplifiedGeometryGeoJSON")
    if not gj_url:
        raise RuntimeError(f"No gjDownloadURL found at {api_url}")
    logger.info("Downloading geoBoundaries: %s", gj_url)
    return download_file(gj_url, dest, timeout=60.0)


def download_admin_boundaries(force: bool = False) -> tuple[Path, Path]:
    """Ensure Nigeria ADM1 (States) and ADM2 (774 LGAs) GeoJSONs are cached."""
    ensure_dirs()
    adm1_path = _download_geoboundaries(GEOBOUNDARIES_ADM1_API, RAW_DIR / "nga_adm1.geojson", force=force)
    adm2_path = _download_geoboundaries(GEOBOUNDARIES_ADM2_API, RAW_DIR / "nga_adm2.geojson", force=force)
    return adm1_path, adm2_path


class NigeriaAdminIndex:
    """Fast spatial + fuzzy name lookup for Nigeria's 37 States (ADM1) and 774 LGAs (ADM2)."""

    def __init__(self, adm1_path: Path, adm2_path: Path) -> None:
        adm1_data = json.loads(adm1_path.read_text(encoding="utf-8"))
        adm2_data = json.loads(adm2_path.read_text(encoding="utf-8"))

        self.states: list[dict[str, Any]] = []
        state_geoms = []
        for f in adm1_data.get("features", []):
            props = f.get("properties", {})
            raw_name = props.get("shapeName", "")
            norm_name = normalize_state_name(raw_name.replace(" State", ""))
            geom = shape(f["geometry"])
            if not geom.is_valid:
                geom = geom.buffer(0)
            self.states.append(
                {
                    "state_id": props.get("shapeID", norm_name),
                    "state_name": norm_name,
                    "norm_key": _norm_key(norm_name),
                    "geometry": geom,
                }
            )
            state_geoms.append(geom)
        self._state_tree = STRtree(state_geoms)

        self.lgas: list[dict[str, Any]] = []
        lga_geoms = []
        self._lga_by_norm: dict[str, list[dict[str, Any]]] = {}
        self._lga_by_state_norm: dict[tuple[str, str], dict[str, Any]] = {}

        for f in adm2_data.get("features", []):
            props = f.get("properties", {})
            lga_name = normalize_lga_name(props.get("shapeName") or "")
            geom = shape(f["geometry"])
            if not geom.is_valid:
                geom = geom.buffer(0)
            centroid = geom.centroid
            state_name = self.lookup_state(centroid.y, centroid.x) or ""
            minx, miny, maxx, maxy = geom.bounds
            rec = {
                "lga_id": props.get("shapeID", f"{state_name}:{lga_name}"),
                "lga_name": lga_name,
                "state_name": state_name,
                "norm_key": _norm_key(lga_name),
                "state_norm": _norm_key(state_name),
                "centroid_lat": round(centroid.y, 5),
                "centroid_lon": round(centroid.x, 5),
                "bbox": [round(minx, 5), round(miny, 5), round(maxx, 5), round(maxy, 5)],
                "area_sqkm": round(geodesic_area_ha(geom) / 100.0, 2),
                "geometry": geom,
            }
            self.lgas.append(rec)
            lga_geoms.append(geom)
            self._lga_by_norm.setdefault(rec["norm_key"], []).append(rec)
            if rec["state_norm"]:
                self._lga_by_state_norm[(rec["state_norm"], rec["norm_key"])] = rec

        self._lga_tree = STRtree(lga_geoms)
        self._lga_norms_by_state: dict[str, list[str]] = {}
        for rec in self.lgas:
            self._lga_norms_by_state.setdefault(rec["state_norm"], []).append(rec["norm_key"])

    def lookup_state(self, lat: float, lon: float) -> str:
        pt = Point(lon, lat)
        for idx in self._state_tree.query(pt):
            if self.states[idx]["geometry"].contains(pt):
                return self.states[idx]["state_name"]
        nearest_idx = self._state_tree.nearest(pt)
        if nearest_idx is not None:
            return self.states[int(nearest_idx)]["state_name"]
        return ""

    def lookup_lga(self, lat: float, lon: float) -> dict[str, Any] | None:
        pt = Point(lon, lat)
        for idx in self._lga_tree.query(pt):
            if self.lgas[idx]["geometry"].contains(pt):
                return self.lgas[idx]
        nearest_idx = self._lga_tree.nearest(pt)
        if nearest_idx is not None:
            return self.lgas[int(nearest_idx)]
        return None

    def match_name(self, state_name: str, lga_name: str) -> dict[str, Any] | None:
        """Resolve an MCO (state, lga) pair to a canonical ADM2 LGA record."""
        s_key = _norm_key(normalize_state_name(state_name))
        l_key = _norm_key(normalize_lga_name(lga_name))
        if not l_key:
            return None

        if s_key and (s_key, l_key) in self._lga_by_state_norm:
            return self._lga_by_state_norm[(s_key, l_key)]

        if s_key and s_key in self._lga_norms_by_state:
            candidates = self._lga_norms_by_state[s_key]
            close = difflib.get_close_matches(l_key, candidates, n=1, cutoff=0.72)
            if close:
                return self._lga_by_state_norm[(s_key, close[0])]

        matches = self._lga_by_norm.get(l_key)
        if matches:
            return matches[0]

        close_all = difflib.get_close_matches(l_key, list(self._lga_by_norm.keys()), n=1, cutoff=0.80)
        if close_all:
            return self._lga_by_norm[close_all[0]][0]
        return None

    def export_lga_table(self) -> list[dict[str, Any]]:
        return [
            {k: v for k, v in rec.items() if k not in {"geometry", "norm_key", "state_norm"}}
            for rec in self.lgas
        ]


def _download_zenodo_file(api_url: str, filename_substring: str, dest: Path, force: bool = False) -> Path:
    if dest.exists() and not force:
        return dest
    rec_match = re.search(r"/records/(\d+)", api_url)
    if rec_match:
        rec_id = rec_match.group(1)
        direct_url = f"https://zenodo.org/records/{rec_id}/files/{filename_substring}?download=1"
        try:
            logger.info("Downloading direct Zenodo URL: %s", direct_url)
            return download_file(direct_url, dest, timeout=240.0)
        except Exception as exc:
            logger.warning("Direct Zenodo URL failed (%s), falling back to API link.", exc)
    meta = httpx.get(api_url, headers=HEADERS, timeout=25.0, follow_redirects=True).json()
    for f in meta.get("files", []):
        if filename_substring in f.get("key", ""):
            url = f["links"]["self"]
            return download_file(url, dest, timeout=240.0)
    raise RuntimeError(f"File matching '{filename_substring}' not found in {api_url}")


def extract_nga_seed_polygons(
    gpkg_path: Path,
    admin_index: NigeriaAdminIndex,
    source_tag: str = "maus_v2_osm",
) -> list[dict[str, Any]]:
    """Read Nigerian mining polygons directly from GeoPackage SQLite table."""
    if not gpkg_path.exists():
        return []
    conn = sqlite3.connect(str(gpkg_path))
    try:
        cur = conn.cursor()
        tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        table = next((t for t in ("mining_polygons", "global_mining_polygons_v2") if t in tables), None)
        if not table:
            fc_tables = (
                [r[0] for r in cur.execute("SELECT table_name FROM gpkg_contents WHERE data_type='features'").fetchall()]
                if "gpkg_contents" in tables
                else []
            )
            table = fc_tables[0] if fc_tables else None
        if not table:
            return []
        cols = [c[1] for c in cur.execute(f'PRAGMA table_info("{table}")').fetchall()]
        iso_col = next((c for c in cols if c.lower() in {"isoa3", "iso3_code", "iso3"}), None)
        geom_col = next((c for c in cols if c.lower() in {"geom", "geometry"}), "geom")
        id_col = next((c for c in cols if c.lower() in {"id", "fid"}), cols[0])
        if iso_col:
            rows = cur.execute(
                f'SELECT "{id_col}", "{iso_col}", "{geom_col}" FROM "{table}" WHERE UPPER("{iso_col}") = \'NGA\''
            ).fetchall()
        else:
            rows = cur.execute(f'SELECT "{id_col}", \'NGA\', "{geom_col}" FROM "{table}"').fetchall()
    finally:
        conn.close()

    features: list[dict[str, Any]] = []
    for row_id, isoa3, geom_blob in rows:
        geom = parse_gpkg_geom(geom_blob)
        if geom is None or geom.is_empty:
            continue
        if not geom.is_valid:
            geom = geom.buffer(0)
        if geom.is_empty:
            continue
        centroid = geom.centroid
        if not (2.6 <= centroid.x <= 14.75 and 4.2 <= centroid.y <= 13.95):
            continue
        area_ha = geodesic_area_ha(geom)
        if area_ha < 0.05:
            continue
        lga_rec = admin_index.lookup_lga(centroid.y, centroid.x)
        simplified = geom.simplify(0.00005, preserve_topology=True)
        if simplified.is_empty:
            simplified = geom
        features.append(
            {
                "type": "Feature",
                "geometry": mapping(simplified),
                "properties": {
                    "seed_id": f"{source_tag}:{row_id}",
                    "source": source_tag,
                    "isoa3": str(isoa3),
                    "state": lga_rec["state_name"] if lga_rec else "",
                    "lga": lga_rec["lga_name"] if lga_rec else "",
                    "centroid_lat": round(centroid.y, 6),
                    "centroid_lon": round(centroid.x, 6),
                    "area_ha": area_ha,
                    "site_label": "",
                    "resource_tag": "",
                },
            }
        )
    return features


def fetch_live_osm_nigeria_quarries(
    admin_index: NigeriaAdminIndex,
    force: bool = False,
) -> list[dict[str, Any]]:
    """Fetch all live 2026 OpenStreetMap quarry/mine polygons in Nigeria (stripping personal contact tags)."""
    cache_json = RAW_DIR / "osm_nigeria_quarries_2026.json"
    if force or not cache_json.exists():
        query = """
[out:json][timeout:60];
area["ISO3166-1"="NG"]->.ng;
(
  way["landuse"="quarry"](area.ng);
  relation["landuse"="quarry"](area.ng);
  way["industrial"="mine"](area.ng);
  relation["industrial"="mine"](area.ng);
  way["man_made"~"mineshaft|adit|tailings_pond"](area.ng);
);
out tags center geom;
"""
        for host in OVERPASS_URLS:
            try:
                resp = httpx.post(host, data={"data": query}, headers=HEADERS, timeout=65.0)
                if resp.status_code == 200 and resp.json().get("elements") is not None:
                    cache_json.write_text(resp.text, encoding="utf-8")
                    break
            except Exception as exc:
                logger.warning("Overpass quarry query failed on %s: %s", host, exc)

    if not cache_json.exists():
        return []

    raw = json.loads(cache_json.read_text(encoding="utf-8"))
    features: list[dict[str, Any]] = []
    for el in raw.get("elements", []):
        tags = el.get("tags") or {}
        # Skip explicitly abandoned sites if marked abandoned/disused
        if tags.get("abandoned") == "yes" or tags.get("disused") == "yes":
            continue
        geom = None
        if el.get("type") == "way" and el.get("geometry"):
            pts = [(float(pt["lon"]), float(pt["lat"])) for pt in el["geometry"]]
            if len(pts) >= 4:
                if pts[0] != pts[-1]:
                    pts.append(pts[0])
                poly = Polygon(pts)
                geom = poly if poly.is_valid else poly.buffer(0)
        elif el.get("type") == "relation" and el.get("members"):
            outer_lines = []
            for m in el["members"]:
                if m.get("role") in ("outer", "") and m.get("geometry"):
                    pts = [(float(pt["lon"]), float(pt["lat"])) for pt in m["geometry"]]
                    if len(pts) >= 2:
                        outer_lines.append(LineString(pts))
            if outer_lines:
                polys = list(polygonize(unary_union(outer_lines)))
                if polys:
                    geom = unary_union(polys)
                    if not geom.is_valid:
                        geom = geom.buffer(0)

        if geom is None or geom.is_empty:
            continue
        area_ha = geodesic_area_ha(geom)
        if area_ha < 0.10:
            continue
        c = geom.centroid
        if not (2.6 <= c.x <= 14.75 and 4.2 <= c.y <= 13.95):
            continue
        lga_rec = admin_index.lookup_lga(c.y, c.x)
        # Strip any phone/email/website PII, keep only generic facility/resource name
        raw_name = str(tags.get("name") or tags.get("operator") or "").strip()
        if "@" in raw_name or re.search(r"\d{7,}", raw_name):
            raw_name = ""
        resource = str(tags.get("resource") or tags.get("mineral") or "").strip().lower()

        features.append(
            {
                "type": "Feature",
                "geometry": mapping(geom.simplify(0.00005, preserve_topology=True)),
                "properties": {
                    "seed_id": f"osm_2026:{el['type']}_{el['id']}",
                    "source": "osm_2026_quarry",
                    "isoa3": "NGA",
                    "state": lga_rec["state_name"] if lga_rec else "",
                    "lga": lga_rec["lga_name"] if lga_rec else "",
                    "centroid_lat": round(c.y, 6),
                    "centroid_lon": round(c.x, 6),
                    "area_ha": area_ha,
                    "site_label": raw_name[:80],
                    "resource_tag": resource[:40],
                },
            }
        )
    logger.info("Extracted %d live 2026 OpenStreetMap quarry/mine polygons in Nigeria", len(features))
    return features


def extract_west_africa_ghana_reference_mines(zip_path: Path) -> list[dict[str, Any]]:
    """Extract manually verified Ghanaian / West African artisanal & industrial mine masks from IIASA Zenodo 14195737."""
    if not zip_path.exists():
        return []
    extracted_gpkg = RAW_DIR / "mining_area_data.gpkg"
    if not extracted_gpkg.exists():
        with zipfile.ZipFile(zip_path) as zf:
            candidates = [n for n in zf.namelist() if n.endswith(".gpkg")]
            if not candidates:
                return []
            with zf.open(candidates[0]) as src, extracted_gpkg.open("wb") as dst:
                dst.write(src.read())

    conn = sqlite3.connect(str(extracted_gpkg))
    out: list[dict[str, Any]] = []
    try:
        cur = conn.cursor()
        tile_meta: dict[Any, tuple[str, str, float, float]] = {}
        for tid, mt1, mt2, blob in cur.execute("SELECT tile_id, minetype1, minetype2, geom FROM tiles").fetchall():
            g = parse_gpkg_geom(blob)
            if g is None:
                continue
            cx, cy = g.centroid.x, g.centroid.y
            # West Africa forest & savanna belt (Ghana / Cote d'Ivoire / Nigeria latitude band)
            if -4.5 <= cx <= 15.0 and 4.5 <= cy <= 13.5:
                tile_meta[tid] = (str(mt1 or ""), str(mt2 or ""), cx, cy)

        if not tile_meta:
            return []

        for fid, tid, blob in cur.execute("SELECT fid, tile_id, geom FROM preferred_polygons").fetchall():
            if tid not in tile_meta:
                continue
            g = parse_gpkg_geom(blob)
            if g is None or g.is_empty:
                continue
            if not g.is_valid:
                g = g.buffer(0)
            area_ha = geodesic_area_ha(g)
            if area_ha < 0.3:
                continue
            mt1, mt2, _tx, _ty = tile_meta[tid]
            c = g.centroid
            out.append(
                {
                    "type": "Feature",
                    "geometry": mapping(g.simplify(0.00005, preserve_topology=True)),
                    "properties": {
                        "seed_id": f"iiasa_waf:{tid}:{fid}",
                        "tile_id": tid,
                        "mine_type": mt1,
                        "scale": mt2,
                        "centroid_lat": round(c.y, 6),
                        "centroid_lon": round(c.x, 6),
                        "area_ha": area_ha,
                    },
                }
            )
    finally:
        conn.close()

    cache_out = CACHE_DIR / "west_africa_reference_mines.geojson"
    cache_out.write_text(json.dumps({"type": "FeatureCollection", "features": out}), encoding="utf-8")
    logger.info("Extracted %d verified Ghanaian/West-African mine polygons across %d IIASA tiles", len(out), len({f['properties']['tile_id'] for f in out}))
    return out


_OVERPASS_LOCK = threading.Lock()
_LAST_OVERPASS_TS = 0.0
_LOCAL_OSM_LOCK = threading.Lock()
_LOCAL_OSM_LOADED = False
_LOCAL_OSM_GEOMS: list[Any] = []
_LOCAL_OSM_TREE: STRtree | None = None


def _ensure_local_osm_exclusion_index() -> tuple[list[Any], STRtree | None]:
    """Load local Geofabrik OSM exclusion GeoParquet into an in-memory STRtree if present."""
    global _LOCAL_OSM_LOADED, _LOCAL_OSM_GEOMS, _LOCAL_OSM_TREE
    if _LOCAL_OSM_LOADED:
        return _LOCAL_OSM_GEOMS, _LOCAL_OSM_TREE
    with _LOCAL_OSM_LOCK:
        if _LOCAL_OSM_LOADED:
            return _LOCAL_OSM_GEOMS, _LOCAL_OSM_TREE
        candidates = [
            CACHE_DIR / "nigeria_osm_exclusion.parquet",
            CACHE_DIR.parent / "labels" / "nigeria_osm_exclusion.parquet",
            CACHE_DIR.parent / "osm" / "nigeria_osm_exclusion.parquet",
        ]
        pq_path = next((p for p in candidates if p.exists() and p.stat().st_size > 1000), None)
        if pq_path is not None:
            try:
                import pyarrow.parquet as pq

                tbl = pq.read_table(pq_path)
                geom_col = next((c for c in ("geometry", "wkb", "geom") if c in tbl.column_names), None)
                if geom_col is not None:
                    geoms: list[Any] = []
                    for val in tbl[geom_col].to_pylist():
                        if not val:
                            continue
                        g = wkb.loads(val) if isinstance(val, (bytes, bytearray)) else None
                        if g is not None and not g.is_empty:
                            geoms.append(g)
                    if geoms:
                        _LOCAL_OSM_GEOMS = geoms
                        _LOCAL_OSM_TREE = STRtree(geoms)
                        logger.info("Loaded %d local OSM exclusion geometries from %s", len(geoms), pq_path)
            except Exception as exc:
                logger.warning("Failed loading local OSM exclusion GeoParquet %s: %s", pq_path, exc)
        _LOCAL_OSM_LOADED = True
        return _LOCAL_OSM_GEOMS, _LOCAL_OSM_TREE


def _query_osm_exclusion_dir(
    bbox_wgs84: tuple[float, float, float, float],
    only_roads: bool = False,
) -> list[Any] | None:
    """Memory-safe bbox query across multi-layer GeoParquet dir (NGINDEX_OSM_EXCLUSION_DIR) via PyArrow pushdown."""
    import os

    dir_env = os.environ.get("NGINDEX_OSM_EXCLUSION_DIR", "").strip()
    if not dir_env:
        return None
    osm_dir = Path(dir_env).expanduser()
    if not osm_dir.is_dir():
        return None

    import pyarrow.dataset as ds

    min_lon, min_lat, max_lon, max_lat = bbox_wgs84
    bb_poly = box(min_lon, min_lat, max_lon, max_lat)
    geoms: list[Any] = []
    if only_roads:
        pq_files = sorted(p for p in osm_dir.glob("*.parquet") if "road" in p.stem.lower())
    else:
        # Query residential, buildings, and roads_buffered layers (skip point-only places layer)
        pq_files = sorted(
            p for p in osm_dir.glob("*.parquet") if "place" not in p.stem.lower()
        )
    if not pq_files:
        return [] if only_roads else None

    for pq_path in pq_files:
        try:
            dataset = ds.dataset(str(pq_path), format="parquet")
            names = set(dataset.schema.names)
            geom_col = next((c for c in ("geometry", "wkb", "geom") if c in names), None)
            if geom_col is None:
                continue
            filt = None
            if {"xmin", "ymin", "xmax", "ymax"}.issubset(names):
                filt = (
                    (ds.field("xmax") >= min_lon)
                    & (ds.field("xmin") <= max_lon)
                    & (ds.field("ymax") >= min_lat)
                    & (ds.field("ymin") <= max_lat)
                )
            elif {"minx", "miny", "maxx", "maxy"}.issubset(names):
                filt = (
                    (ds.field("maxx") >= min_lon)
                    & (ds.field("minx") <= max_lon)
                    & (ds.field("maxy") >= min_lat)
                    & (ds.field("miny") <= max_lat)
                )
            elif "bbox" in names:
                # GeoParquet 1.1 struct bbox column
                try:
                    filt = (
                        (ds.field(("bbox", "xmax")) >= min_lon)
                        & (ds.field(("bbox", "xmin")) <= max_lon)
                        & (ds.field(("bbox", "ymax")) >= min_lat)
                        & (ds.field(("bbox", "ymin")) <= max_lat)
                    )
                except Exception:
                    filt = None

            tbl = dataset.to_table(columns=[geom_col], filter=filt) if filt is not None else dataset.to_table(columns=[geom_col])
            for val in tbl[geom_col].to_pylist():
                if not val:
                    continue
                g = wkb.loads(val) if isinstance(val, (bytes, bytearray)) else None
                if g is not None and not g.is_empty and g.intersects(bb_poly):
                    geoms.append(g)
        except Exception as exc:
            logger.debug("OSM GeoParquet layer %s query failed: %s", pq_path.name, exc)
    return geoms


def fetch_osm_road_geoms(bbox_wgs84: tuple[float, float, float, float]) -> list[Any]:
    """Fetch buffered OSM road geometries inside bbox from NGINDEX_OSM_EXCLUSION_DIR (*road*.parquet)."""
    road_geoms = _query_osm_exclusion_dir(bbox_wgs84, only_roads=True)
    return road_geoms if road_geoms is not None else []


def fetch_osm_exclusion_geoms(bbox_wgs84: tuple[float, float, float, float]) -> list[Any]:
    """Fetch OSM residential estates, commercial zones, buildings, farmland, and roads inside bbox to veto false positives."""
    global _LAST_OVERPASS_TS
    dir_geoms = _query_osm_exclusion_dir(bbox_wgs84, only_roads=False)
    if dir_geoms is not None:
        return dir_geoms

    local_geoms, local_tree = _ensure_local_osm_exclusion_index()
    if local_tree is not None and local_geoms:
        bb_poly = box(*bbox_wgs84)
        idxs = local_tree.query(bb_poly)
        return [local_geoms[int(i)] for i in idxs]

    min_lon, min_lat, max_lon, max_lat = bbox_wgs84
    bb_str = f"{min_lat:.4f},{min_lon:.4f},{max_lat:.4f},{max_lon:.4f}"
    cache_dir = CACHE_DIR / "osm_excl"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{hashlib.md5(bb_str.encode('utf-8')).hexdigest()}.json"

    elements: list[dict[str, Any]] | None = None
    if cache_file.exists():
        try:
            elements = json.loads(cache_file.read_text(encoding="utf-8")).get("elements", [])
        except Exception:
            elements = None

    if elements is None:
        query = f"""
[out:json][timeout:25];
(
  way["landuse"~"residential|commercial|retail|industrial|farmland|farmyard|institutional|military|cemetery|recreation_ground"]({bb_str});
  way["building"]({bb_str});
  way["aeroway"]({bb_str});
  way["highway"~"motorway|trunk|primary|secondary|tertiary|residential|unclassified"]({bb_str});
);
out tags geom;
"""
        with _OVERPASS_LOCK:
            # Double-check cache inside lock
            if cache_file.exists():
                try:
                    elements = json.loads(cache_file.read_text(encoding="utf-8")).get("elements", [])
                except Exception:
                    elements = None
            if elements is None:
                for host in OVERPASS_URLS:
                    wait_s = 1.35 - (time.monotonic() - _LAST_OVERPASS_TS)
                    if wait_s > 0:
                        time.sleep(wait_s)
                    try:
                        _LAST_OVERPASS_TS = time.monotonic()
                        resp = httpx.post(host, data={"data": query}, headers=HEADERS, timeout=28.0)
                        if resp.status_code == 429:
                            time.sleep(2.5)
                            continue
                        if resp.status_code != 200:
                            continue
                        payload = resp.json()
                        elements = payload.get("elements", [])
                        cache_file.write_text(json.dumps({"elements": elements}), encoding="utf-8")
                        break
                    except Exception as exc:
                        logger.debug("OSM exclusion query skipped on %s: %s", host, exc)

    if not elements:
        return []

    geoms: list[Any] = []
    for el in elements:
        tags = el.get("tags") or {}
        if tags.get("landuse") == "quarry" or tags.get("industrial") == "mine":
            continue
        pts = [(float(p["lon"]), float(p["lat"])) for p in (el.get("geometry") or [])]
        if len(pts) < 2:
            continue
        if "highway" in tags:
            geoms.append(LineString(pts).buffer(0.00032))
        elif len(pts) >= 4:
            if pts[0] != pts[-1]:
                pts.append(pts[0])
            poly = Polygon(pts)
            g = poly if poly.is_valid else poly.buffer(0)
            if not g.is_empty:
                geoms.append(g.buffer(0.00018) if "building" in tags else g)
    return geoms


def ingest_spatial_seeds(force_download: bool = False) -> dict[str, Any]:
    """Download & fuse Nigeria boundaries + Maus v2 + Merged Maus-OSM + Live 2026 OSM + Ghana IIASA reference masks."""
    ensure_dirs()
    adm1_path, adm2_path = download_admin_boundaries(force=force_download)
    admin_index = NigeriaAdminIndex(adm1_path, adm2_path)

    # Source 1: Zenodo 7307210 (Maus v2 + historical OSM merged GeoPackage)
    merged_features: list[dict[str, Any]] = []
    try:
        gpkg_merged = _download_zenodo_file(
            ZENODO_MERGED_POLYGONS_API,
            "global_mining_polygons.gpkg",
            RAW_DIR / "global_mining_polygons.gpkg",
            force=force_download,
        )
        merged_features = extract_nga_seed_polygons(gpkg_merged, admin_index, source_tag="maus_osm_academic")
    except Exception as exc:
        logger.warning("Zenodo 7307210 unavailable: %s", exc)

    # Source 2: PANGAEA 942325 (Maus et al. 2022 FINEPRINT v2 direct academic polygons)
    pangaea_path = RAW_DIR / "global_mining_polygons_v2.gpkg"
    if force_download or not pangaea_path.exists():
        try:
            download_file(PANGAEA_MAUS_V2_URL, pangaea_path, timeout=180.0)
        except Exception as exc:
            logger.warning("PANGAEA Maus v2 download skipped: %s", exc)
    maus_v2_features = extract_nga_seed_polygons(pangaea_path, admin_index, source_tag="maus_v2_fineprint")

    # Source 3: Live 2026 OpenStreetMap Nigeria quarries & industrial mines
    osm_2026_features = fetch_live_osm_nigeria_quarries(admin_index, force=force_download)

    # Source 4: IIASA / Jasansky et al. 2024 manually verified Ghanaian/West-African ML masks
    waf_ref_features: list[dict[str, Any]] = []
    try:
        ml_zip = _download_zenodo_file(
            ZENODO_ML_READY_API,
            "mining_area_data.zip",
            RAW_DIR / "mining_area_data.zip",
            force=force_download,
        )
        waf_ref_features = extract_west_africa_ghana_reference_mines(ml_zip)
    except Exception as exc:
        logger.warning("Skipping IIASA ML-ready reference archive: %s", exc)

    # Spatial fusion & deduplication of Nigerian seed sources (preserving richest metadata & multi-source corroboration!)
    all_features: list[dict[str, Any]] = []
    kept_geoms: list[Any] = []

    for src_list in (maus_v2_features, merged_features, osm_2026_features):
        for feat in src_list:
            g = shape(feat["geometry"])
            if g.is_empty:
                continue
            dup_idx = None
            if kept_geoms:
                for idx, kg in enumerate(kept_geoms):
                    if g.intersects(kg):
                        inter = g.intersection(kg).area
                        if inter > 0.30 * min(g.area, kg.area):
                            dup_idx = idx
                            break
            if dup_idx is not None:
                existing_p = all_features[dup_idx]["properties"]
                sources = set(existing_p.get("corroborated_sources", [existing_p["source"]]))
                sources.add(feat["properties"]["source"])
                existing_p["corroborated_sources"] = sorted(sources)
                existing_p["source_count"] = len(sources)
                if len(sources) >= 2:
                    existing_p["source"] = "multi_academic_osm_verified"
                if not existing_p.get("site_label") and feat["properties"].get("site_label"):
                    existing_p["site_label"] = feat["properties"]["site_label"]
                if not existing_p.get("resource_tag") and feat["properties"].get("resource_tag"):
                    existing_p["resource_tag"] = feat["properties"]["resource_tag"]
                # Keep larger/more complete union footprint if similar complex
                u_geom = unary_union([kept_geoms[dup_idx], g]).simplify(0.00005, preserve_topology=True)
                if not u_geom.is_empty:
                    kept_geoms[dup_idx] = u_geom
                    all_features[dup_idx]["geometry"] = mapping(u_geom)
                    all_features[dup_idx]["properties"]["area_ha"] = geodesic_area_ha(u_geom)
            else:
                feat["properties"]["corroborated_sources"] = [feat["properties"]["source"]]
                feat["properties"]["source_count"] = 1
                all_features.append(feat)
                kept_geoms.append(g)

    seed_path = CACHE_DIR / "nigeria_seed_polygons.geojson"
    seed_path.write_text(
        json.dumps({"type": "FeatureCollection", "features": all_features}),
        encoding="utf-8",
    )

    lga_table_path = CACHE_DIR / "nigeria_lgas.json"
    lga_table_path.write_text(json.dumps(admin_index.export_lga_table()), encoding="utf-8")

    by_state: dict[str, int] = {}
    for f in all_features:
        st = f["properties"].get("state") or "Unknown"
        by_state[st] = by_state.get(st, 0) + 1

    summary = {
        "adm1_states": len(admin_index.states),
        "adm2_lgas": len(admin_index.lgas),
        "maus_v2_count": len(maus_v2_features),
        "maus_osm_merged_count": len(merged_features),
        "live_osm_2026_count": len(osm_2026_features),
        "ghana_waf_ml_reference_polygons": len(waf_ref_features),
        "total_fused_nigeria_seed_polygons": len(all_features),
        "multi_source_corroborated_seeds": sum(1 for f in all_features if f["properties"].get("source_count", 1) >= 2),
        "total_seed_area_ha": round(sum(f["properties"]["area_ha"] for f in all_features), 2),
        "top_states": sorted(by_state.items(), key=lambda kv: -kv[1])[:12],
        "seed_path": str(seed_path),
    }
    logger.info("Multi-source spatial seed fusion complete: %s", summary)
    return summary
