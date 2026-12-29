"""Download Nigeria ADM1/ADM2 boundaries and filter open global satellite mining polygons to NGA."""

from __future__ import annotations

import difflib
import json
import logging
import re
import sqlite3
import zipfile
from pathlib import Path
from typing import Any

import httpx
from pyproj import Geod
from shapely import STRtree, wkb
from shapely.geometry import Point, mapping, shape
from shapely.ops import unary_union

from ngindex.config import (
    CACHE_DIR,
    GEOBOUNDARIES_ADM1_API,
    GEOBOUNDARIES_ADM2_API,
    RAW_DIR,
    ZENODO_MERGED_POLYGONS_API,
    ZENODO_ML_READY_API,
    ensure_dirs,
)
from ngindex.ingest.mco_licenses import download_file, normalize_lga_name, normalize_state_name

logger = logging.getLogger(__name__)
GEOD = Geod(ellps="WGS84")
HEADERS = {"User-Agent": "NG-Surface-Index/0.2"}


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
        # Nearest fallback for coastal/border centroids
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
        """Serialize lightweight LGA metadata (without heavy boundary coordinates)."""
        return [
            {k: v for k, v in rec.items() if k not in {"geometry", "norm_key", "state_norm"}}
            for rec in self.lgas
        ]


def _download_zenodo_file(api_url: str, filename_substring: str, dest: Path, force: bool = False) -> Path:
    if dest.exists() and not force:
        return dest
    # Prefer direct /records/{id}/files/{name}?download=1 (avoids Zenodo API /content 504s)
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
            logger.info("Downloading Zenodo file %s (%.1f MB)", f["key"], f.get("size", 0) / 1e6)
            return download_file(url, dest, timeout=240.0)
    raise RuntimeError(f"File matching '{filename_substring}' not found in {api_url}")


def extract_nga_seed_polygons(
    gpkg_path: Path,
    admin_index: NigeriaAdminIndex,
    source_tag: str = "maus_v2_osm",
) -> list[dict[str, Any]]:
    """Read Nigerian mining polygons directly from GeoPackage SQLite table without GDAL/Fiona."""
    conn = sqlite3.connect(str(gpkg_path))
    try:
        cur = conn.cursor()
        tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        table = next((t for t in ("mining_polygons", "global_mining_polygons_v2") if t in tables), None)
        if not table:
            fc_tables = [
                r[0]
                for r in cur.execute("SELECT table_name FROM gpkg_contents WHERE data_type='features'").fetchall()
            ] if "gpkg_contents" in tables else []
            table = fc_tables[0] if fc_tables else None
        if not table:
            logger.warning("No feature table found in %s (tables: %s)", gpkg_path, tables)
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
            rows = cur.execute(
                f'SELECT "{id_col}", \'NGA\', "{geom_col}" FROM "{table}"'
            ).fetchall()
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
        # Extra Nigeria bbox sanity guard if no ISO column existed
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
                },
            }
        )
    return features


def extract_ml_ready_nga_polygons(zip_path: Path, admin_index: NigeriaAdminIndex) -> list[dict[str, Any]]:
    """Extract any Nigerian validated masks from Zenodo 14195737 mining_area_data.zip."""
    if not zip_path.exists():
        return []
    extracted_gpkg = RAW_DIR / "mining_area_data.gpkg"
    with zipfile.ZipFile(zip_path) as zf:
        candidates = [n for n in zf.namelist() if n.endswith(".gpkg")]
        if not candidates:
            return []
        if not extracted_gpkg.exists():
            with zf.open(candidates[0]) as src, extracted_gpkg.open("wb") as dst:
                dst.write(src.read())

    conn = sqlite3.connect(str(extracted_gpkg))
    found: list[dict[str, Any]] = []
    try:
        cur = conn.cursor()
        tables = [
            r[0]
            for r in cur.execute(
                "SELECT table_name FROM gpkg_contents WHERE data_type='features'"
            ).fetchall()
        ]
        for t in tables:
            cols = [c[1] for c in cur.execute(f"PRAGMA table_info('{t}')").fetchall()]
            geom_col = next((c for c in cols if c.lower() in {"geom", "geometry"}), None)
            if not geom_col:
                continue
            select_cols = ", ".join(f'"{c}"' for c in cols)
            for row in cur.execute(f'SELECT {select_cols} FROM "{t}"').fetchall():
                d = dict(zip(cols, row))
                blob = d.get(geom_col)
                if not isinstance(blob, (bytes, bytearray)):
                    continue
                geom = parse_gpkg_geom(bytes(blob))
                if geom is None or geom.is_empty:
                    continue
                c = geom.centroid
                # Rough Nigeria bbox filter first
                if not (2.6 <= c.x <= 14.7 and 4.2 <= c.y <= 13.95):
                    continue
                lga_rec = admin_index.lookup_lga(c.y, c.x)
                area_ha = geodesic_area_ha(geom)
                if area_ha < 0.05:
                    continue
                meta_clean = {k: v for k, v in d.items() if k != geom_col and not isinstance(v, (bytes, bytearray))}
                found.append(
                    {
                        "type": "Feature",
                        "geometry": mapping(geom.simplify(0.00005, preserve_topology=True)),
                        "properties": {
                            "seed_id": f"zenodo_ml:{t}:{meta_clean.get('fid', len(found))}",
                            "source": "zenodo_ml_verified",
                            "state": lga_rec["state_name"] if lga_rec else "",
                            "lga": lga_rec["lga_name"] if lga_rec else "",
                            "centroid_lat": round(c.y, 6),
                            "centroid_lon": round(c.x, 6),
                            "area_ha": area_ha,
                            "mine_type": str(meta_clean.get("mine_type", meta_clean.get("type", ""))),
                            "scale": str(meta_clean.get("scale", "")),
                        },
                    }
                )
    except Exception as exc:
        logger.warning("Could not parse ML-ready GeoPackage %s: %s", extracted_gpkg, exc)
    finally:
        conn.close()
    return found


def ingest_spatial_seeds(force_download: bool = False) -> dict[str, Any]:
    """Download Nigeria boundaries & open satellite mine polygons; write cached GeoJSON."""
    ensure_dirs()
    adm1_path, adm2_path = download_admin_boundaries(force=force_download)
    admin_index = NigeriaAdminIndex(adm1_path, adm2_path)

    source_tag = "maus_v2_osm"
    try:
        gpkg_path = _download_zenodo_file(
            ZENODO_MERGED_POLYGONS_API,
            "global_mining_polygons.gpkg",
            RAW_DIR / "global_mining_polygons.gpkg",
            force=force_download,
        )
    except Exception as exc:
        logger.warning("Zenodo merged polygons failed (%s); falling back to PANGAEA Maus v2 GeoPackage.", exc)
        pangaea_url = "https://download.pangaea.de/dataset/942325/files/global_mining_polygons_v2.gpkg"
        gpkg_path = RAW_DIR / "global_mining_polygons_v2.gpkg"
        if force_download or not gpkg_path.exists():
            download_file(pangaea_url, gpkg_path, timeout=180.0)
        source_tag = "maus_v2"
    maus_osm_features = extract_nga_seed_polygons(gpkg_path, admin_index, source_tag=source_tag)

    ml_features: list[dict[str, Any]] = []
    try:
        ml_zip = _download_zenodo_file(
            ZENODO_ML_READY_API,
            "mining_area_data.zip",
            RAW_DIR / "mining_area_data.zip",
            force=force_download,
        )
        ml_features = extract_ml_ready_nga_polygons(ml_zip, admin_index)
    except Exception as exc:
        logger.warning("Skipping optional ML-ready Zenodo archive: %s", exc)

    # Deduplicate ML features that heavily overlap an existing Maus/OSM polygon
    all_features = list(maus_osm_features)
    if all_features and ml_features:
        base_geoms = [shape(f["geometry"]) for f in all_features]
        tree = STRtree(base_geoms)
        for feat in ml_features:
            g = shape(feat["geometry"])
            hits = tree.query(g)
            overlapped = False
            for h in hits:
                inter = g.intersection(base_geoms[h]).area
                if inter > 0.5 * min(g.area, base_geoms[h].area):
                    all_features[h]["properties"]["source"] = "maus_osm_ml_verified"
                    overlapped = True
                    break
            if not overlapped:
                all_features.append(feat)
    else:
        all_features.extend(ml_features)

    # Write caches
    seed_path = CACHE_DIR / "nigeria_seed_polygons.geojson"
    seed_path.write_text(
        json.dumps({"type": "FeatureCollection", "features": all_features}),
        encoding="utf-8",
    )

    lga_table_path = CACHE_DIR / "nigeria_lgas.json"
    lga_table_path.write_text(json.dumps(admin_index.export_lga_table()), encoding="utf-8")

    # Summary stats
    by_state: dict[str, int] = {}
    for f in all_features:
        st = f["properties"].get("state") or "Unknown"
        by_state[st] = by_state.get(st, 0) + 1

    summary = {
        "adm1_states": len(admin_index.states),
        "adm2_lgas": len(admin_index.lgas),
        "maus_osm_nga_count": len(maus_osm_features),
        "ml_verified_nga_count": len(ml_features),
        "total_seed_polygons": len(all_features),
        "total_seed_area_ha": round(sum(f["properties"]["area_ha"] for f in all_features), 2),
        "top_states": sorted(by_state.items(), key=lambda kv: -kv[1])[:10],
        "seed_path": str(seed_path),
    }
    logger.info("Spatial seed ingestion complete: %s", summary)
    return summary
