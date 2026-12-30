"""64-dimensional 10 m Geospatial Foundation Model Embeddings reader (AlphaEarth Foundations COGs + Earth Index STAC)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import logging
import os
import threading
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pyarrow.parquet as pq
from pyproj import Transformer

from ngindex.satellite.sentinel2_cog import configure_gdal_proxy_env

configure_gdal_proxy_env()
os.environ.setdefault("CPL_VSIL_CURL_CACHE_SIZE", "134217728")

import rasterio
from rasterio.windows import Window

from ngindex.config import (
    AEF_INDEX_PARQUET_URL,
    CACHE_DIR,
    RAW_DIR,
    SOURCE_COOP_HTTPS_PREFIX,
    SOURCE_COOP_S3_PREFIX,
    ensure_dirs,
)

logger = logging.getLogger(__name__)

AEF_EMBEDDING_DIMS = 64
AEF_FEATURE_NAMES: tuple[str, ...] = tuple(f"emb_{i:02d}" for i in range(AEF_EMBEDDING_DIMS))
_BAND_GROUPS: tuple[list[int], ...] = tuple(list(range(i, min(65, i + 8))) for i in range(1, 65, 8))

_CACHED_INDEX_ROWS: list[dict[str, Any]] | None = None
_INDEX_LOCK = threading.Lock()
_META_CACHE: dict[tuple[str, int | None], tuple[Any, int, int]] = {}
_META_LOCK = threading.Lock()


def _ensure_aef_index() -> list[dict[str, Any]]:
    """Download & cache the 5 MB global AlphaEarth Foundations STAC-GeoParquet index filtered to West Africa."""
    global _CACHED_INDEX_ROWS
    if _CACHED_INDEX_ROWS is not None:
        return _CACHED_INDEX_ROWS

    with _INDEX_LOCK:
        if _CACHED_INDEX_ROWS is not None:
            return _CACHED_INDEX_ROWS
        ensure_dirs()
        idx_path = RAW_DIR / "aef_index_stac_geoparquet.parquet"
        if not idx_path.exists() or idx_path.stat().st_size < 100_000:
            logger.info("Downloading AlphaEarth Foundations 10 m embedding index (%s)", AEF_INDEX_PARQUET_URL)
            with httpx.stream("GET", AEF_INDEX_PARQUET_URL, timeout=45.0, follow_redirects=True) as resp:
                resp.raise_for_status()
                tmp = idx_path.with_name(f"aef_index_{threading.get_ident()}.parquet.tmp")
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_bytes(65536):
                        fh.write(chunk)
                tmp.replace(idx_path)

        tbl = pq.read_table(idx_path, columns=["id", "proj:epsg", "datetime", "assets", "bbox"])
        cols = tbl.to_pydict()
        rows: list[dict[str, Any]] = []
        # Filter to West Africa (Ghana + Nigeria: lon -5..16, lat 3..15) so lookups take <0.1 ms
        for i in range(tbl.num_rows):
            bb = cols["bbox"][i]
            if bb["xmax"] < -5.0 or bb["xmin"] > 16.0 or bb["ymax"] < 3.0 or bb["ymin"] > 15.0:
                continue
            dt_str = str(cols["datetime"][i])[:10]
            year = int(dt_str[:4]) if dt_str[:4].isdigit() else 0
            if year < 2023:
                continue
            s3_href = cols["assets"][i]["data"]["href"]
            https_href = s3_href.replace(SOURCE_COOP_S3_PREFIX, SOURCE_COOP_HTTPS_PREFIX)
            raw_epsg = str(cols["proj:epsg"][i]).upper().replace("EPSG:", "").strip()
            if not raw_epsg.isdigit():
                continue
            rows.append(
                {
                    "id": cols["id"][i],
                    "year": year,
                    "epsg": int(raw_epsg),
                    "xmin": float(bb["xmin"]),
                    "ymin": float(bb["ymin"]),
                    "xmax": float(bb["xmax"]),
                    "ymax": float(bb["ymax"]),
                    "href": https_href,
                }
            )
        _CACHED_INDEX_ROWS = rows
        logger.info("Loaded %d West-African 10 m foundation embedding COG index entries", len(rows))
        return rows


def dequantize_aef_int8(raw: np.ndarray, nodata: int = -128) -> tuple[np.ndarray, np.ndarray]:
    """Dequantize signed-square int8 AEF embeddings (64, H, W) -> unit-norm float32 in [-1, 1] + valid mask."""
    valid = ~(raw == nodata).all(axis=0)
    x = raw.astype(np.float32)
    emb = np.sign(x) * ((np.abs(x) / 127.5) ** 2)
    emb[:, ~valid] = 0.0
    norms = np.linalg.norm(emb, axis=0, keepdims=True)
    emb = np.where(norms > 1e-5, emb / np.maximum(norms, 1e-5), 0.0).astype(np.float32)
    return emb, valid


def _get_cog_meta(href: str, ovr_level: int | None) -> tuple[Any, int, int]:
    key = (href, ovr_level)
    with _META_LOCK:
        cached = _META_CACHE.get(key)
    if cached is not None:
        return cached
    open_kwargs = {"OVERVIEW_LEVEL": ovr_level} if ovr_level is not None else {}
    with rasterio.open(href, **open_kwargs) as src:
        meta = (src.transform, src.width, src.height)
    with _META_LOCK:
        _META_CACHE[key] = meta
    return meta


def _read_64band_window_parallel(
    href: str,
    win: Window,
    out_hw: tuple[int, int],
    ovr_level: int | None,
) -> np.ndarray:
    """Read all 64 band-interleaved ZSTD planes concurrently across 8 handles (~12x faster than sequential GDAL)."""
    h_sub, w_sub = out_hw
    open_kwargs = {"OVERVIEW_LEVEL": ovr_level} if ovr_level is not None else {}
    out = np.full((AEF_EMBEDDING_DIMS, h_sub, w_sub), -128, dtype=np.int8)

    def _read_group(bands: list[int]) -> tuple[list[int], np.ndarray]:
        with rasterio.open(href, **open_kwargs) as src:
            chunk = src.read(bands, window=win, out_shape=(len(bands), h_sub, w_sub))
        return bands, chunk

    with ThreadPoolExecutor(max_workers=8) as pool:
        for bands, chunk in pool.map(_read_group, _BAND_GROUPS):
            for idx, b in enumerate(bands):
                out[b - 1] = chunk[idx]
    return out


def _aef_chip_cache_path(
    bbox_wgs84: tuple[float, float, float, float],
    target_crs: str,
    target_shape: tuple[int, int],
    preferred_year: int,
    cache_dir: Path | None = None,
) -> Path:
    key_str = (
        f"v1|{[round(float(x), 5) for x in bbox_wgs84]}|"
        f"{target_crs.upper()}|{int(target_shape[0])}x{int(target_shape[1])}|{int(preferred_year)}"
    )
    digest = hashlib.sha256(key_str.encode("utf-8")).hexdigest()[:24]
    root = cache_dir if cache_dir is not None else (CACHE_DIR / "aef_chips")
    return root / f"aef_{digest}.npz"


def fetch_foundation_embeddings_for_grid(
    bbox_wgs84: tuple[float, float, float, float],
    target_crs: str,
    target_shape: tuple[int, int],
    preferred_year: int = 2025,
    use_cache: bool = True,
    cache_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Fetch 64-dim AlphaEarth foundation embeddings co-registered to (H, W) in target_crs (with disk cache).

    Automatically uses OVERVIEW_LEVEL=0 (native 20 m overview, 1.000 correlation) when grid spacing >= 18 m,
    handles bottom-up AEF COGs (`T.e > 0`), and reads 64 ZSTD band planes in parallel.
    """
    configure_gdal_proxy_env()
    cache_enabled = use_cache and os.environ.get("NGINDEX_DISABLE_CHIP_CACHE", "0").strip() not in {"1", "true", "yes"}
    cache_path = _aef_chip_cache_path(bbox_wgs84, target_crs, target_shape, preferred_year, cache_dir=cache_dir)
    if cache_enabled and cache_path.exists():
        try:
            with np.load(cache_path, allow_pickle=False) as data:
                raw_cached = np.array(data["raw_mosaic"], dtype=np.int8)
            if raw_cached.shape == (AEF_EMBEDDING_DIMS, int(target_shape[0]), int(target_shape[1])):
                emb, valid = dequantize_aef_int8(raw_cached)
                if float(valid.mean()) >= 0.15:
                    return emb, valid
        except Exception as exc:
            logger.debug("Ignoring corrupt AEF cache %s: %s", cache_path.name, exc)

    rows = _ensure_aef_index()
    min_lon, min_lat, max_lon, max_lat = bbox_wgs84
    hits = [
        r
        for r in rows
        if r["xmax"] > min_lon and r["xmin"] < max_lon and r["ymax"] > min_lat and r["ymin"] < max_lat
    ]
    if not hits:
        return None

    years = sorted({r["year"] for r in hits}, reverse=True)
    chosen_year = next((y for y in years if y <= preferred_year), years[0])
    year_hits = [r for r in hits if r["year"] == chosen_year]

    target_epsg = int(target_crs.split(":")[-1]) if "EPSG:" in target_crs.upper() else None
    same_crs_hits = [r for r in year_hits if r["epsg"] == target_epsg] if target_epsg else []
    use_hits = same_crs_hits if same_crs_hits else year_hits
    chosen_epsg = use_hits[0]["epsg"]
    use_hits = [r for r in use_hits if r["epsg"] == chosen_epsg]

    to_cog_crs = Transformer.from_crs("EPSG:4326", f"EPSG:{chosen_epsg}", always_xy=True)
    xs, ys = to_cog_crs.transform(
        [min_lon, max_lon, min_lon, max_lon],
        [min_lat, min_lat, max_lat, max_lat],
    )
    left, right = min(xs), max(xs)
    bottom, top = min(ys), max(ys)

    h_out, w_out = target_shape
    raw_mosaic = np.full((AEF_EMBEDDING_DIMS, h_out, w_out), -128, dtype=np.int8)
    res_x = (right - left) / max(1, w_out)
    res_y = (top - bottom) / max(1, h_out)
    ovr_level = 0 if min(res_x, res_y) >= 18.0 else None

    for rec in use_hits[:4]:
        try:
            t, src_w, src_h = _get_cog_meta(rec["href"], ovr_level)
            if t.e > 0:
                f_left, f_bottom = t.c, t.f
                f_right, f_top = t.c + src_w * t.a, t.f + src_h * t.e
                il, ib = max(left, f_left), max(bottom, f_bottom)
                ir, it = min(right, f_right), min(top, f_top)
                if il >= ir or ib >= it:
                    continue
                r0 = max(0, min(h_out, int(round((top - it) / res_y))))
                r1 = max(0, min(h_out, int(round((top - ib) / res_y))))
                c0 = max(0, min(w_out, int(round((il - left) / res_x))))
                c1 = max(0, min(w_out, int(round((ir - left) / res_x))))
                if r1 <= r0 or c1 <= c0:
                    continue
                win = Window(
                    (il - t.c) / t.a,
                    (ib - t.f) / t.e,
                    (ir - il) / t.a,
                    (it - ib) / t.e,
                )
                data = _read_64band_window_parallel(rec["href"], win, (r1 - r0, c1 - c0), ovr_level)
                flipped = np.flip(data, axis=1)
                mask_fill = (raw_mosaic[:, r0:r1, c0:c1] == -128).all(axis=0)
                raw_mosaic[:, r0:r1, c0:c1][:, mask_fill] = flipped[:, mask_fill]
            else:
                f_left, f_top = t.c, t.f
                f_right, f_bottom = t.c + src_w * t.a, t.f + src_h * t.e
                il, ib = max(left, f_left), max(bottom, f_bottom)
                ir, it = min(right, f_right), min(top, f_top)
                if il >= ir or ib >= it:
                    continue
                r0 = max(0, min(h_out, int(round((top - it) / res_y))))
                r1 = max(0, min(h_out, int(round((top - ib) / res_y))))
                c0 = max(0, min(w_out, int(round((il - left) / res_x))))
                c1 = max(0, min(w_out, int(round((ir - left) / res_x))))
                if r1 <= r0 or c1 <= c0:
                    continue
                win = rasterio.windows.from_bounds(il, ib, ir, it, transform=t)
                data = _read_64band_window_parallel(rec["href"], win, (r1 - r0, c1 - c0), ovr_level)
                mask_fill = (raw_mosaic[:, r0:r1, c0:c1] == -128).all(axis=0)
                raw_mosaic[:, r0:r1, c0:c1][:, mask_fill] = data[:, mask_fill]
        except Exception as exc:
            logger.debug("AEF COG read failed for %s: %s", rec["id"], exc)

    emb, valid = dequantize_aef_int8(raw_mosaic)
    if float(valid.mean()) < 0.15:
        return None
    if cache_enabled:
        try:
            ensure_dirs()
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_name(f"{cache_path.stem}_{threading.get_ident()}.tmp.npz")
            np.savez_compressed(tmp, raw_mosaic=raw_mosaic)
            tmp.replace(cache_path)
        except Exception as exc:
            logger.debug("Failed writing AEF cache %s: %s", cache_path.name, exc)
    return emb, valid
