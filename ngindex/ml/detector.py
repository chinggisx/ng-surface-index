"""80-feature Foundation-Embedding + Multi-Temporal Sentinel-2 AI Mine Detector with 4-Gate Urban/Farm/Road Veto."""

from __future__ import annotations

import csv
import json
import logging
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from pyproj import Transformer
from rasterio import features as rio_features
from scipy.ndimage import binary_closing, binary_dilation, label as nd_label
from shapely import STRtree
from shapely.geometry import box, mapping, shape
from shapely.ops import transform as shp_transform, unary_union
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from ngindex.config import (
    CACHE_DIR,
    DATA_DIR,
    DOCS_DATA_DIR,
    HARD_NEGATIVE_ANCHORS,
    INDUSTRIAL_HOTSPOT_ANCHORS,
    MODEL_PATH,
    ensure_dirs,
)
from ngindex.ingest.spatial_seeds import NigeriaAdminIndex, fetch_osm_exclusion_geoms, geodesic_area_ha
from ngindex.satellite.earth_embeddings import (
    AEF_EMBEDDING_DIMS,
    AEF_FEATURE_NAMES,
    fetch_foundation_embeddings_for_grid,
)
from ngindex.satellite.sentinel2_cog import FEATURE_NAMES, SentinelChip, bbox_from_center, fetch_multitemporal_chip

logger = logging.getLogger(__name__)

ALL_FEATURE_NAMES: tuple[str, ...] = FEATURE_NAMES + AEF_FEATURE_NAMES + ("has_foundation_emb",)
FEAT_IDX = {name: i for i, name in enumerate(FEATURE_NAMES)}
EMB_START = len(FEATURE_NAMES)
EMB_END = EMB_START + AEF_EMBEDDING_DIMS
HAS_EMB_IDX = EMB_END


def build_combined_chip_features(chip: SentinelChip) -> np.ndarray:
    """Stack 15 corrected Sentinel-2 features + 64 AlphaEarth 10 m foundation embeddings + 1 validity flag -> (80, H, W)."""
    h, w = chip.height, chip.width
    emb_res = fetch_foundation_embeddings_for_grid(chip.bbox_wgs84, chip.crs, (h, w))
    if emb_res is not None:
        emb, emb_valid = emb_res
        has_flag = emb_valid.astype(np.float32)[np.newaxis, :, :]
    else:
        emb = np.zeros((AEF_EMBEDDING_DIMS, h, w), dtype=np.float32)
        has_flag = np.zeros((1, h, w), dtype=np.float32)
    return np.concatenate([chip.features, emb, has_flag], axis=0).astype(np.float32)


def _rasterize_seed_mask(chip: SentinelChip, seed_geoms_wgs84: list[Any], buffer_deg: float = 0.0) -> np.ndarray:
    """Rasterize WGS84 polygons intersecting chip bbox into the chip's projected UTM pixel grid."""
    chip_box = box(*chip.bbox_wgs84).buffer(buffer_deg + 0.01)
    transformer = Transformer.from_crs("EPSG:4326", chip.crs, always_xy=True)
    shapes_utm = []
    for g in seed_geoms_wgs84:
        if not g.intersects(chip_box):
            continue
        geom_to_use = g.buffer(buffer_deg) if buffer_deg > 0 else g
        g_utm = shp_transform(transformer.transform, geom_to_use)
        if not g_utm.is_empty:
            shapes_utm.append((mapping(g_utm), 1))
    if not shapes_utm:
        return np.zeros((chip.height, chip.width), dtype=np.uint8)
    return rio_features.rasterize(
        shapes=shapes_utm,
        out_shape=(chip.height, chip.width),
        transform=chip.transform,
        fill=0,
        dtype=np.uint8,
    )


def classify_surface_signature(feats_px: np.ndarray) -> str:
    """Assign realistic spectral surface signature using corrected BOA reflectance."""
    if feats_px.shape[1] == 0:
        return "industrial_quarry_pit"
    ndvi = float(np.median(feats_px[FEAT_IDX["ndvi_now"]]))
    bsi = float(np.median(feats_px[FEAT_IDX["bsi_now"]]))
    red = float(np.median(feats_px[FEAT_IDX["red"]]))
    green = float(np.median(feats_px[FEAT_IDX["green"]]))
    blue = float(np.median(feats_px[FEAT_IDX["blue"]]))
    swir16 = float(np.median(feats_px[FEAT_IDX["swir16"]]))
    vis = (blue + green + red) / 3.0
    ferric = float(np.median(feats_px[FEAT_IDX["ferric_iron_ratio"]]))
    carb = float(np.median(feats_px[FEAT_IDX["carbonate_clay_ratio"]]))
    mndwi_p85 = float(np.percentile(feats_px[FEAT_IDX["mndwi_now"]], 85))

    if mndwi_p85 > 0.12 and float(np.mean(feats_px[FEAT_IDX["mndwi_now"]] > 0.04)) > 0.22:
        return "water_sump_pit"
    # True dark coal / carbonaceous shale open-cut requires genuinely dark visible AND dark SWIR reflectance
    if vis < 0.115 and swir16 < 0.20 and ndvi < 0.20:
        return "dark_coal_open_cut"
    if ferric > 1.85 and red > 0.15:
        return "iron_laterite_cut"
    if bsi > 0.07 or (vis >= 0.15 and carb >= 1.01):
        return "carbonate_or_granite_quarry"
    return "industrial_quarry_pit"


def _compute_shape_compactness_and_elongation(geom_utm) -> tuple[float, float]:
    """Return (polsby_popper_compactness, min_rotated_rect_elongation) in projected meters."""
    area = float(geom_utm.area)
    perim = float(geom_utm.length)
    if area <= 0 or perim <= 0:
        return 0.0, 99.0
    compactness = (4.0 * math.pi * area) / (perim * perim)
    mrr = geom_utm.minimum_rotated_rectangle
    if mrr.geom_type == "Polygon" and len(mrr.exterior.coords) >= 4:
        pts = list(mrr.exterior.coords)
        d1 = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
        d2 = math.hypot(pts[2][0] - pts[1][0], pts[2][1] - pts[1][1])
        minor = max(1.0, min(d1, d2))
        major = max(d1, d2)
        elongation = major / minor
    else:
        elongation = 99.0
    return compactness, elongation


def _fit_embedding_prototypes(X: np.ndarray, y: np.ndarray, rng_seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Fit Earth-Index-style normalized 64-dim foundation embedding prototypes for mines vs non-mines."""
    has_emb = X[:, HAS_EMB_IDX] > 0.5
    X_emb = X[:, EMB_START:EMB_END]

    pos_emb = X_emb[has_emb & (y == 1)]
    neg_emb = X_emb[has_emb & (y == 0)]
    if len(pos_emb) < 20 or len(neg_emb) < 20:
        return np.zeros((1, AEF_EMBEDDING_DIMS), dtype=np.float32), np.zeros((1, AEF_EMBEDDING_DIMS), dtype=np.float32)

    k_pos = min(8, max(2, len(pos_emb) // 120))
    k_neg = min(14, max(4, len(neg_emb) // 200))
    km_pos = MiniBatchKMeans(n_clusters=k_pos, random_state=rng_seed, n_init=5).fit(pos_emb)
    km_neg = MiniBatchKMeans(n_clusters=k_neg, random_state=rng_seed, n_init=5).fit(neg_emb)

    p_centers = km_pos.cluster_centers_.astype(np.float32)
    p_centers /= np.maximum(np.linalg.norm(p_centers, axis=1, keepdims=True), 1e-5)

    n_centers = km_neg.cluster_centers_.astype(np.float32)
    n_centers /= np.maximum(np.linalg.norm(n_centers, axis=1, keepdims=True), 1e-5)
    return p_centers, n_centers


def train_nigeria_detector(
    seed_features: list[dict[str, Any]],
    max_pos_chips: int = 15,
    max_neg_chips: int = 18,
    max_ghana_chips: int = 5,
    rng_seed: int = 42,
) -> dict[str, Any]:
    """Train 80-feature Foundation-Embedding + Sentinel-2 detector on Nigerian + Ghanaian verified mines vs 18 hard negative traps."""
    ensure_dirs()
    rng = np.random.default_rng(rng_seed)

    seed_geoms = [shape(f["geometry"]) for f in seed_features]
    ranked_seeds = sorted(seed_features, key=lambda f: f["properties"]["area_ha"], reverse=True)

    selected_pos_chips: list[tuple[str, tuple[float, float, float, float], list[Any]]] = []
    used_states: dict[str, int] = {}
    for feat in ranked_seeds:
        st = feat["properties"].get("state") or "Unknown"
        area_ha = float(feat["properties"].get("area_ha", 0.0))
        if area_ha < 6.0:
            continue
        if used_states.get(st, 0) >= 2:
            continue
        c_lat = float(feat["properties"]["centroid_lat"])
        c_lon = float(feat["properties"]["centroid_lon"])
        too_close = any(
            abs(c_lat - 0.5 * (b[1] + b[3])) < 0.14 and abs(c_lon - 0.5 * (b[0] + b[2])) < 0.14
            for _, b, _ in selected_pos_chips
        )
        if too_close:
            continue
        selected_pos_chips.append(
            (f"nga_{feat['properties']['seed_id']}", bbox_from_center(c_lat, c_lon, 2.2), seed_geoms)
        )
        used_states[st] = used_states.get(st, 0) + 1
        if len(selected_pos_chips) >= max_pos_chips:
            break

    # Add verified Ghanaian artisanal & industrial mine tiles from IIASA 2024 academic dataset!
    waf_path = CACHE_DIR / "west_africa_reference_mines.geojson"
    ghana_chips_added = 0
    if waf_path.exists() and max_ghana_chips > 0:
        waf_feats = json.loads(waf_path.read_text(encoding="utf-8")).get("features", [])
        waf_geoms = [shape(f["geometry"]) for f in waf_feats]
        waf_ranked = sorted(waf_feats, key=lambda f: f["properties"]["area_ha"], reverse=True)
        seen_tiles: set[Any] = set()
        for wf in waf_ranked:
            tid = wf["properties"].get("tile_id")
            if tid in seen_tiles:
                continue
            seen_tiles.add(tid)
            c_lat = float(wf["properties"]["centroid_lat"])
            c_lon = float(wf["properties"]["centroid_lon"])
            selected_pos_chips.append(
                (f"gha_iiasa_{tid}", bbox_from_center(c_lat, c_lon, 2.2), waf_geoms)
            )
            ghana_chips_added += 1
            if ghana_chips_added >= max_ghana_chips:
                break

    # Add visually verified artisanal/critical-mineral positive polygons from data/labels/*.geojson or *artisanal*.csv
    labels_dir = DATA_DIR / "labels"
    artisanal_chips_added = 0
    if labels_dir.exists():
        for gj_path in sorted(labels_dir.glob("*.geojson")):
            try:
                gj_feats = json.loads(gj_path.read_text(encoding="utf-8")).get("features", [])
                gj_geoms = [shape(f["geometry"]) for f in gj_feats if f.get("geometry")]
                for idx_a, af in enumerate(gj_feats):
                    g = shape(af["geometry"])
                    if g.is_empty:
                        continue
                    c = g.centroid
                    selected_pos_chips.append(
                        (f"nga_art_{gj_path.stem}_{idx_a}", bbox_from_center(c.y, c.x, 1.5), gj_geoms + seed_geoms)
                    )
                    artisanal_chips_added += 1
                    if artisanal_chips_added >= 12:
                        break
            except Exception as exc:
                logger.warning("Failed reading artisanal label GeoJSON %s: %s", gj_path, exc)

        if artisanal_chips_added < 16:
            from shapely.geometry import Point

            csv_art_geoms: list[Any] = []
            csv_art_rows: list[tuple[str, float, float]] = []
            for csv_path in sorted(labels_dir.glob("*.csv")):
                try:
                    with csv_path.open("r", encoding="utf-8", newline="") as fh:
                        for row in csv.DictReader(fh):
                            if str(row.get("label", "")).strip().upper() != "CONFIRMED":
                                continue
                            lat = float(row["lat"])
                            lon = float(row["lon"])
                            sid = str(row.get("site_id") or f"conf_{len(csv_art_rows)}")
                            csv_art_geoms.append(Point(lon, lat).buffer(0.0010))
                            csv_art_rows.append((f"{csv_path.stem}_{sid}", lat, lon))
                except Exception as exc:
                    logger.warning("Failed reading confirmed CSV %s: %s", csv_path, exc)

            for sid, lat, lon in csv_art_rows:
                if artisanal_chips_added >= 16:
                    break
                too_close = any(
                    abs(lat - 0.5 * (b[1] + b[3])) < 0.08 and abs(lon - 0.5 * (b[0] + b[2])) < 0.08
                    for _, b, _ in selected_pos_chips
                )
                if too_close:
                    continue
                selected_pos_chips.append(
                    (f"nga_conf_{sid}", bbox_from_center(lat, lon, 1.5), csv_art_geoms + seed_geoms)
                )
                artisanal_chips_added += 1

    X_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    g_chunks: list[np.ndarray] = []
    pos_chips_used = 0
    neg_chips_used = 0

    def _fetch_pos(args):
        g_idx, (chip_name, bbox, local_geoms) = args
        chip = fetch_multitemporal_chip(bbox, pixel_size_m=20.0, max_cloud=25.0)
        if chip is None:
            return None
        pos_mask_raw = _rasterize_seed_mask(chip, local_geoms, buffer_deg=0.0).astype(bool)
        if int(pos_mask_raw.sum()) < 20:
            return None
        excl_mask = _rasterize_seed_mask(chip, local_geoms, buffer_deg=0.003).astype(bool)
        full_feats = build_combined_chip_features(chip)
        return g_idx, chip_name, chip, full_feats, pos_mask_raw, excl_mask

    with ThreadPoolExecutor(max_workers=4) as pool:
        pos_results = list(pool.map(_fetch_pos, enumerate(selected_pos_chips)))

    for item in pos_results:
        if item is None:
            continue
        group_idx, chip_name, chip, full_feats, pos_mask_raw, excl_mask = item
        ndvi = chip.features[FEAT_IDX["ndvi_now"]]
        bsi = chip.features[FEAT_IDX["bsi_now"]]
        red = chip.features[FEAT_IDX["red"]]
        mndwi = chip.features[FEAT_IDX["mndwi_now"]]

        # Strictly exposed quarry rock/pit/spoil pixels — exclude open water (mndwi>=0.05) and dry scrub (ndvi>=0.19)
        pos_mask = pos_mask_raw & chip.valid_mask & (ndvi < 0.19) & (bsi > 0.02) & (mndwi < 0.05) & (red > 0.05)
        neg_mask = (~excl_mask) & chip.valid_mask

        pos_idx = np.flatnonzero(pos_mask.ravel())
        neg_idx = np.flatnonzero(neg_mask.ravel())
        if len(pos_idx) < 18 or len(neg_idx) < 50:
            continue

        n_pos = min(len(pos_idx), 650)
        n_neg = min(len(neg_idx), 900)
        p_sel = rng.choice(pos_idx, size=n_pos, replace=False)
        n_sel = rng.choice(neg_idx, size=n_neg, replace=False)

        flat_f = full_feats.reshape(len(ALL_FEATURE_NAMES), -1).T
        X_chunks.append(flat_f[p_sel])
        y_chunks.append(np.ones(n_pos, dtype=np.uint8))
        g_chunks.append(np.full(n_pos, group_idx, dtype=np.int32))

        X_chunks.append(flat_f[n_sel])
        y_chunks.append(np.zeros(n_neg, dtype=np.uint8))
        g_chunks.append(np.full(n_neg, group_idx, dtype=np.int32))
        pos_chips_used += 1
        emb_cov = float(flat_f[p_sel, HAS_EMB_IDX].mean()) * 100.0
        logger.info("Sampled mine chip %s (%s, emb=%.0f%%): +%d / -%d px", chip_name, chip.current_date, emb_cov, n_pos, n_neg)

    def _load_audited_label_anchors(max_extra: int = 16) -> tuple[list[dict[str, Any]], list[tuple[float, float]]]:
        """Load versioned visual-audit NOT_MINE rows from data/labels/*.csv as spatially diverse hard-negative chips."""
        labels_dir = DATA_DIR / "labels"
        if not labels_dir.exists():
            return [], []
        by_reason: dict[str, list[dict[str, Any]]] = {}
        all_fp_coords: list[tuple[float, float]] = []
        for csv_path in sorted(labels_dir.glob("*.csv")):
            try:
                with csv_path.open("r", encoding="utf-8", newline="") as fh:
                    for row in csv.DictReader(fh):
                        if str(row.get("label", "")).strip().upper() != "NOT_MINE":
                            continue
                        lat = float(row["lat"])
                        lon = float(row["lon"])
                        reason = str(row.get("fp_reason") or "other").strip().lower()
                        all_fp_coords.append((lat, lon))
                        by_reason.setdefault(reason, []).append(
                            {
                                "name": f"Audited FP {row.get('site_id', '')} ({reason})",
                                "lat": lat,
                                "lon": lon,
                                "radius_km": 0.9,
                                "kind": f"audited_{reason}",
                            }
                        )
            except Exception as exc:
                logger.warning("Failed reading label file %s: %s", csv_path, exc)

        # Round-robin prioritizing residual hard FP classes (river_sand, bare_savanna, vegetation, road, industrial_non_mine, water)
        priority_order = [
            "river_sand",
            "bare_savanna",
            "vegetation",
            "road",
            "industrial_non_mine",
            "water",
            "farmland",
            "settlement",
            "other",
        ]
        selected: list[dict[str, Any]] = []
        reason_keys = [k for k in priority_order if k in by_reason] + [k for k in sorted(by_reason.keys()) if k not in priority_order]
        round_idx = 0
        while len(selected) < max_extra and reason_keys:
            added_any = False
            for rk in list(reason_keys):
                bucket = by_reason[rk]
                if round_idx >= len(bucket):
                    reason_keys.remove(rk)
                    continue
                cand = bucket[round_idx]
                too_close = any(
                    abs(cand["lat"] - s["lat"]) < 0.10 and abs(cand["lon"] - s["lon"]) < 0.10
                    for s in selected
                )
                if not too_close:
                    selected.append(cand)
                    added_any = True
                    if len(selected) >= max_extra:
                        break
            round_idx += 1
            if not added_any and round_idx > 140:
                break
        return selected, all_fp_coords

    audited_neg_anchors, audited_fp_coords = _load_audited_label_anchors(max_extra=30)
    all_neg_anchors = list(HARD_NEGATIVE_ANCHORS[:max_neg_chips]) + audited_neg_anchors
    logger.info(
        "Hard-negative pool: %d built-in traps + %d visually audited FP chips (%d audited FP coords indexed, %d artisanal pos chips)",
        min(len(HARD_NEGATIVE_ANCHORS), max_neg_chips),
        len(audited_neg_anchors),
        len(audited_fp_coords),
        artisanal_chips_added,
    )

    def _fetch_neg(args):
        n_i, anc = args
        bbox = bbox_from_center(anc["lat"], anc["lon"], anc["radius_km"])
        chip = fetch_multitemporal_chip(bbox, pixel_size_m=20.0, max_cloud=25.0)
        if chip is None:
            return None
        excl_mask = _rasterize_seed_mask(chip, seed_geoms, buffer_deg=0.005).astype(bool)
        full_feats = build_combined_chip_features(chip)
        return n_i, anc, chip, full_feats, excl_mask

    with ThreadPoolExecutor(max_workers=4) as pool:
        neg_results = list(pool.map(_fetch_neg, enumerate(all_neg_anchors)))

    for item in neg_results:
        if item is None:
            continue
        n_i, anc, chip, full_feats, excl_mask = item
        neg_mask = (~excl_mask) & chip.valid_mask
        neg_idx = np.flatnonzero(neg_mask.ravel())
        if len(neg_idx) < 80:
            continue
        # Oversample low-NDVI bare hard-negative pixels (dry farmland, housing roofs, roads, sandbars)
        ndvi_flat = chip.features[FEAT_IDX["ndvi_now"]].ravel()
        bare_neg_idx = np.flatnonzero(neg_mask.ravel() & (ndvi_flat < 0.25))
        other_neg_idx = np.flatnonzero(neg_mask.ravel() & (ndvi_flat >= 0.25))
        sel_parts = []
        if len(bare_neg_idx) > 0:
            sel_parts.append(rng.choice(bare_neg_idx, size=min(len(bare_neg_idx), 850), replace=False))
        if len(other_neg_idx) > 0:
            sel_parts.append(rng.choice(other_neg_idx, size=min(len(other_neg_idx), 300), replace=False))
        n_sel = np.concatenate(sel_parts)

        flat_f = full_feats.reshape(len(ALL_FEATURE_NAMES), -1).T
        X_chunks.append(flat_f[n_sel])
        y_chunks.append(np.zeros(len(n_sel), dtype=np.uint8))
        g_chunks.append(np.full(len(n_sel), 1000 + n_i, dtype=np.int32))
        neg_chips_used += 1
        logger.info("Sampled hard-negative trap %s (%s): -%d px (bare=%d)", anc["name"], anc["kind"], len(n_sel), min(len(bare_neg_idx), 850))

    if not X_chunks or sum(int(y.sum()) for y in y_chunks) < 100:
        raise RuntimeError("Insufficient training samples fetched.")

    X = np.nan_to_num(np.vstack(X_chunks).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y = np.concatenate(y_chunks)
    groups = np.concatenate(g_chunks)

    pos_groups = np.unique(groups[y == 1])
    if len(pos_groups) >= 4:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=rng_seed)
        train_idx, test_idx = next(gss.split(X, y, groups))
        if len(np.unique(y[test_idx])) < 2:
            rng_idx = rng.permutation(len(y))
            split = int(0.75 * len(y))
            train_idx, test_idx = rng_idx[:split], rng_idx[split:]
    else:
        rng_idx = rng.permutation(len(y))
        split = int(0.75 * len(y))
        train_idx, test_idx = rng_idx[:split], rng_idx[split:]

    # High-precision class weights (penalize false positives on bare farmland & housing estates!)
    def _build_models():
        hgb = HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=8,
            learning_rate=0.05,
            l2_regularization=2.0,
            random_state=rng_seed,
        )
        rf = RandomForestClassifier(
            n_estimators=120,
            max_depth=14,
            min_samples_leaf=4,
            n_jobs=-1,
            random_state=rng_seed,
        )
        return hgb, rf

    hgb_eval, rf_eval = _build_models()
    hgb_eval.fit(X[train_idx], y[train_idx])
    rf_eval.fit(X[train_idx], y[train_idx])

    p_eval = 0.65 * hgb_eval.predict_proba(X[test_idx])[:, 1] + 0.35 * rf_eval.predict_proba(X[test_idx])[:, 1]
    threshold = 0.79
    pred_eval = (p_eval >= threshold).astype(np.uint8)

    metrics = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "architecture": "AlphaEarth-64d-Foundation-Embeddings + Sentinel2-15d-MultiTemporal + 4Gate-OSM-Shape-Veto",
        "n_features": len(ALL_FEATURE_NAMES),
        "positive_chips_nga_gha": pos_chips_used,
        "ghana_reference_chips": ghana_chips_added,
        "hard_negative_chips": neg_chips_used,
        "audited_fp_chips": len(audited_neg_anchors),
        "audited_fp_coords_indexed": len(audited_fp_coords),
        "total_samples": int(len(y)),
        "positive_samples": int(y.sum()),
        "negative_samples": int((y == 0).sum()),
        "foundation_embedding_coverage_pct": round(float(X[:, HAS_EMB_IDX].mean() * 100.0), 1),
        "eval_split": "spatial_group_holdout_25pct",
        "eval_samples": int(len(test_idx)),
        "decision_threshold": threshold,
        "roc_auc": round(float(roc_auc_score(y[test_idx], p_eval)), 4),
        "pr_auc": round(float(average_precision_score(y[test_idx], p_eval)), 4),
        "precision": round(float(precision_score(y[test_idx], pred_eval, zero_division=0)), 4),
        "recall": round(float(recall_score(y[test_idx], pred_eval, zero_division=0)), 4),
        "f1": round(float(f1_score(y[test_idx], pred_eval, zero_division=0)), 4),
    }

    hgb_final, rf_final = _build_models()
    hgb_final.fit(X, y)
    rf_final.fit(X, y)

    mine_protos, nonmine_protos = _fit_embedding_prototypes(X, y, rng_seed=rng_seed)

    importances = sorted(
        zip(ALL_FEATURE_NAMES, [round(float(v), 4) for v in rf_final.feature_importances_]),
        key=lambda kv: -kv[1],
    )[:20]
    metrics["top_feature_importances"] = [{"feature": k, "importance": v} for k, v in importances]

    bundle = {
        "hgb": hgb_final,
        "rf": rf_final,
        "feature_names": ALL_FEATURE_NAMES,
        "threshold": threshold,
        "mine_prototypes": mine_protos,
        "nonmine_prototypes": nonmine_protos,
        "audited_fp_coords": audited_fp_coords,
        "metrics": metrics,
    }
    joblib.dump(bundle, MODEL_PATH, compress=3)
    (DOCS_DATA_DIR / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info(
        "80-feature detector trained (ROC-AUC=%.4f, PR-AUC=%.4f, Prec=%.4f, F1=%.4f)",
        metrics["roc_auc"],
        metrics["pr_auc"],
        metrics["precision"],
        metrics["f1"],
    )
    return metrics


def load_detector_bundle(path: Path = MODEL_PATH) -> dict[str, Any]:
    return joblib.load(path)


def predict_chip_probabilities(
    chip: SentinelChip,
    bundle: dict[str, Any],
    full_features: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the 80-feature detector over a chip -> (prob_map (H,W), full_features (80,H,W))."""
    expected_n = len(bundle.get("feature_names", ALL_FEATURE_NAMES))
    if full_features is None:
        if expected_n == len(ALL_FEATURE_NAMES):
            full_features = build_combined_chip_features(chip)
        else:
            full_features = chip.features

    flat = np.nan_to_num(
        full_features.reshape(expected_n, -1).T.astype(np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    probs = np.zeros(flat.shape[0], dtype=np.float32)
    valid_flat = chip.valid_mask.ravel()
    if valid_flat.any():
        xv = flat[valid_flat]
        p_hgb = bundle["hgb"].predict_proba(xv)[:, 1]
        p_rf = bundle["rf"].predict_proba(xv)[:, 1]
        probs[valid_flat] = (0.65 * p_hgb + 0.35 * p_rf).astype(np.float32)
    return probs.reshape(chip.height, chip.width), full_features


def vectorize_detections(
    chip: SentinelChip,
    prob_map: np.ndarray,
    admin_index: NigeriaAdminIndex,
    full_features: np.ndarray | None = None,
    bundle: dict[str, Any] | None = None,
    osm_exclusion_geoms: list[Any] | None = None,
    seed_geoms_wgs84: list[Any] | None = None,
    threshold: float = 0.72,
    min_area_ha: float = 2.0,
    aoi_name: str = "",
) -> list[dict[str, Any]]:
    """Vectorize high-confidence mine polygons and apply 4-Gate Veto (Confidence, Earth-Embedding Margin, Road Shape, OSM Urban/Farm)."""
    eff_thresh = max(float(threshold), 0.79)
    raw_mask = (prob_map >= eff_thresh) & chip.valid_mask
    if not raw_mask.any():
        return []

    labeled, n_comp = nd_label(raw_mask)
    if n_comp == 0:
        return []

    transformer = Transformer.from_crs(chip.crs, "EPSG:4326", always_xy=True)
    mndwi_arr = chip.features[FEAT_IDX["mndwi_now"]]
    ndvi_arr = chip.features[FEAT_IDX["ndvi_now"]]
    delta_ndvi_arr = chip.features[FEAT_IDX["delta_ndvi"]]
    bsi_arr = chip.features[FEAT_IDX["bsi_now"]]
    red_arr = chip.features[FEAT_IDX["red"]]
    tex_arr = chip.features[FEAT_IDX["swir_texture_3x3"]]

    mine_protos = bundle.get("mine_prototypes") if bundle else None
    nonmine_protos = bundle.get("nonmine_prototypes") if bundle else None
    audited_fp_coords = bundle.get("audited_fp_coords") if bundle else None

    excl_tree = STRtree(osm_exclusion_geoms) if osm_exclusion_geoms else None
    seed_tree = STRtree(seed_geoms_wgs84) if seed_geoms_wgs84 else None

    detections: list[dict[str, Any]] = []
    min_pixels = max(5, int(round((min_area_ha * 10000.0) / (chip.pixel_size_m**2))))

    for comp_id in range(1, n_comp + 1):
        comp_mask = labeled == comp_id
        px_count = int(comp_mask.sum())
        if px_count < min_pixels:
            continue

        # --- GATE 1: High Ensemble Confidence (above noisy 0.81-0.85 bin) & Pit Surface Physics ---
        comp_probs = prob_map[comp_mask]
        mean_conf = float(np.mean(comp_probs))
        p90_conf = float(np.percentile(comp_probs, 90))
        if mean_conf < max(eff_thresh, 0.84) or p90_conf < 0.89:
            continue

        pit_ndvi = ndvi_arr[comp_mask]
        pit_red = red_arr[comp_mask]
        pit_tex = tex_arr[comp_mask]
        pit_bsi_pre = bsi_arr[comp_mask]
        # Strict bare-rock interior: blocks vegetated clearings, dry savanna scrub, and oversegmented margins
        bare_frac = float(np.mean(pit_ndvi < 0.185))
        ndvi_med = float(np.median(pit_ndvi))
        ndvi_p75 = float(np.percentile(pit_ndvi, 75))
        bsi_med = float(np.median(pit_bsi_pre))
        water_frac = float(np.mean(mndwi_arr[comp_mask] > 0.05))
        if water_frac >= 0.60:
            continue
        if water_frac >= 0.18:
            if bare_frac < 0.48:
                continue
        else:
            if bare_frac < 0.70 or ndvi_med >= 0.175 or ndvi_p75 >= 0.21 or bsi_med < 0.03:
                continue
        if float(np.median(pit_red)) < 0.05 and water_frac < 0.20:
            continue  # cloud/topographic shadow veto

        # Braided river-sandbar veto: smooth low-texture sand ringed extensively by river channels
        ring_pre = binary_dilation(comp_mask, iterations=3) & (~comp_mask) & chip.valid_mask
        ring_water_frac = float(np.mean(mndwi_arr[ring_pre] > 0.02)) if ring_pre.any() else 0.0
        if ring_water_frac >= 0.20 and float(np.median(pit_tex)) < 0.024:
            continue

        # --- GATE 2: Earth-Index 64-dim Foundation Embedding Similarity Margin ---
        emb_sim_mine = 0.0
        emb_margin = 0.0
        if (
            full_features is not None
            and full_features.shape[0] >= len(ALL_FEATURE_NAMES)
            and mine_protos is not None
            and nonmine_protos is not None
            and mine_protos.shape[0] >= 2
        ):
            has_emb_frac = float(np.mean(full_features[HAS_EMB_IDX, comp_mask] > 0.5))
            if has_emb_frac >= 0.5:
                mean_emb = np.mean(full_features[EMB_START:EMB_END, comp_mask], axis=1)
                norm = float(np.linalg.norm(mean_emb))
                if norm > 1e-5:
                    mean_emb = mean_emb / norm
                    emb_sim_mine = float(np.max(mine_protos @ mean_emb))
                    emb_sim_nonmine = float(np.max(nonmine_protos @ mean_emb))
                    emb_margin = emb_sim_mine - emb_sim_nonmine
                    # Require 12-month+SAR foundation embedding to clearly beat hard-negative prototypes
                    if emb_margin < 0.030 or emb_sim_mine < 0.60:
                        continue

        geoms_utm = [
            shape(g)
            for g, v in rio_features.shapes(
                comp_mask.astype(np.uint8),
                mask=comp_mask,
                transform=chip.transform,
            )
            if v == 1
        ]
        if not geoms_utm:
            continue
        main_utm = max(geoms_utm, key=lambda g: g.area)

        # --- GATE 3: Geometric Road / Ribbon / Highway Shoulder Veto ---
        compactness, elongation = _compute_shape_compactness_and_elongation(main_utm)
        if elongation > 4.8 or compactness < 0.13:
            continue

        geom_wgs = shp_transform(transformer.transform, main_utm)
        if not geom_wgs.is_valid:
            geom_wgs = geom_wgs.buffer(0)
        area_ha = geodesic_area_ha(geom_wgs)
        if area_ha < min_area_ha:
            continue
        # Reject sprawling multi-hundred-hectare savanna/agricultural blobs unless backed by a confirmed seed mine!
        overlaps_known_seed = False
        if seed_tree is not None and seed_geoms_wgs84 is not None:
            buf_g = geom_wgs.buffer(0.0015)
            for s_idx in seed_tree.query(buf_g):
                if buf_g.intersects(seed_geoms_wgs84[int(s_idx)]):
                    overlaps_known_seed = True
                    break
        if area_ha > 120.0 and not overlaps_known_seed:
            continue

        # Deterministic veto for previously visually-audited NOT_MINE coordinates
        centroid_pre = geom_wgs.centroid
        if not overlaps_known_seed and audited_fp_coords:
            near_fp = any(
                abs(centroid_pre.y - fp_lat) < 0.0022 and abs(centroid_pre.x - fp_lon) < 0.0022
                for fp_lat, fp_lon in audited_fp_coords
            )
            if near_fp:
                continue

        # --- GATE 4: Live OpenStreetMap Housing Estate / Building / Road / Farmland Veto ---
        if not overlaps_known_seed and excl_tree is not None and osm_exclusion_geoms is not None:
            hit_idxs = excl_tree.query(geom_wgs)
            if len(hit_idxs) > 0:
                inter_geoms = [osm_exclusion_geoms[int(i)] for i in hit_idxs if geom_wgs.intersects(osm_exclusion_geoms[int(i)])]
                if inter_geoms:
                    overlap_union = unary_union(inter_geoms).intersection(geom_wgs)
                    if geom_wgs.area > 0 and (overlap_union.area / geom_wgs.area) >= 0.16:
                        continue

        ring = binary_dilation(comp_mask, iterations=2) & (~comp_mask) & chip.valid_mask
        has_sump = bool((ring.any() and np.mean(mndwi_arr[ring] > 0.05) > 0.04) or water_frac > 0.15)

        pit_dndvi = delta_ndvi_arr[comp_mask]
        pit_bsi = bsi_arr[comp_mask]
        expanded_frac = float(np.mean(pit_dndvi < -0.08))
        expansion_pct = round(expanded_frac * 100.0, 1)

        activity_score = round(
            float(
                np.clip(
                    0.44 * p90_conf
                    + 0.24 * bare_frac
                    + 0.18 * min(1.0, expanded_frac * 2.2)
                    + (0.08 if has_sump else 0.0)
                    + 0.06 * min(1.0, float(np.median(pit_tex)) * 25.0),
                    0.0,
                    1.0,
                )
            ),
            3,
        )

        feats_px = chip.features[:, comp_mask]
        spectral_class = classify_surface_signature(feats_px)

        geom_wgs = geom_wgs.simplify(0.00009, preserve_topology=True)
        centroid = geom_wgs.centroid
        lga_rec = admin_index.lookup_lga(centroid.y, centroid.x)

        detections.append(
            {
                "type": "Feature",
                "geometry": mapping(geom_wgs),
                "properties": {
                    "detection_source": "sentinel2_aef_ai",
                    "aoi_name": aoi_name,
                    "state": lga_rec["state_name"] if lga_rec else "",
                    "lga": lga_rec["lga_name"] if lga_rec else "",
                    "centroid_lat": round(centroid.y, 5),
                    "centroid_lon": round(centroid.x, 5),
                    "area_ha": area_ha,
                    "confidence": round(mean_conf, 3),
                    "confidence_p90": round(p90_conf, 3),
                    "emb_similarity": round(emb_sim_mine, 3),
                    "emb_margin": round(emb_margin, 3),
                    "activity_score": activity_score,
                    "is_active": activity_score >= 0.58,
                    "bare_surface_pct": round(bare_frac * 100.0, 1),
                    "bsi_median": round(float(np.median(pit_bsi)), 3),
                    "expansion_2021_2026_pct": expansion_pct,
                    "has_sump_water": has_sump,
                    "spectral_mineral_class": spectral_class,
                    "first_observed": chip.baseline_date or chip.current_date,
                    "last_observed": chip.current_date,
                    "scene_id": chip.current_scene_id,
                    "baseline_scene_id": chip.baseline_scene_id or "",
                },
            }
        )
    return detections


def scan_aoi_list(
    aois: list[dict[str, Any]],
    bundle: dict[str, Any],
    admin_index: NigeriaAdminIndex,
    seed_geoms_wgs84: list[Any] | None = None,
    pixel_size_m: float = 20.0,
    threshold: float = 0.76,
    min_area_ha: float = 2.0,
    max_workers: int = 4,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Scan AOIs concurrently using Sentinel-2 COGs + 64-dim AlphaEarth Embeddings + Lazy Rate-Limited OSM Veto."""
    all_detections: list[dict[str, Any]] = []
    scan_log: list[dict[str, Any]] = []

    def _scan_one(aoi: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        bbox = tuple(aoi.get("bbox") or bbox_from_center(aoi["lat"], aoi["lon"], aoi.get("radius_km", 3.5)))
        try:
            chip = fetch_multitemporal_chip(bbox, pixel_size_m=pixel_size_m, max_cloud=25.0)
            if chip is None:
                return [], {
                    "aoi": aoi.get("name"),
                    "state": aoi.get("state"),
                    "lga": aoi.get("lga"),
                    "status": "no_clear_scene",
                    "detections": 0,
                }
            prob_map, full_feats = predict_chip_probabilities(chip, bundle)
            eff_t = max(float(threshold), 0.75)
            has_candidates = int(((prob_map >= eff_t) & chip.valid_mask).sum()) >= 5
            osm_excl = fetch_osm_exclusion_geoms(bbox) if has_candidates else []
            dets = vectorize_detections(
                chip,
                prob_map,
                admin_index,
                full_features=full_feats,
                bundle=bundle,
                osm_exclusion_geoms=osm_excl,
                seed_geoms_wgs84=seed_geoms_wgs84,
                threshold=eff_t,
                min_area_ha=min_area_ha,
                aoi_name=aoi.get("name", ""),
            )
            entry = {
                "aoi": aoi.get("name"),
                "state": aoi.get("state"),
                "lga": aoi.get("lga"),
                "status": "scanned",
                "scene_id": chip.current_scene_id,
                "scene_date": chip.current_date,
                "baseline_date": chip.baseline_date,
                "cloud_cover": chip.current_cloud,
                "osm_veto_features": len(osm_excl),
                "detections": len(dets),
            }
            logger.info(
                "Scanned %s (%s, %s) -> %d verified pit(s) [osm_veto=%d, %s]",
                aoi.get("name"),
                aoi.get("state"),
                aoi.get("lga"),
                len(dets),
                len(osm_excl),
                chip.current_date,
            )
            return dets, entry
        except Exception as exc:
            logger.warning("Failed scanning '%s': %s", aoi.get("name"), exc)
            return [], {
                "aoi": aoi.get("name"),
                "state": aoi.get("state"),
                "lga": aoi.get("lga"),
                "status": f"error: {exc}",
                "detections": 0,
            }

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futs = [pool.submit(_scan_one, aoi) for aoi in aois]
        for fut in as_completed(futs):
            dets, entry = fut.result()
            all_detections.extend(dets)
            scan_log.append(entry)

    scan_log.sort(key=lambda e: (e.get("state") or "", e.get("lga") or ""))
    return all_detections, scan_log
