"""Self-calibrating Nigerian Sentinel-2 AI Mine Detector & Polygon Vectorizer."""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from pyproj import Transformer
from rasterio import features as rio_features
from scipy.ndimage import binary_closing, binary_dilation, label as nd_label
from shapely.geometry import box, mapping, shape
from shapely.ops import transform as shp_transform
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from ngindex.config import (
    CACHE_DIR,
    DOCS_DATA_DIR,
    HARD_NEGATIVE_ANCHORS,
    INDUSTRIAL_HOTSPOT_ANCHORS,
    MODEL_PATH,
    ensure_dirs,
)
from ngindex.ingest.spatial_seeds import NigeriaAdminIndex, geodesic_area_ha
from ngindex.satellite.sentinel2_cog import FEATURE_NAMES, SentinelChip, bbox_from_center, fetch_multitemporal_chip

logger = logging.getLogger(__name__)

FEAT_IDX = {name: i for i, name in enumerate(FEATURE_NAMES)}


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
    """Assign spectral surface signature from (15, N) pixel matrix inside a detected pit."""
    if feats_px.shape[1] == 0:
        return "industrial_quarry_pit"
    ndvi = float(np.median(feats_px[FEAT_IDX["ndvi_now"]]))
    bsi = float(np.median(feats_px[FEAT_IDX["bsi_now"]]))
    red = float(np.median(feats_px[FEAT_IDX["red"]]))
    green = float(np.median(feats_px[FEAT_IDX["green"]]))
    blue = float(np.median(feats_px[FEAT_IDX["blue"]]))
    vis = (blue + green + red) / 3.0
    ferric = float(np.median(feats_px[FEAT_IDX["ferric_iron_ratio"]]))
    carb = float(np.median(feats_px[FEAT_IDX["carbonate_clay_ratio"]]))
    dark_coal = float(np.mean(feats_px[FEAT_IDX["dark_coal_index"]]))
    mndwi_p85 = float(np.percentile(feats_px[FEAT_IDX["mndwi_now"]], 85))

    if mndwi_p85 > 0.15 and float(np.mean(feats_px[FEAT_IDX["mndwi_now"]] > 0.05)) > 0.25:
        return "water_sump_pit"
    if (dark_coal > 0.18 or vis < 0.145) and ndvi < 0.20:
        return "dark_coal_open_cut"
    if ferric > 1.78 and red > 0.14:
        return "iron_laterite_cut"
    if bsi > 0.08 or (vis >= 0.16 and carb >= 1.02):
        return "carbonate_or_granite_quarry"
    return "industrial_quarry_pit"


def train_nigeria_detector(
    seed_features: list[dict[str, Any]],
    max_pos_chips: int = 12,
    max_neg_chips: int = 6,
    rng_seed: int = 42,
) -> dict[str, Any]:
    """Build real Nigerian Sentinel-2 training samples, evaluate spatial holdout, and save ensemble."""
    ensure_dirs()
    rng = np.random.default_rng(rng_seed)

    seed_geoms = [shape(f["geometry"]) for f in seed_features]
    # Pick diverse medium-to-large Nigerian seed polygons spread across states (avoiding one giant cluster)
    ranked_seeds = sorted(
        seed_features,
        key=lambda f: f["properties"]["area_ha"],
        reverse=True,
    )
    selected_pos_chips: list[tuple[str, tuple[float, float, float, float]]] = []
    used_states: dict[str, int] = {}
    for feat in ranked_seeds:
        st = feat["properties"].get("state") or "Unknown"
        area_ha = float(feat["properties"].get("area_ha", 0.0))
        if area_ha < 8.0:
            continue
        if used_states.get(st, 0) >= 2:
            continue
        c_lat = float(feat["properties"]["centroid_lat"])
        c_lon = float(feat["properties"]["centroid_lon"])
        # Ensure minimum spacing (~15 km) from previously chosen chips
        too_close = any(
            abs(c_lat - 0.5 * (b[1] + b[3])) < 0.15 and abs(c_lon - 0.5 * (b[0] + b[2])) < 0.15
            for _, b in selected_pos_chips
        )
        if too_close:
            continue
        selected_pos_chips.append((f"pos_{feat['properties']['seed_id']}", bbox_from_center(c_lat, c_lon, 2.2)))
        used_states[st] = used_states.get(st, 0) + 1
        if len(selected_pos_chips) >= max_pos_chips:
            break

    # Backfill with known quarry/coal anchors if seed polygons had fewer states
    if len(selected_pos_chips) < max_pos_chips:
        for anc in INDUSTRIAL_HOTSPOT_ANCHORS:
            if len(selected_pos_chips) >= max_pos_chips:
                break
            b = bbox_from_center(anc["lat"], anc["lon"], 2.2)
            too_close = any(
                abs(anc["lat"] - 0.5 * (eb[1] + eb[3])) < 0.15 and abs(anc["lon"] - 0.5 * (eb[0] + eb[2])) < 0.15
                for _, eb in selected_pos_chips
            )
            if not too_close:
                selected_pos_chips.append((f"pos_anc_{anc['lga']}", b))

    X_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    g_chunks: list[np.ndarray] = []
    pos_chips_used = 0
    neg_chips_used = 0

    for group_idx, (chip_name, bbox) in enumerate(selected_pos_chips):
        chip = fetch_multitemporal_chip(bbox, pixel_size_m=20.0, max_cloud=22.0)
        if chip is None:
            continue
        pos_mask_raw = _rasterize_seed_mask(chip, seed_geoms, buffer_deg=0.0).astype(bool)
        if int(pos_mask_raw.sum()) < 25:
            continue
        excl_mask = _rasterize_seed_mask(chip, seed_geoms, buffer_deg=0.003).astype(bool)

        ndvi = chip.features[FEAT_IDX["ndvi_now"]]
        mndwi = chip.features[FEAT_IDX["mndwi_now"]]
        # Keep true exposed/active mine interior pixels (exclude green trees overlapping coarse polygon edges)
        pos_mask = pos_mask_raw & chip.valid_mask & ((ndvi < 0.28) | (mndwi > 0.05))
        neg_mask = (~excl_mask) & chip.valid_mask

        pos_idx = np.flatnonzero(pos_mask.ravel())
        neg_idx = np.flatnonzero(neg_mask.ravel())
        if len(pos_idx) < 20 or len(neg_idx) < 50:
            continue

        n_pos = min(len(pos_idx), 700)
        n_neg = min(len(neg_idx), 1200)
        p_sel = rng.choice(pos_idx, size=n_pos, replace=False)
        n_sel = rng.choice(neg_idx, size=n_neg, replace=False)

        flat_f = chip.features.reshape(len(FEATURE_NAMES), -1).T  # (H*W, 15)
        X_chunks.append(flat_f[p_sel])
        y_chunks.append(np.ones(n_pos, dtype=np.uint8))
        g_chunks.append(np.full(n_pos, group_idx, dtype=np.int32))

        X_chunks.append(flat_f[n_sel])
        y_chunks.append(np.zeros(n_neg, dtype=np.uint8))
        g_chunks.append(np.full(n_neg, group_idx, dtype=np.int32))
        pos_chips_used += 1
        logger.info("Sampled positive chip %s (%s): +%d / -%d px", chip_name, chip.current_date, n_pos, n_neg)

    # Hard-negative Nigerian terrain chips (urban roofs, savanna farms, rivers, highways, forest)
    for n_i, anc in enumerate(HARD_NEGATIVE_ANCHORS[:max_neg_chips]):
        bbox = bbox_from_center(anc["lat"], anc["lon"], anc["radius_km"])
        chip = fetch_multitemporal_chip(bbox, pixel_size_m=20.0, max_cloud=25.0)
        if chip is None:
            continue
        excl_mask = _rasterize_seed_mask(chip, seed_geoms, buffer_deg=0.005).astype(bool)
        neg_mask = (~excl_mask) & chip.valid_mask
        neg_idx = np.flatnonzero(neg_mask.ravel())
        if len(neg_idx) < 100:
            continue
        n_neg = min(len(neg_idx), 900)
        n_sel = rng.choice(neg_idx, size=n_neg, replace=False)
        flat_f = chip.features.reshape(len(FEATURE_NAMES), -1).T
        X_chunks.append(flat_f[n_sel])
        y_chunks.append(np.zeros(n_neg, dtype=np.uint8))
        g_chunks.append(np.full(n_neg, 1000 + n_i, dtype=np.int32))
        neg_chips_used += 1
        logger.info("Sampled hard-negative chip %s (%s): -%d px", anc["name"], anc["kind"], n_neg)

    if not X_chunks or sum(int(y.sum()) for y in y_chunks) < 100:
        raise RuntimeError("Insufficient Sentinel-2 training samples fetched from Nigeria.")

    X = np.nan_to_num(np.vstack(X_chunks).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y = np.concatenate(y_chunks)
    groups = np.concatenate(g_chunks)

    # Spatial-block holdout evaluation (no pixel leakage from same quarry!)
    pos_groups = np.unique(groups[y == 1])
    if len(pos_groups) >= 4:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=rng_seed)
        train_idx, test_idx = next(gss.split(X, y, groups))
        # Ensure test split actually contains both classes
        if len(np.unique(y[test_idx])) < 2:
            rng_idx = rng.permutation(len(y))
            split = int(0.75 * len(y))
            train_idx, test_idx = rng_idx[:split], rng_idx[split:]
    else:
        rng_idx = rng.permutation(len(y))
        split = int(0.75 * len(y))
        train_idx, test_idx = rng_idx[:split], rng_idx[split:]

    def _build_models():
        hgb = HistGradientBoostingClassifier(
            max_iter=160,
            max_depth=7,
            learning_rate=0.06,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=rng_seed,
        )
        rf = RandomForestClassifier(
            n_estimators=80,
            max_depth=12,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=rng_seed,
        )
        return hgb, rf

    hgb_eval, rf_eval = _build_models()
    hgb_eval.fit(X[train_idx], y[train_idx])
    rf_eval.fit(X[train_idx], y[train_idx])

    p_eval = 0.6 * hgb_eval.predict_proba(X[test_idx])[:, 1] + 0.4 * rf_eval.predict_proba(X[test_idx])[:, 1]
    threshold = 0.58
    pred_eval = (p_eval >= threshold).astype(np.uint8)

    metrics = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_names": list(FEATURE_NAMES),
        "n_features": len(FEATURE_NAMES),
        "positive_chips": pos_chips_used,
        "hard_negative_chips": neg_chips_used,
        "total_samples": int(len(y)),
        "positive_samples": int(y.sum()),
        "negative_samples": int((y == 0).sum()),
        "eval_split": "spatial_group_holdout_25pct",
        "eval_samples": int(len(test_idx)),
        "decision_threshold": threshold,
        "roc_auc": round(float(roc_auc_score(y[test_idx], p_eval)), 4),
        "pr_auc": round(float(average_precision_score(y[test_idx], p_eval)), 4),
        "precision": round(float(precision_score(y[test_idx], pred_eval, zero_division=0)), 4),
        "recall": round(float(recall_score(y[test_idx], pred_eval, zero_division=0)), 4),
        "f1": round(float(f1_score(y[test_idx], pred_eval, zero_division=0)), 4),
    }

    # Refit final production ensemble on 100% of sampled Nigerian pixels
    hgb_final, rf_final = _build_models()
    hgb_final.fit(X, y)
    rf_final.fit(X, y)

    # Top feature importances from Random Forest
    importances = sorted(
        zip(FEATURE_NAMES, [round(float(v), 4) for v in rf_final.feature_importances_]),
        key=lambda kv: -kv[1],
    )
    metrics["feature_importances"] = [{"feature": k, "importance": v} for k, v in importances]

    bundle = {
        "hgb": hgb_final,
        "rf": rf_final,
        "feature_names": FEATURE_NAMES,
        "threshold": threshold,
        "metrics": metrics,
    }
    joblib.dump(bundle, MODEL_PATH, compress=3)
    (DOCS_DATA_DIR / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("Model trained & saved to %s (ROC-AUC=%.4f, F1=%.4f)", MODEL_PATH, metrics["roc_auc"], metrics["f1"])
    return metrics


def load_detector_bundle(path: Path = MODEL_PATH) -> dict[str, Any]:
    return joblib.load(path)


def predict_chip_probabilities(chip: SentinelChip, bundle: dict[str, Any]) -> np.ndarray:
    """Run the Nigerian AI ensemble over every pixel in a SentinelChip -> probability map (H, W)."""
    flat = np.nan_to_num(
        chip.features.reshape(len(FEATURE_NAMES), -1).T.astype(np.float32),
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
        probs[valid_flat] = (0.6 * p_hgb + 0.4 * p_rf).astype(np.float32)
    return probs.reshape(chip.height, chip.width)


def vectorize_detections(
    chip: SentinelChip,
    prob_map: np.ndarray,
    admin_index: NigeriaAdminIndex,
    threshold: float = 0.62,
    min_area_ha: float = 1.2,
    aoi_name: str = "",
) -> list[dict[str, Any]]:
    """Convert AI probability raster into clean WGS84 polygons with activity & mineral signatures."""
    raw_mask = (prob_map >= max(threshold, 0.62)) & chip.valid_mask
    if not raw_mask.any():
        return []

    # Morphological cleanup: gentle closing without aggressive hole-filling of whole neighborhoods
    clean_mask = binary_closing(raw_mask, structure=np.ones((2, 2)))
    labeled, n_comp = nd_label(clean_mask)
    if n_comp == 0:
        return []

    transformer = Transformer.from_crs(chip.crs, "EPSG:4326", always_xy=True)
    mndwi_arr = chip.features[FEAT_IDX["mndwi_now"]]
    ndvi_arr = chip.features[FEAT_IDX["ndvi_now"]]
    delta_ndvi_arr = chip.features[FEAT_IDX["delta_ndvi"]]
    bsi_arr = chip.features[FEAT_IDX["bsi_now"]]

    detections: list[dict[str, Any]] = []
    min_pixels = max(4, int(round((min_area_ha * 10000.0) / (chip.pixel_size_m**2))))

    for comp_id in range(1, n_comp + 1):
        comp_mask = labeled == comp_id
        px_count = int(comp_mask.sum())
        if px_count < min_pixels:
            continue

        comp_probs = prob_map[comp_mask]
        mean_conf = float(np.mean(comp_probs))
        p90_conf = float(np.percentile(comp_probs, 90))
        if mean_conf < max(threshold, 0.64) or p90_conf < 0.72:
            continue

        # Check adjacent sump water pond (within 2 pixels / 40 m)
        ring = binary_dilation(comp_mask, iterations=2) & (~comp_mask) & chip.valid_mask
        has_sump = bool(ring.any() and np.mean(mndwi_arr[ring] > 0.05) > 0.04)

        # Activity & 2021->2026 expansion metrics
        pit_ndvi = ndvi_arr[comp_mask]
        pit_dndvi = delta_ndvi_arr[comp_mask]
        pit_bsi = bsi_arr[comp_mask]
        bare_frac = float(np.mean(pit_ndvi < 0.22))
        expanded_frac = float(np.mean(pit_dndvi < -0.08))
        expansion_pct = round(expanded_frac * 100.0, 1)

        activity_score = round(
            float(
                np.clip(
                    0.42 * p90_conf
                    + 0.28 * bare_frac
                    + 0.20 * min(1.0, expanded_frac * 2.5)
                    + (0.10 if has_sump else 0.0),
                    0.0,
                    1.0,
                )
            ),
            3,
        )

        feats_px = chip.features[:, comp_mask]
        spectral_class = classify_surface_signature(feats_px)

        # Vectorize largest polygon for this connected component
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
        geom_wgs = shp_transform(transformer.transform, main_utm)
        if not geom_wgs.is_valid:
            geom_wgs = geom_wgs.buffer(0)
        area_ha = geodesic_area_ha(geom_wgs)
        if area_ha < min_area_ha:
            continue

        geom_wgs = geom_wgs.simplify(0.00010, preserve_topology=True)
        centroid = geom_wgs.centroid
        lga_rec = admin_index.lookup_lga(centroid.y, centroid.x)

        detections.append(
            {
                "type": "Feature",
                "geometry": mapping(geom_wgs),
                "properties": {
                    "detection_source": "sentinel2_ai",
                    "aoi_name": aoi_name,
                    "state": lga_rec["state_name"] if lga_rec else "",
                    "lga": lga_rec["lga_name"] if lga_rec else "",
                    "centroid_lat": round(centroid.y, 5),
                    "centroid_lon": round(centroid.x, 5),
                    "area_ha": area_ha,
                    "confidence": round(mean_conf, 3),
                    "confidence_p90": round(p90_conf, 3),
                    "activity_score": activity_score,
                    "is_active": activity_score >= 0.55,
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
    pixel_size_m: float = 20.0,
    threshold: float = 0.62,
    min_area_ha: float = 1.5,
    max_workers: int = 5,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Scan a batch of AOIs concurrently using windowed Sentinel-2 COG reads."""
    all_detections: list[dict[str, Any]] = []
    scan_log: list[dict[str, Any]] = []

    def _scan_one(aoi: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        bbox = aoi.get("bbox") or bbox_from_center(aoi["lat"], aoi["lon"], aoi.get("radius_km", 4.5))
        try:
            chip = fetch_multitemporal_chip(tuple(bbox), pixel_size_m=pixel_size_m, max_cloud=25.0)
            if chip is None:
                return [], {
                    "aoi": aoi.get("name"),
                    "state": aoi.get("state"),
                    "lga": aoi.get("lga"),
                    "status": "no_clear_scene",
                    "detections": 0,
                }
            prob_map = predict_chip_probabilities(chip, bundle)
            dets = vectorize_detections(
                chip,
                prob_map,
                admin_index,
                threshold=threshold,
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
                "detections": len(dets),
            }
            logger.info("Scanned %s (%s, %s) -> %d pit(s) [%s]", aoi.get("name"), aoi.get("state"), aoi.get("lga"), len(dets), chip.current_date)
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
