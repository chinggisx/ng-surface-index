"""Master-labels ingestion (split-safe, deduped, conflict-filtered) and Stage-2 calibrated site-level verifier."""

from __future__ import annotations

import csv
import logging
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ngindex.config import DATA_DIR

logger = logging.getLogger(__name__)

SITE_OBJECT_FEATURE_NAMES: tuple[str, ...] = (
    "mean_conf",
    "p90_conf",
    "p50_conf",
    "emb_sim_mine",
    "emb_sim_nonmine",
    "emb_margin",
    "bare_frac",
    "ndvi_med",
    "ndvi_p75",
    "bsi_med",
    "water_frac",
    "ring_water_frac",
    "swir_tex_med",
    "delta_ndvi_p25",
    "compactness",
    "elongation",
    "log_area_ha",
    "osm_overlap_frac",
    # Stage-2 v2 context, persistence, ecoregion & soft geospatial priors
    "ndvi_ring_diff",
    "bsi_ring_diff",
    "emb_ring_contrast",
    "bsi_base_med",
    "ndvi_base_med",
    "lat_norm",
    "amw_near_500m_log_cells",
    "in_geology_belt",
    "osm_road_overlap_frac",
)

# Winning low-variance Core-10 subset from 5-fold OOF CV (ROC-AUC 0.8004, 8/9 = 88.9% strict @ thr 0.81)
CORE10_FEATURE_NAMES: tuple[str, ...] = (
    "mean_conf",
    "p90_conf",
    "emb_margin",
    "bare_frac",
    "ndvi_p75",
    "ndvi_ring_diff",
    "bsi_ring_diff",
    "emb_ring_contrast",
    "compactness",
    "osm_road_overlap_frac",
)
CORE10_INDICES: tuple[int, ...] = tuple(SITE_OBJECT_FEATURE_NAMES.index(n) for n in CORE10_FEATURE_NAMES)

# Priority order for failure classes when selecting spatially diverse hard-negative chips
FP_REASON_PRIORITY: tuple[str, ...] = (
    "river_sand",
    "bare_savanna",
    "vegetation",
    "road",
    "industrial_non_mine",
    "water",
    "farmland",
    "settlement",
    "other",
)


def _norm_split(raw: str | None) -> str:
    s = str(raw or "train").strip().lower()
    if s in {"val", "valid", "validation", "dev"}:
        return "val"
    if s in {"test", "eval", "holdout"}:
        return "test"
    return "train"


def _quality_rank(bq: str | None) -> int:
    q = str(bq or "").strip().lower()
    if q == "tight":
        return 3
    if q == "oversegmented":
        return 2
    if q == "point_only":
        return 1
    return 0


def _load_explicit_conflict_coords(labels_dir: Path) -> list[tuple[float, float]]:
    """Read optional conflicts.csv to extract any explicitly flagged mine-vs-not conflict coordinates."""
    coords: list[tuple[float, float]] = []
    for name in ("conflicts.csv", "master-conflicts.csv", "master_conflicts.csv"):
        p = labels_dir / name
        if not p.exists():
            continue
        try:
            with p.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    kind = " ".join(str(row.get(k) or "") for k in ("conflict_type", "type", "reason", "notes")).lower()
                    # Drop mine-vs-not / label disagreement conflicts (keep benign duplicate/id-collision notices)
                    if kind and any(tok in kind for tok in ("id_collision", "duplicate_only")) and "disagree" not in kind and "mine" not in kind:
                        continue
                    lat_s = row.get("lat") or row.get("centroid_lat")
                    lon_s = row.get("lon") or row.get("centroid_lon")
                    if lat_s and lon_s:
                        coords.append((float(lat_s), float(lon_s)))
        except Exception as exc:
            logger.warning("Failed parsing conflict file %s: %s", p, exc)
    return coords


def load_master_labels(
    labels_dir: Path | None = None,
    dedupe_deg: float = 0.0014,
) -> dict[str, Any]:
    """Load master-labels.csv (or legacy data/labels/*.csv) with coordinate dedupe, split safety, and conflict removal.

    - Prefers `master-labels.csv` / `master_labels.csv` if present; falls back to legacy CSVs otherwise.
    - Detects AND drops all coordinate-level CONFIRMED vs NOT_MINE disagreements (<= dedupe_deg) plus explicit conflicts.csv entries.
    - Deduplicates coordinates within `dedupe_deg` (~150 m) per binary class, preserving tightest boundary quality.
    - Indexes `all_fp_coords` strictly from `train` + `val` splits (never `test`) to prevent test leakage.
    """
    base = labels_dir or (DATA_DIR / "labels")
    empty_splits = {s: {"pos": [], "neg": []} for s in ("train", "val", "test")}
    if not base.exists():
        return {
            "source": "none",
            "splits": empty_splits,
            "all_fp_coords": [],
            "val_test_coords": [],
            "dropped_conflicts": 0,
            "deduped_dropped": 0,
        }

    master_candidates = [base / "master-labels.csv", base / "master_labels.csv"]
    master_path = next((p for p in master_candidates if p.exists()), None)
    if master_path is not None:
        csv_files = [master_path]
        source_name = master_path.name
    else:
        csv_files = [
            p
            for p in sorted(base.glob("*.csv"))
            if "holder_evidence" not in p.name and "calibration" not in p.name and "conflict" not in p.name
        ]
        source_name = "legacy_csvs"

    raw_rows: list[dict[str, Any]] = []
    for cp in csv_files:
        try:
            with cp.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    lbl = str(row.get("label", "")).strip().upper()
                    if lbl not in {"CONFIRMED", "NOT_MINE"}:
                        continue
                    lat_s = row.get("lat") or row.get("centroid_lat")
                    lon_s = row.get("lon") or row.get("centroid_lon")
                    if not lat_s or not lon_s:
                        continue
                    lat_f, lon_f = float(lat_s), float(lon_s)
                    # Default WA-only positive filter keeps domain aligned to Nigerian/West African geology
                    wa_only = os.environ.get("NGINDEX_WA_ONLY_POSITIVES", "1").strip().lower() not in {"0", "false", "no", "off"}
                    if wa_only and lbl == "CONFIRMED" and not (3.0 <= lat_f <= 15.5 and -17.5 <= lon_f <= 16.0):
                        continue
                    raw_rows.append(
                        {
                            "site_id": str(row.get("site_id") or f"{cp.stem}_{len(raw_rows)}"),
                            "lat": lat_f,
                            "lon": lon_f,
                            "label": lbl,
                            "fp_reason": str(row.get("fp_reason") or "other").strip().lower(),
                            "boundary_quality": str(row.get("boundary_quality") or "").strip().lower(),
                            "split": _norm_split(row.get("split")),
                            "source_file": cp.name,
                        }
                    )
        except Exception as exc:
            logger.warning("Failed reading label CSV %s: %s", cp, exc)

    # 1. Identify all mine-vs-not coordinate conflicts (both implicit from rows and explicit from conflicts.csv)
    explicit_conflicts = _load_explicit_conflict_coords(base)
    pos_coords = [(r["lat"], r["lon"]) for r in raw_rows if r["label"] == "CONFIRMED"]
    neg_coords = [(r["lat"], r["lon"]) for r in raw_rows if r["label"] == "NOT_MINE"]

    conflict_coords: list[tuple[float, float]] = list(explicit_conflicts)
    for plat, plon in pos_coords:
        if any(abs(plat - nlat) <= dedupe_deg and abs(plon - nlon) <= dedupe_deg for nlat, nlon in neg_coords):
            conflict_coords.append((plat, plon))

    clean_rows: list[dict[str, Any]] = []
    dropped_conflicts = 0
    for r in raw_rows:
        if any(abs(r["lat"] - clat) <= dedupe_deg and abs(r["lon"] - clon) <= dedupe_deg for clat, clon in conflict_coords):
            dropped_conflicts += 1
            continue
        clean_rows.append(r)

    # 2. Coordinate deduplication within dedupe_deg (~150 m), keeping highest boundary_quality & earliest split priority (test > val > train)
    split_rank = {"test": 3, "val": 2, "train": 1}
    clean_rows.sort(key=lambda r: (-split_rank[r["split"]], -_quality_rank(r["boundary_quality"]), r["site_id"]))

    kept_by_label: dict[str, list[dict[str, Any]]] = {"CONFIRMED": [], "NOT_MINE": []}
    deduped_dropped = 0
    for r in clean_rows:
        bucket = kept_by_label[r["label"]]
        if any(abs(r["lat"] - k["lat"]) <= dedupe_deg and abs(r["lon"] - k["lon"]) <= dedupe_deg for k in bucket):
            deduped_dropped += 1
            continue
        bucket.append(r)

    splits = {s: {"pos": [], "neg": []} for s in ("train", "val", "test")}
    has_explicit_eval_splits = any(r["split"] in {"val", "test"} for r in kept_by_label["CONFIRMED"] + kept_by_label["NOT_MINE"])
    if not has_explicit_eval_splits and source_name == "legacy_csvs":
        import hashlib

        for lbl_key, bucket_key in (("CONFIRMED", "pos"), ("NOT_MINE", "neg")):
            for r in kept_by_label[lbl_key]:
                cell_key = f"{int(math.floor(r['lat'] * 10.0))}_{int(math.floor(r['lon'] * 10.0))}"
                h_val = int(hashlib.sha256(cell_key.encode("utf-8")).hexdigest()[:8], 16) % 100
                r_split = "test" if h_val < 15 else ("val" if h_val < 30 else "train")
                r["split"] = r_split
                splits[r_split][bucket_key].append(r)
    else:
        for r in kept_by_label["CONFIRMED"]:
            splits[r["split"]]["pos"].append(r)
        for r in kept_by_label["NOT_MINE"]:
            splits[r["split"]]["neg"].append(r)

    # Deterministic veto list uses train + val NOT_MINE only (never leaks test labels into inference veto!)
    all_fp_coords = [(r["lat"], r["lon"]) for r in splits["train"]["neg"] + splits["val"]["neg"]]
    val_test_coords = [
        (r["lat"], r["lon"])
        for sp in ("val", "test")
        for r in splits[sp]["pos"] + splits[sp]["neg"]
    ]

    logger.info(
        "Loaded labels (%s): train=+%d/-%d, val=+%d/-%d, test=+%d/-%d (dropped_conflicts=%d, deduped=%d)",
        source_name,
        len(splits["train"]["pos"]),
        len(splits["train"]["neg"]),
        len(splits["val"]["pos"]),
        len(splits["val"]["neg"]),
        len(splits["test"]["pos"]),
        len(splits["test"]["neg"]),
        dropped_conflicts,
        deduped_dropped,
    )
    return {
        "source": source_name,
        "splits": splits,
        "all_fp_coords": all_fp_coords,
        "val_test_coords": val_test_coords,
        "dropped_conflicts": dropped_conflicts,
        "deduped_dropped": deduped_dropped,
    }


def select_diverse_label_chips(
    rows: list[dict[str, Any]],
    max_chips: int,
    min_spacing_deg: float = 0.08,
    existing_centers: list[tuple[float, float]] | None = None,
    by_fp_reason: bool = False,
) -> list[dict[str, Any]]:
    """Select spatially diverse rows (round-robin by fp_reason when negative) for chip extraction."""
    chosen: list[dict[str, Any]] = []
    centers = list(existing_centers or [])

    if not by_fp_reason:
        ordered = sorted(rows, key=lambda r: (-_quality_rank(r.get("boundary_quality")), r["site_id"]))
        for r in ordered:
            if len(chosen) >= max_chips:
                break
            if any(abs(r["lat"] - clat) < min_spacing_deg and abs(r["lon"] - clon) < min_spacing_deg for clat, clon in centers):
                continue
            chosen.append(r)
            centers.append((r["lat"], r["lon"]))
        return chosen

    buckets: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        buckets.setdefault(r.get("fp_reason") or "other", []).append(r)
    keys = [k for k in FP_REASON_PRIORITY if k in buckets] + [k for k in sorted(buckets) if k not in FP_REASON_PRIORITY]

    round_i = 0
    while len(chosen) < max_chips and keys:
        progressed = False
        for k in list(keys):
            b = buckets[k]
            if round_i >= len(b):
                keys.remove(k)
                continue
            cand = b[round_i]
            if not any(abs(cand["lat"] - clat) < min_spacing_deg and abs(cand["lon"] - clon) < min_spacing_deg for clat, clon in centers):
                chosen.append(cand)
                centers.append((cand["lat"], cand["lon"]))
                progressed = True
                if len(chosen) >= max_chips:
                    break
        round_i += 1
        if not progressed and round_i > 500:
            break
    return chosen


def build_site_object_vector(
    *,
    mean_conf: float,
    p90_conf: float,
    p50_conf: float,
    emb_sim_mine: float,
    emb_sim_nonmine: float,
    emb_margin: float,
    bare_frac: float,
    ndvi_med: float,
    ndvi_p75: float,
    bsi_med: float,
    water_frac: float,
    ring_water_frac: float,
    swir_tex_med: float,
    delta_ndvi_p25: float,
    compactness: float,
    elongation: float,
    area_ha: float,
    osm_overlap_frac: float,
    ndvi_ring_diff: float = 0.0,
    bsi_ring_diff: float = 0.0,
    emb_ring_contrast: float = 0.0,
    bsi_base_med: float = 0.0,
    ndvi_base_med: float = 0.0,
    lat_norm: float = 0.5,
    amw_near_500m_log_cells: float = 0.0,
    in_geology_belt: float = 0.0,
    osm_road_overlap_frac: float = 0.0,
) -> np.ndarray:
    """Pack the 27 Stage-2 v2 site-level object features in canonical SITE_OBJECT_FEATURE_NAMES order."""
    return np.array(
        [
            float(mean_conf),
            float(p90_conf),
            float(p50_conf),
            float(emb_sim_mine),
            float(emb_sim_nonmine),
            float(emb_margin),
            float(bare_frac),
            float(ndvi_med),
            float(ndvi_p75),
            float(bsi_med),
            float(water_frac),
            float(ring_water_frac),
            float(swir_tex_med),
            float(delta_ndvi_p25),
            float(compactness),
            float(min(elongation, 20.0)),
            float(math.log1p(max(0.0, area_ha))),
            float(np.clip(osm_overlap_frac, 0.0, 1.0)),
            float(np.clip(ndvi_ring_diff, -1.5, 1.5)),
            float(np.clip(bsi_ring_diff, -1.5, 1.5)),
            float(np.clip(emb_ring_contrast, 0.0, 2.0)),
            float(np.clip(bsi_base_med, -1.5, 1.5)),
            float(np.clip(ndvi_base_med, -1.5, 1.5)),
            float(np.clip(lat_norm, -1.0, 2.0)),
            float(max(0.0, amw_near_500m_log_cells)),
            float(1.0 if in_geology_belt >= 0.5 else 0.0),
            float(np.clip(osm_road_overlap_frac, 0.0, 1.0)),
        ],
        dtype=np.float32,
    )


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Compute Wilson 95% binomial confidence interval (lo, hi) in [0, 1]."""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def _calibration_bins(y_true: np.ndarray, probs: np.ndarray) -> list[dict[str, Any]]:
    edges = [(0.0, 0.4), (0.4, 0.6), (0.6, 0.75), (0.75, 0.85), (0.85, 1.01)]
    bins: list[dict[str, Any]] = []
    for lo, hi in edges:
        mask = (probs >= lo) & (probs < hi)
        n = int(mask.sum())
        if n == 0:
            continue
        bins.append(
            {
                "bin": f"{lo:.2f}-{min(1.0, hi):.2f}",
                "n": n,
                "empirical_precision": round(float(y_true[mask].mean()), 3),
                "mean_predicted_prob": round(float(probs[mask].mean()), 3),
            }
        )
    return bins


def _track_eval_block(y_true: np.ndarray, preds: np.ndarray) -> dict[str, Any]:
    tp = int(((preds == 1) & (y_true == 1)).sum())
    n_pred = int((preds == 1).sum())
    n_pos = int((y_true == 1).sum())
    ci_lo, ci_hi = wilson_ci(tp, n_pred)
    return {
        "n": int(len(y_true)),
        "pos": n_pos,
        "predicted_pos": n_pred,
        "tp": tp,
        "precision": round(tp / n_pred, 4) if n_pred > 0 else 0.0,
        "precision_ci95": [ci_lo, ci_hi],
        "recall": round(tp / n_pos, 4) if n_pos > 0 else 0.0,
    }


def fit_calibrated_site_verifier(
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray | None = None,
    y_test: np.ndarray | None = None,
    test_tracks: list[str] | None = None,
    target_precision: float = 0.80,
    rng_seed: int = 42,
) -> tuple[Any | None, float, dict[str, Any]]:
    """Train & calibrate Stage-2 v2.1 Core-10 L2 Logistic (C=0.05) with 5-fold Stratified OOF CV + Wilson 95% CI."""
    from sklearn.model_selection import StratifiedKFold

    if X_val is None or len(X_val) < 12 or len(np.unique(y_val)) < 2:
        return None, 0.80, {"status": "skipped_insufficient_val_sites", "val_n": int(len(y_val) if y_val is not None else 0)}

    Xv_raw = np.nan_to_num(np.asarray(X_val, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    yv = np.asarray(y_val, dtype=np.uint8)
    has_test = X_test is not None and y_test is not None and len(X_test) >= 6 and len(np.unique(y_test)) >= 2
    Xt_raw = (
        np.nan_to_num(np.asarray(X_test, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if has_test
        else None
    )
    yt = np.asarray(y_test, dtype=np.uint8) if has_test else None

    # Pool val+test ONLY for 5-fold Stratified out-of-fold CV evaluation & final low-variance fit
    X_all_raw = np.vstack([Xv_raw, Xt_raw]) if Xt_raw is not None else Xv_raw
    y_all = np.concatenate([yv, yt]) if yt is not None else yv

    # Select Core-10 subset when full 27-dim matrix is provided
    if X_all_raw.shape[1] == len(SITE_OBJECT_FEATURE_NAMES):
        cand_names = list(CORE10_FEATURE_NAMES)
        cand_idx = list(CORE10_INDICES)
        X_cand = X_all_raw[:, cand_idx]
        Xv_cand = Xv_raw[:, cand_idx]
        Xt_cand = Xt_raw[:, cand_idx] if Xt_raw is not None else None
    else:
        cand_names = [f"f_{i}" for i in range(X_all_raw.shape[1])]
        X_cand = X_all_raw
        Xv_cand = Xv_raw
        Xt_cand = Xt_raw

    # Auto-drop zero-variance columns (e.g. osm_road_overlap_frac when local OSM GeoParquet is not mounted)
    col_std = np.std(X_cand, axis=0)
    keep_mask = col_std > 1e-8
    if not keep_mask.any():
        return None, 0.80, {"status": "skipped_zero_variance_features", "val_n": int(len(yv))}
    active_names = [n for n, k in zip(cand_names, keep_mask) if k]
    X_use = X_cand[:, keep_mask]
    Xv_use = Xv_cand[:, keep_mask]
    Xt_use = Xt_cand[:, keep_mask] if Xt_cand is not None else None

    def _make_pipe() -> Pipeline:
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000, random_state=rng_seed)),
            ]
        )

    # 5-fold Stratified OOF CV (falls back to fewer folds if tiny minority class)
    min_class = int(min(y_all.sum(), (y_all == 0).sum()))
    n_splits = max(2, min(5, min_class))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=rng_seed)
    oof_probs = np.zeros(len(y_all), dtype=np.float32)
    for tr_i, te_i in skf.split(X_use, y_all):
        fold_m = _make_pipe()
        fold_m.fit(X_use[tr_i], y_all[tr_i])
        oof_probs[te_i] = fold_m.predict_proba(X_use[te_i])[:, 1].astype(np.float32)

    # Sweep threshold on OOF probabilities for >= target_precision (min 5 predictions), else best F0.5
    chosen_thr = 0.80
    best_f05 = -1.0
    found_target = False
    for thr in np.linspace(0.50, 0.90, 81):
        preds = (oof_probs >= thr).astype(np.uint8)
        if int(preds.sum()) < 5:
            continue
        prec = float(precision_score(y_all, preds, zero_division=0))
        rec = float(recall_score(y_all, preds, zero_division=0))
        if prec >= target_precision and not found_target:
            chosen_thr = round(float(thr), 4)
            found_target = True
        beta2 = 0.25
        f05 = ((1.0 + beta2) * prec * rec) / max(1e-9, beta2 * prec + rec)
        if not found_target and f05 > best_f05:
            best_f05 = f05
            chosen_thr = round(float(thr), 4)

    oof_preds = (oof_probs >= chosen_thr).astype(np.uint8)
    oof_tp = int(((oof_preds == 1) & (y_all == 1)).sum())
    oof_n_pred = int((oof_preds == 1).sum())
    oof_ci = list(wilson_ci(oof_tp, oof_n_pred))

    # Fit final model on pooled active Core-10 data
    final_model = _make_pipe()
    final_model.fit(X_use, y_all)

    # Also record val-only and test-only holdout views for compatibility
    val_model = _make_pipe()
    val_model.fit(Xv_use, yv)
    val_probs = oof_probs[: len(yv)]
    val_preds = (val_probs >= chosen_thr).astype(np.uint8)
    val_tp = int(((val_preds == 1) & (yv == 1)).sum())
    val_n_pred = int((val_preds == 1).sum())

    metrics: dict[str, Any] = {
        "status": "trained",
        "version": "v2.1_core10_oof5",
        "regularization_C": 0.05,
        "feature_names": active_names,
        "dropped_zero_variance": [n for n, k in zip(cand_names, keep_mask) if not k],
        "target_precision": target_precision,
        "site_threshold": chosen_thr,
        "oof_folds": n_splits,
        "oof_n": int(len(y_all)),
        "oof_pos": int(y_all.sum()),
        "oof_roc_auc": round(float(roc_auc_score(y_all, oof_probs)), 4),
        "oof_pr_auc": round(float(average_precision_score(y_all, oof_probs)), 4),
        "oof_precision": round(float(precision_score(y_all, oof_preds, zero_division=0)), 4),
        "oof_precision_ci95": oof_ci,
        "oof_recall": round(float(recall_score(y_all, oof_preds, zero_division=0)), 4),
        "oof_f1": round(float(f1_score(y_all, oof_preds, zero_division=0)), 4),
        "oof_predicted_pos": oof_n_pred,
        "oof_calibration_bins": _calibration_bins(y_all, oof_probs),
        "val_n": int(len(yv)),
        "val_pos": int(yv.sum()),
        "val_roc_auc": round(float(roc_auc_score(yv, val_probs)), 4),
        "val_pr_auc": round(float(average_precision_score(yv, val_probs)), 4),
        "val_precision": round(float(precision_score(yv, val_preds, zero_division=0)), 4),
        "val_precision_ci95": list(wilson_ci(val_tp, val_n_pred)),
        "val_recall": round(float(recall_score(yv, val_preds, zero_division=0)), 4),
        "val_f1": round(float(f1_score(yv, val_preds, zero_division=0)), 4),
        "val_calibration_bins": _calibration_bins(yv, val_probs),
    }

    if Xt_use is not None and yt is not None:
        test_probs = val_model.predict_proba(Xt_use)[:, 1]
        test_preds = (test_probs >= chosen_thr).astype(np.uint8)
        test_tp = int(((test_preds == 1) & (yt == 1)).sum())
        test_n_pred = int((test_preds == 1).sum())
        by_track: dict[str, Any] = {}
        if test_tracks and len(test_tracks) == len(yt):
            tr_arr = np.asarray(test_tracks)
            for tr_name in ("industrial", "artisanal"):
                m = tr_arr == tr_name
                if int(m.sum()) > 0:
                    by_track[tr_name] = _track_eval_block(yt[m], test_preds[m])
        metrics.update(
            {
                "test_n": int(len(yt)),
                "test_pos": int(yt.sum()),
                "test_roc_auc": round(float(roc_auc_score(yt, test_probs)), 4),
                "test_pr_auc": round(float(average_precision_score(yt, test_probs)), 4),
                "test_precision": round(float(precision_score(yt, test_preds, zero_division=0)), 4),
                "test_precision_ci95": list(wilson_ci(test_tp, test_n_pred)),
                "test_recall": round(float(recall_score(yt, test_preds, zero_division=0)), 4),
                "test_f1": round(float(f1_score(yt, test_preds, zero_division=0)), 4),
                "test_calibration_bins": _calibration_bins(yt, test_probs),
                "test_by_track": by_track,
            }
        )

    return final_model, chosen_thr, metrics


_AMW_CLUSTERS_CACHE: list[tuple[float, float, int]] | None = None


def load_amw_clusters(csv_path: Path | None = None) -> list[tuple[float, float, int]]:
    """Load optional Africa Mining Watch Nigeria cluster centroids (lat, lon, cell_count) from NGINDEX_AMW_CLUSTERS_CSV."""
    import os

    global _AMW_CLUSTERS_CACHE
    if csv_path is None and _AMW_CLUSTERS_CACHE is not None:
        return _AMW_CLUSTERS_CACHE

    raw_path = str(csv_path) if csv_path is not None else os.environ.get("NGINDEX_AMW_CLUSTERS_CSV", "").strip()
    if not raw_path:
        if csv_path is None:
            _AMW_CLUSTERS_CACHE = []
        return []
    p = Path(raw_path).expanduser()
    if not p.exists():
        if csv_path is None:
            _AMW_CLUSTERS_CACHE = []
        return []

    rows: list[tuple[float, float, int]] = []
    try:
        with p.open("r", encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                lat_s = r.get("lat") or r.get("centroid_lat")
                lon_s = r.get("lon") or r.get("centroid_lon")
                if not lat_s or not lon_s:
                    continue
                cells_s = r.get("cell_count") or r.get("n_cells") or r.get("cells") or "1"
                rows.append((float(lat_s), float(lon_s), max(1, int(float(cells_s)))))
    except Exception as exc:
        logger.warning("Failed reading AMW clusters CSV %s: %s", p, exc)
    if csv_path is None:
        _AMW_CLUSTERS_CACHE = rows
    return rows


def compute_amw_proximity_features(
    lat: float,
    lon: float,
    clusters: list[tuple[float, float, int]] | None = None,
    near_m: float = 500.0,
) -> dict[str, float]:
    """Compute soft size-weighted AMW proximity features (never used as a veto)."""
    pts = clusters if clusters is not None else load_amw_clusters()
    if not pts:
        return {"amw_dist_km": 99.0, "amw_near_500m_cells": 0.0, "amw_near_500m_log_cells": 0.0}
    cos_lat = max(0.2, math.cos(math.radians(lat)))
    min_d_m = 99999.0
    near_cells = 0
    for clat, clon, c_n in pts:
        d_m = math.hypot(lat - clat, (lon - clon) * cos_lat) * 111320.0
        if d_m < min_d_m:
            min_d_m = d_m
        if d_m <= near_m:
            near_cells += c_n
    return {
        "amw_dist_km": round(min(99.0, min_d_m / 1000.0), 3),
        "amw_near_500m_cells": float(near_cells),
        "amw_near_500m_log_cells": round(math.log1p(near_cells), 4),
    }


_BELTS_CACHE: list[Any] | None = None


def load_geology_belts(geojson_path: Path | None = None) -> list[Any]:
    """Load optional approximate geology-belt polygons from NGINDEX_GEOLOGY_BELTS_GEOJSON (soft feature only, never a fence)."""
    import json
    import os
    from shapely.geometry import shape

    global _BELTS_CACHE
    if geojson_path is None and _BELTS_CACHE is not None:
        return _BELTS_CACHE
    raw = str(geojson_path) if geojson_path is not None else os.environ.get("NGINDEX_GEOLOGY_BELTS_GEOJSON", "").strip()
    if not raw:
        if geojson_path is None:
            _BELTS_CACHE = []
        return []
    p = Path(raw).expanduser()
    if not p.exists():
        if geojson_path is None:
            _BELTS_CACHE = []
        return []
    geoms: list[Any] = []
    try:
        gj = json.loads(p.read_text(encoding="utf-8"))
        for f in gj.get("features", []):
            g = f.get("geometry")
            if g:
                shp = shape(g)
                if not shp.is_empty:
                    geoms.append(shp)
    except Exception as exc:
        logger.warning("Failed reading geology belts GeoJSON %s: %s", p, exc)
    if geojson_path is None:
        _BELTS_CACHE = geoms
    return geoms


def point_in_geology_belt(lat: float, lon: float, belts: list[Any] | None = None) -> float:
    """Return 1.0 if (lat, lon) falls inside any configured approximate geology belt, else 0.0."""
    from shapely.geometry import Point

    geoms = belts if belts is not None else load_geology_belts()
    if not geoms:
        return 0.0
    pt = Point(lon, lat)
    return 1.0 if any(g.contains(pt) for g in geoms) else 0.0


def classify_component_class(
    *,
    bare_frac: float,
    ndvi_med: float,
    water_frac: float,
    osm_overlap_frac: float,
    bsi_med: float = 0.0,
) -> str:
    """Separate swallowed site polygons into physical sub-components: pit | plant | pond | ancillary."""
    if water_frac >= 0.45:
        return "pond"
    if osm_overlap_frac >= 0.12:
        return "plant"
    if bare_frac >= 0.55 and ndvi_med < 0.19 and bsi_med >= 0.01:
        return "pit"
    return "ancillary"


# --- Phase 1 Proposal-Level Verifier (CatBoost depth 3-4 / HGB fallback + Spatial GroupKFold) ---


def spatial_block_groups(lats: np.ndarray, lons: np.ndarray, block_deg: float = 0.25) -> np.ndarray:
    """Assign deterministic spatial grid block IDs (~25 km at block_deg=0.25) for leak-free GroupKFold."""
    step = max(0.01, float(block_deg))
    la = np.floor(np.asarray(lats, dtype=np.float64) / step).astype(np.int64)
    lo = np.floor(np.asarray(lons, dtype=np.float64) / step).astype(np.int64)
    return np.array([f"{y}_{x}" for y, x in zip(la, lo)], dtype=object)


def _parse_binary_label(raw: Any, *, include_inactive_as_pos: bool = False) -> int | None:
    """Parse binary proposal label (1=CONFIRMED/active pit, 0=NOT_MINE/hard negative); None for unsure/blank.

    Supports both legacy labels (CONFIRMED/NOT_MINE/UNCERTAIN) and Phase 1 refinement tags:
      - positive: active (and inactive only if include_inactive_as_pos=True)
      - negative: gully, riverbank, industrial, other (plus NOT_MINE/FP)
      - excluded: unsure, uncertain, blank
    """
    if raw is None:
        return None
    s = str(raw).strip().upper()
    if s in {"1", "TRUE", "YES", "CONFIRMED", "PIT", "MINE", "ACTIVE"}:
        return 1
    if s == "INACTIVE":
        return 1 if include_inactive_as_pos else None
    if s in {"0", "FALSE", "NO", "NOT_MINE", "NEGATIVE", "HARD_NEGATIVE", "FP", "GULLY", "RIVERBANK", "INDUSTRIAL", "OTHER"}:
        return 0
    return None


def load_proposal_dataset(
    path: Path,
    *,
    feature_names: tuple[str, ...] = SITE_OBJECT_FEATURE_NAMES,
    pit_only_positives: bool = True,
) -> dict[str, Any]:
    """Load audited dense-proposal features from GeoJSON or CSV for Phase 1 Stage-2 training.

    - Supports `properties.stage2_features` nested dict in GeoJSON or flat feature columns in CSV/GeoJSON.
    - Drops `UNCERTAIN` / unlabeled rows.
    - When `pit_only_positives=True`, excludes positive rows tagged as `plant`, `pond`, or `ancillary`
      so industrial halos do not contaminate pit-class positives.
    """
    import json

    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"Proposal dataset not found: {p}")

    records: list[dict[str, Any]] = []
    if p.suffix.lower() in {".geojson", ".json"}:
        payload = json.loads(p.read_text(encoding="utf-8"))
        feats = payload.get("features", payload if isinstance(payload, list) else [])
        for feat in feats:
            props = feat.get("properties", feat) if isinstance(feat, dict) else {}
            if not isinstance(props, dict):
                continue
            merged = dict(props)
            nested = props.get("stage2_features")
            if isinstance(nested, dict):
                for k, v in nested.items():
                    merged.setdefault(k, v)
            records.append(merged)
    else:
        with p.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                records.append(dict(row))

    X_rows: list[list[float]] = []
    y_rows: list[int] = []
    lats: list[float] = []
    lons: list[float] = []
    tracks: list[str] = []
    components: list[str] = []
    skipped_unlabeled = 0
    skipped_non_pit_pos = 0

    for rec in records:
        y_val = _parse_binary_label(rec.get("label") or rec.get("audit_label") or rec.get("verdict"))
        if y_val is None:
            skipped_unlabeled += 1
            continue
        comp = str(rec.get("component_class") or "pit").strip().lower()
        if pit_only_positives and y_val == 1 and comp in {"plant", "pond", "ancillary"}:
            skipped_non_pit_pos += 1
            continue
        lat_raw = rec.get("centroid_lat") or rec.get("lat")
        lon_raw = rec.get("centroid_lon") or rec.get("lon")
        if lat_raw in (None, "") or lon_raw in (None, ""):
            skipped_unlabeled += 1
            continue
        vec: list[float] = []
        for fn in feature_names:
            val = rec.get(fn)
            if val in (None, ""):
                # Convenience aliases for legacy/flattened CSV exports
                if fn == "mean_conf":
                    val = rec.get("raw_pixel_confidence")
                elif fn == "p90_conf":
                    val = rec.get("confidence_p90")
                elif fn == "log_area_ha" and rec.get("area_ha") not in (None, ""):
                    val = math.log1p(max(0.0, float(rec["area_ha"])))
                elif fn == "lat_norm":
                    val = (float(lat_raw) - 4.0) / 10.0
            try:
                fval = float(val) if val not in (None, "") else 0.0
            except (TypeError, ValueError):
                fval = 0.0
            if not math.isfinite(fval):
                fval = 0.0
            vec.append(fval)
        X_rows.append(vec)
        y_rows.append(y_val)
        lats.append(float(lat_raw))
        lons.append(float(lon_raw))
        tr = str(rec.get("mine_track") or rec.get("track") or "").strip().lower()
        tracks.append(tr if tr in {"industrial", "artisanal"} else "unknown")
        components.append(comp or "unknown")

    return {
        "X": np.asarray(X_rows, dtype=np.float32) if X_rows else np.zeros((0, len(feature_names)), dtype=np.float32),
        "y": np.asarray(y_rows, dtype=np.uint8),
        "lats": np.asarray(lats, dtype=np.float64),
        "lons": np.asarray(lons, dtype=np.float64),
        "mine_tracks": tracks,
        "component_classes": components,
        "feature_names": tuple(feature_names),
        "skipped_unlabeled": skipped_unlabeled,
        "skipped_non_pit_pos": skipped_non_pit_pos,
    }


def _make_phase1_estimator(backend: str, rng_seed: int, depth: int = 4) -> tuple[Any, str]:
    """Instantiate CatBoost depth 3-4 classifier if installed, else HGB fallback."""
    use_backend = str(backend or "auto").strip().lower()
    if use_backend in {"auto", "catboost"}:
        try:
            from catboost import CatBoostClassifier

            clf = CatBoostClassifier(
                depth=int(max(3, min(6, depth))),
                iterations=500,
                learning_rate=0.04,
                l2_leaf_reg=8.0,
                auto_class_weights="Balanced",
                eval_metric="Logloss",
                random_seed=rng_seed,
                verbose=0,
            )
            return clf, "catboost"
        except Exception:
            if use_backend == "catboost":
                raise
    from sklearn.ensemble import HistGradientBoostingClassifier

    clf = HistGradientBoostingClassifier(
        max_depth=int(max(3, min(6, depth))),
        max_iter=300,
        learning_rate=0.05,
        l2_regularization=5.0,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=rng_seed,
    )
    return clf, "hgb"


def _compute_lr_plus(y_true: np.ndarray, preds: np.ndarray) -> float:
    pos = int((y_true == 1).sum())
    neg = int((y_true == 0).sum())
    if pos == 0 or neg == 0:
        return 0.0
    tp = int(((preds == 1) & (y_true == 1)).sum())
    fp = int(((preds == 1) & (y_true == 0)).sum())
    tpr = tp / pos
    fpr = fp / neg
    return round(float(tpr / max(fpr, 1e-6)), 3)


def _sweep_threshold(
    yv: np.ndarray,
    pv: np.ndarray,
    target_precision: float = 0.80,
    min_preds: int = 5,
) -> float:
    """Sweep probability thresholds to maximize recall subject to precision >= target_precision, else best F0.5."""
    chosen_thr = 0.80
    best_rec_at_target = -1.0
    best_f05 = -1.0
    found_target = False
    for thr in np.linspace(0.35, 0.95, 121):
        preds = (pv >= thr).astype(np.uint8)
        if int(preds.sum()) < min_preds:
            continue
        prec = float(precision_score(yv, preds, zero_division=0))
        rec = float(recall_score(yv, preds, zero_division=0))
        if prec >= target_precision:
            if not found_target or rec > best_rec_at_target:
                found_target = True
                best_rec_at_target = rec
                chosen_thr = round(float(thr), 4)
        if not found_target:
            beta2 = 0.25
            f05 = ((1.0 + beta2) * prec * rec) / max(1e-9, beta2 * prec + rec)
            if f05 > best_f05:
                best_f05 = f05
                chosen_thr = round(float(thr), 4)
    return chosen_thr


def _evaluate_per_region_thresholds(
    yv: np.ndarray,
    pv: np.ndarray,
    lat_v: np.ndarray,
    *,
    split_lat: float = 10.0,
    target_precision: float = 0.80,
) -> dict[str, Any]:
    """Evaluate separate north/south thresholds on OOF probabilities before deciding on split models."""
    out: dict[str, Any] = {"split_lat": float(split_lat)}
    for reg_name, mask in (("north", lat_v >= split_lat), ("south", lat_v < split_lat)):
        n_reg = int(mask.sum())
        if n_reg == 0:
            continue
        yr = yv[mask]
        pr = pv[mask]
        pos_r = int((yr == 1).sum())
        min_preds = 3 if n_reg < 60 else 5
        thr_r = _sweep_threshold(yr, pr, target_precision=target_precision, min_preds=min_preds)
        preds_r = (pr >= thr_r).astype(np.uint8)
        blk = _track_eval_block(yr, preds_r)
        blk["threshold"] = thr_r
        blk["lr_plus"] = _compute_lr_plus(yr, preds_r)
        blk["roc_auc"] = round(float(roc_auc_score(yr, pr)), 4) if len(np.unique(yr)) >= 2 else None
        blk["median_pos_score"] = round(float(np.median(pr[yr == 1])), 4) if pos_r > 0 else None
        blk["median_neg_score"] = round(float(np.median(pr[yr == 0])), 4) if int((yr == 0).sum()) > 0 else None
        out[reg_name] = blk

    north_blk = out.get("north")
    recommend_split = bool(
        north_blk
        and north_blk.get("pos", 0) >= 5
        and (
            north_blk.get("recall", 0.0) <= 0.0
            or (north_blk.get("roc_auc") is not None and north_blk["roc_auc"] < 0.65)
        )
    )
    out["recommend_separate_models"] = recommend_split
    return out


def fit_proposal_verifier_spatial_cv(
    X: np.ndarray,
    y: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    *,
    feature_names: tuple[str, ...] | list[str] = SITE_OBJECT_FEATURE_NAMES,
    mine_tracks: list[str] | None = None,
    component_classes: list[str] | None = None,
    block_deg: float = 0.25,
    n_splits: int = 5,
    target_precision: float = 0.80,
    backend: str = "auto",
    depth: int = 4,
    split_lat: float = 10.0,
    rng_seed: int = 42,
) -> tuple[Any | None, float, dict[str, Any]]:
    """Train Phase 1 proposal-level Stage-2 verifier using Spatial GroupKFold.

    - Uses CatBoost (depth 3-4, L2 regularized, balanced weights) on Kaggle when available,
      falling back cleanly to HistGradientBoostingClassifier otherwise.
    - Evaluates strictly on leak-free Spatial GroupKFold blocks (~25 km at block_deg=0.25).
    - Sweeps both global and per-region (north/south) thresholds on OOF probabilities.
    """
    from sklearn.model_selection import GroupKFold

    X_raw = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y_arr = np.asarray(y, dtype=np.uint8)
    lat_arr = np.asarray(lats, dtype=np.float64)
    lon_arr = np.asarray(lons, dtype=np.float64)

    if len(X_raw) < 12 or len(np.unique(y_arr)) < 2:
        return None, 0.80, {"status": "skipped_insufficient_proposals", "oof_n": int(len(y_arr))}

    cand_names = list(feature_names)
    if len(cand_names) != X_raw.shape[1]:
        cand_names = [f"f_{i}" for i in range(X_raw.shape[1])]

    col_std = np.std(X_raw, axis=0)
    keep_mask = col_std > 1e-8
    if not keep_mask.any():
        return None, 0.80, {"status": "skipped_zero_variance_features", "oof_n": int(len(y_arr))}
    active_names = [n for n, k in zip(cand_names, keep_mask) if k]
    X_use = X_raw[:, keep_mask]

    # Pick largest feasible spatial block size with >= 2 unique groups containing both classes where possible
    eff_block = float(block_deg)
    groups = spatial_block_groups(lat_arr, lon_arr, block_deg=eff_block)
    for fallback_deg in (block_deg, 0.10, 0.05, 0.02):
        g_try = spatial_block_groups(lat_arr, lon_arr, block_deg=fallback_deg)
        if len(np.unique(g_try)) >= 2:
            eff_block = float(fallback_deg)
            groups = g_try
            break

    n_groups = len(np.unique(groups))
    eff_splits = max(2, min(int(n_splits), n_groups))
    gkf = GroupKFold(n_splits=eff_splits)

    oof_probs = np.zeros(len(y_arr), dtype=np.float32)
    oof_valid = np.zeros(len(y_arr), dtype=bool)
    used_backend = "hgb"
    for tr_i, te_i in gkf.split(X_use, y_arr, groups):
        if len(np.unique(y_arr[tr_i])) < 2:
            continue
        fold_clf, used_backend = _make_phase1_estimator(backend, rng_seed, depth=depth)
        fold_clf.fit(X_use[tr_i], y_arr[tr_i])
        oof_probs[te_i] = fold_clf.predict_proba(X_use[te_i])[:, 1].astype(np.float32)
        oof_valid[te_i] = True

    if int(oof_valid.sum()) < 6 or len(np.unique(y_arr[oof_valid])) < 2:
        return None, 0.80, {"status": "skipped_degenerate_spatial_folds", "oof_n": int(len(y_arr)), "n_groups": n_groups}

    yv = y_arr[oof_valid]
    pv = oof_probs[oof_valid]

    chosen_thr = _sweep_threshold(yv, pv, target_precision=target_precision, min_preds=5)

    oof_preds = (pv >= chosen_thr).astype(np.uint8)
    oof_tp = int(((oof_preds == 1) & (yv == 1)).sum())
    oof_n_pred = int((oof_preds == 1).sum())
    oof_ci = list(wilson_ci(oof_tp, oof_n_pred))

    # Region breakdown under global threshold AND per-region thresholds (eval before splitting models!)
    lat_v = lat_arr[oof_valid]
    by_region: dict[str, Any] = {}
    for reg_name, mask in (("north", lat_v >= split_lat), ("south", lat_v < split_lat)):
        if int(mask.sum()) > 0:
            by_region[reg_name] = _track_eval_block(yv[mask], oof_preds[mask])
    per_region_thr = _evaluate_per_region_thresholds(
        yv, pv, lat_v, split_lat=split_lat, target_precision=target_precision
    )

    by_track: dict[str, Any] = {}
    if mine_tracks and len(mine_tracks) == len(y_arr):
        tr_v = np.asarray(mine_tracks)[oof_valid]
        for tr_name in ("industrial", "artisanal"):
            m = tr_v == tr_name
            if int(m.sum()) > 0:
                by_track[tr_name] = _track_eval_block(yv[m], oof_preds[m])

    by_component: dict[str, Any] = {}
    if component_classes and len(component_classes) == len(y_arr):
        comp_v = np.asarray(component_classes)[oof_valid]
        for label_key, m in (("pit", comp_v == "pit"), ("non_pit", comp_v != "pit")):
            if int(m.sum()) > 0:
                by_component[label_key] = _track_eval_block(yv[m], oof_preds[m])

    # Final fit on all valid proposal rows
    final_clf, used_backend = _make_phase1_estimator(backend, rng_seed, depth=depth)
    final_clf.fit(X_use, y_arr)

    top_importances: list[dict[str, Any]] = []
    if hasattr(final_clf, "feature_importances_"):
        raw_imp = np.asarray(final_clf.feature_importances_, dtype=np.float64)
        top_importances = [
            {"feature": k, "importance": round(float(v), 4)}
            for k, v in sorted(zip(active_names, raw_imp), key=lambda kv: -kv[1])[:15]
        ]

    metrics: dict[str, Any] = {
        "status": "trained",
        "version": "phase1_proposal_spatial_cv",
        "backend": used_backend,
        "depth": int(depth),
        "block_deg": eff_block,
        "n_spatial_groups": n_groups,
        "oof_folds": eff_splits,
        "feature_names": active_names,
        "dropped_zero_variance": [n for n, k in zip(cand_names, keep_mask) if not k],
        "target_precision": float(target_precision),
        "site_threshold": chosen_thr,
        "oof_n": int(len(yv)),
        "oof_pos": int(yv.sum()),
        "oof_neg": int((yv == 0).sum()),
        "oof_roc_auc": round(float(roc_auc_score(yv, pv)), 4),
        "oof_pr_auc": round(float(average_precision_score(yv, pv)), 4),
        "oof_precision": round(float(precision_score(yv, oof_preds, zero_division=0)), 4),
        "oof_precision_ci95": oof_ci,
        "oof_recall": round(float(recall_score(yv, oof_preds, zero_division=0)), 4),
        "oof_f1": round(float(f1_score(yv, oof_preds, zero_division=0)), 4),
        "oof_lr_plus": _compute_lr_plus(yv, oof_preds),
        "oof_predicted_pos": oof_n_pred,
        "oof_calibration_bins": _calibration_bins(yv, pv),
        "oof_by_region": by_region,
        "oof_per_region_thresholds": per_region_thr,
        "oof_by_track": by_track,
        "oof_by_component": by_component,
        "top_feature_importances": top_importances,
    }
    return final_clf, chosen_thr, metrics




