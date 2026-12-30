"""Master-labels ingestion (split-safe, deduped, conflict-filtered) and Stage-2 calibrated site-level verifier."""

from __future__ import annotations

import csv
import logging
import math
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
)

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
                    raw_rows.append(
                        {
                            "site_id": str(row.get("site_id") or f"{cp.stem}_{len(raw_rows)}"),
                            "lat": float(lat_s),
                            "lon": float(lon_s),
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
) -> np.ndarray:
    """Pack the 18 site-level object features in canonical SITE_OBJECT_FEATURE_NAMES order."""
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
        ],
        dtype=np.float32,
    )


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


def fit_calibrated_site_verifier(
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray | None = None,
    y_test: np.ndarray | None = None,
    target_precision: float = 0.80,
    rng_seed: int = 42,
) -> tuple[Any | None, float, dict[str, Any]]:
    """Train & calibrate Stage-2 site-level verifier on val split and report unbiased test metrics."""
    if X_val is None or len(X_val) < 12 or len(np.unique(y_val)) < 2:
        return None, 0.65, {"status": "skipped_insufficient_val_sites", "val_n": int(len(y_val) if y_val is not None else 0)}

    Xv = np.nan_to_num(np.asarray(X_val, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    yv = np.asarray(y_val, dtype=np.uint8)
    n_pos = int(yv.sum())
    n_neg = int((yv == 0).sum())

    base_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.4, class_weight="balanced", max_iter=500, random_state=rng_seed)),
        ]
    )

    if n_pos >= 9 and n_neg >= 9:
        cv_folds = 3 if min(n_pos, n_neg) >= 9 else 2
        model: Any = CalibratedClassifierCV(base_pipe, method="sigmoid", cv=cv_folds)
        model.fit(Xv, yv)
    else:
        base_pipe.fit(Xv, yv)
        model = base_pipe

    val_probs = model.predict_proba(Xv)[:, 1]

    # Pick lowest threshold achieving >= target_precision on val (with >=2 predictions), else best F0.5
    chosen_thr = 0.65
    best_f05 = -1.0
    found_target = False
    for thr in np.linspace(0.45, 0.92, 48):
        preds = (val_probs >= thr).astype(np.uint8)
        if int(preds.sum()) < 2:
            continue
        prec = float(precision_score(yv, preds, zero_division=0))
        rec = float(recall_score(yv, preds, zero_division=0))
        if prec >= target_precision and not found_target:
            chosen_thr = round(float(thr), 3)
            found_target = True
        beta2 = 0.25
        f05 = ((1.0 + beta2) * prec * rec) / max(1e-9, beta2 * prec + rec)
        if not found_target and f05 > best_f05:
            best_f05 = f05
            chosen_thr = round(float(thr), 3)

    val_preds = (val_probs >= chosen_thr).astype(np.uint8)
    metrics: dict[str, Any] = {
        "status": "trained",
        "feature_names": list(SITE_OBJECT_FEATURE_NAMES),
        "target_precision": target_precision,
        "site_threshold": chosen_thr,
        "val_n": int(len(yv)),
        "val_pos": n_pos,
        "val_roc_auc": round(float(roc_auc_score(yv, val_probs)), 4),
        "val_pr_auc": round(float(average_precision_score(yv, val_probs)), 4),
        "val_precision": round(float(precision_score(yv, val_preds, zero_division=0)), 4),
        "val_recall": round(float(recall_score(yv, val_preds, zero_division=0)), 4),
        "val_f1": round(float(f1_score(yv, val_preds, zero_division=0)), 4),
        "val_calibration_bins": _calibration_bins(yv, val_probs),
    }

    if X_test is not None and y_test is not None and len(X_test) >= 6 and len(np.unique(y_test)) >= 2:
        Xt = np.nan_to_num(np.asarray(X_test, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        yt = np.asarray(y_test, dtype=np.uint8)
        test_probs = model.predict_proba(Xt)[:, 1]
        test_preds = (test_probs >= chosen_thr).astype(np.uint8)
        metrics.update(
            {
                "test_n": int(len(yt)),
                "test_pos": int(yt.sum()),
                "test_roc_auc": round(float(roc_auc_score(yt, test_probs)), 4),
                "test_pr_auc": round(float(average_precision_score(yt, test_probs)), 4),
                "test_precision": round(float(precision_score(yt, test_preds, zero_division=0)), 4),
                "test_recall": round(float(recall_score(yt, test_preds, zero_division=0)), 4),
                "test_f1": round(float(f1_score(yt, test_preds, zero_division=0)), 4),
                "test_calibration_bins": _calibration_bins(yt, test_probs),
            }
        )

    return model, chosen_thr, metrics
