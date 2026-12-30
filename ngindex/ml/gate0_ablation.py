"""Gate 0 diagnostic CLI: 2x2 pre-R3 vs R3 Spatial GroupKFold ablation and North/South Stage-1 proposal recall."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from pathlib import Path
from typing import Any

from ngindex.ml.site_verifier import fit_proposal_verifier_spatial_cv, load_proposal_dataset

logger = logging.getLogger(__name__)


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def _load_points(path: Path) -> list[dict[str, Any]]:
    p = Path(path).expanduser()
    pts: list[dict[str, Any]] = []
    if p.suffix.lower() in {".geojson", ".json"}:
        gj = json.loads(p.read_text(encoding="utf-8"))
        for f in gj.get("features", []):
            pr = f.get("properties") or {}
            lat_s = pr.get("centroid_lat") or pr.get("lat")
            lon_s = pr.get("centroid_lon") or pr.get("lon")
            if lat_s in (None, "") or lon_s in (None, ""):
                continue
            pts.append({"lat": float(lat_s), "lon": float(lon_s), "id": str(pr.get("site_id") or pr.get("aoi_name") or ""), "label": str(pr.get("label") or "")})
    else:
        with p.open("r", encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                lat_s = r.get("centroid_lat") or r.get("lat")
                lon_s = r.get("centroid_lon") or r.get("lon")
                if lat_s in (None, "") or lon_s in (None, ""):
                    continue
                pts.append({"lat": float(lat_s), "lon": float(lon_s), "id": str(r.get("site_id") or r.get("aoi_name") or ""), "label": str(r.get("label") or "")})
    return pts


def compute_stage1_proposal_recall(
    confirmed_pts: list[dict[str, Any]],
    proposal_pts: list[dict[str, Any]],
    *,
    match_radius_m: float = 300.0,
    split_lat: float = 10.0,
) -> dict[str, Any]:
    """Measure how many confirmed pits are actually emitted by Stage-1 dense proposals, split North vs South."""
    out: dict[str, Any] = {"match_radius_m": float(match_radius_m), "split_lat": float(split_lat)}
    missed: list[dict[str, Any]] = []

    for region, pred_fn in (
        ("all", lambda pt: True),
        ("north", lambda pt: pt["lat"] >= split_lat),
        ("south", lambda pt: pt["lat"] < split_lat),
    ):
        subset = [pt for pt in confirmed_pts if pred_fn(pt)]
        hits = 0
        for pt in subset:
            found = any(_haversine_m(pt["lat"], pt["lon"], q["lat"], q["lon"]) <= match_radius_m for q in proposal_pts)
            if found:
                hits += 1
            elif region == "all":
                missed.append({"id": pt["id"], "lat": round(pt["lat"], 5), "lon": round(pt["lon"], 5), "region": "north" if pt["lat"] >= split_lat else "south"})
        n_sub = len(subset)
        out[region] = {
            "confirmed_n": n_sub,
            "emitted_hits": hits,
            "missed_n": n_sub - hits,
            "stage1_recall": round(hits / n_sub, 4) if n_sub > 0 else 0.0,
        }
    out["missed_sample"] = missed[:40]
    return out


def _eval_one_dataset(path: Path, *, block_deg: float, backend: str, depth: int, target_precision: float, split_lat: float) -> dict[str, Any]:
    ds = load_proposal_dataset(path, pit_only_positives=True)
    _, thr, metrics = fit_proposal_verifier_spatial_cv(
        ds["X"],
        ds["y"],
        ds["lats"],
        ds["lons"],
        feature_names=ds["feature_names"],
        mine_tracks=ds["mine_tracks"],
        component_classes=ds["component_classes"],
        block_deg=block_deg,
        target_precision=target_precision,
        backend=backend,
        depth=depth,
        split_lat=split_lat,
    )
    return {
        "source": str(path.name),
        "threshold": thr,
        "oof_n": metrics.get("oof_n"),
        "oof_pos": metrics.get("oof_pos"),
        "oof_neg": metrics.get("oof_neg"),
        "oof_roc_auc": metrics.get("oof_roc_auc"),
        "oof_pr_auc": metrics.get("oof_pr_auc"),
        "oof_precision": metrics.get("oof_precision"),
        "oof_precision_ci95": metrics.get("oof_precision_ci95"),
        "oof_recall": metrics.get("oof_recall"),
        "oof_lr_plus": metrics.get("oof_lr_plus"),
        "oof_by_region": metrics.get("oof_by_region"),
        "oof_per_region_thresholds": metrics.get("oof_per_region_thresholds"),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Gate 0: pre-R3 vs R3 2x2 ablation and North/South Stage-1 proposal recall.")
    p.add_argument("--pre-r3", required=True, help="Audited proposals GeoJSON/CSV before Round 3.")
    p.add_argument("--with-r3", required=True, help="Audited proposals GeoJSON/CSV including Round 3.")
    p.add_argument("--confirmed-sites", default="", help="Optional confirmed sites GeoJSON/CSV for Stage-1 recall gate.")
    p.add_argument("--stage1-proposals", default="", help="Optional raw Stage-1 dense proposals GeoJSON/CSV.")
    p.add_argument("--match-radius-m", type=float, default=300.0)
    p.add_argument("--block-deg", type=float, default=0.5)
    p.add_argument("--backend", choices=("auto", "catboost", "hgb"), default="auto")
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--target-precision", type=float, default=0.80)
    p.add_argument("--split-lat", type=float, default=10.0)
    p.add_argument("--recall-denom", type=int, default=48)
    p.add_argument("--total-confirmed-ref", type=int, default=532)
    p.add_argument("--out-json", default="gate0_report.json")
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)

    report: dict[str, Any] = {
        "recall_denominator_holdout": int(args.recall_denom),
        "total_confirmed_corpus_ref": int(args.total_confirmed_ref),
        "pre_r3": _eval_one_dataset(
            Path(args.pre_r3),
            block_deg=args.block_deg,
            backend=args.backend,
            depth=args.depth,
            target_precision=args.target_precision,
            split_lat=args.split_lat,
        ),
        "with_r3": _eval_one_dataset(
            Path(args.with_r3),
            block_deg=args.block_deg,
            backend=args.backend,
            depth=args.depth,
            target_precision=args.target_precision,
            split_lat=args.split_lat,
        ),
    }
    if args.confirmed_sites and args.stage1_proposals:
        report["stage1_proposal_recall"] = compute_stage1_proposal_recall(
            _load_points(Path(args.confirmed_sites)),
            _load_points(Path(args.stage1_proposals)),
            match_radius_m=args.match_radius_m,
            split_lat=args.split_lat,
        )

    out_path = Path(args.out_json).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Wrote Gate 0 report to %s", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
