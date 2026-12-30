"""Build leak-free, spatially balanced hard-negative audit queues (300-400/round) from dense sweep GeoJSON."""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Any

from ngindex.ml.site_verifier import spatial_block_groups

logger = logging.getLogger(__name__)

ALLOWED_AUDIT_TAGS: tuple[str, ...] = (
    "active",
    "inactive",
    "gully",
    "riverbank",
    "industrial",
    "other",
    "unsure",
)


def _norm(val: Any) -> str:
    return str(val or "").strip().lower()


def _load_frozen_blocks(path: Path | None, block_deg: float) -> set[str]:
    if path is None or not path.exists():
        return set()
    blocks: set[str] = set()
    with path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            bid = str(row.get("block_id") or "").strip()
            if bid:
                blocks.add(bid)
                continue
            lat_s = row.get("lat") or row.get("centroid_lat")
            lon_s = row.get("lon") or row.get("centroid_lon")
            if lat_s and lon_s:
                g = spatial_block_groups([float(lat_s)], [float(lon_s)], block_deg=block_deg)
                blocks.add(str(g[0]))
    return blocks


def _proposal_score(props: dict[str, Any]) -> float:
    for key in ("confidence", "raw_pixel_confidence", "confidence_p90"):
        val = props.get(key)
        if val not in (None, ""):
            try:
                return float(val)
            except (TypeError, ValueError):
                pass
    return 0.0


def build_harvest_queue(
    features: list[dict[str, Any]],
    *,
    target_n: int = 350,
    score_min: float = 0.45,
    score_max: float = 0.80,
    mid_min: float = 0.50,
    mid_max: float = 0.72,
    mid_share: float = 0.70,
    max_per_aoi: int = 3,
    min_spacing_deg: float = 0.004,
    freeze_states: set[str] | None = None,
    freeze_lgas: set[str] | None = None,
    freeze_blocks: set[str] | None = None,
    block_deg: float = 0.25,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select a round of 300-400 spatially spread, mid-score-biased proposals outside frozen test regions."""
    f_states = {_norm(s) for s in (freeze_states or set()) if _norm(s)}
    f_lgas = {_norm(l) for l in (freeze_lgas or set()) if _norm(l)}
    f_blocks = set(freeze_blocks or set())

    skipped_frozen = 0
    skipped_score = 0
    eligible_mid: dict[str, list[dict[str, Any]]] = {}
    eligible_edge: dict[str, list[dict[str, Any]]] = {}

    for feat in features:
        props = feat.get("properties") or {}
        lat_raw = props.get("centroid_lat") or props.get("lat")
        lon_raw = props.get("centroid_lon") or props.get("lon")
        if lat_raw in (None, "") or lon_raw in (None, ""):
            continue
        lat_f, lon_f = float(lat_raw), float(lon_raw)
        st = _norm(props.get("state"))
        lga = _norm(props.get("lga"))
        blk = str(spatial_block_groups([lat_f], [lon_f], block_deg=block_deg)[0])

        if (st and st in f_states) or (lga and lga in f_lgas) or (blk in f_blocks):
            skipped_frozen += 1
            continue

        sc = _proposal_score(props)
        if sc < score_min or sc > score_max:
            skipped_score += 1
            continue

        state_key = st or "unknown"
        if mid_min <= sc <= mid_max:
            eligible_mid.setdefault(state_key, []).append(feat)
        else:
            eligible_edge.setdefault(state_key, []).append(feat)

    # Sort each state bucket closest to mid-band center first for hard decision-boundary coverage
    mid_center = 0.5 * (mid_min + mid_max)
    for bucket_map in (eligible_mid, eligible_edge):
        for k, items in bucket_map.items():
            items.sort(key=lambda f: abs(_proposal_score(f.get("properties") or {}) - mid_center))

    chosen: list[dict[str, Any]] = []
    aoi_counts: dict[str, int] = {}
    chosen_coords: list[tuple[float, float]] = []

    def _round_robin_pick(bucket_map: dict[str, list[dict[str, Any]]], quota: int) -> None:
        if quota <= 0 or not bucket_map:
            return
        keys = sorted(bucket_map.keys())
        idx_map = {k: 0 for k in keys}
        added = 0
        while added < quota and keys:
            progressed = False
            for k in list(keys):
                items = bucket_map[k]
                while idx_map[k] < len(items):
                    cand = items[idx_map[k]]
                    idx_map[k] += 1
                    pr = cand.get("properties") or {}
                    aoi = _norm(pr.get("aoi_name") or pr.get("lga") or k)
                    if aoi_counts.get(aoi, 0) >= max_per_aoi:
                        continue
                    lat_f = float(pr.get("centroid_lat") or pr.get("lat"))
                    lon_f = float(pr.get("centroid_lon") or pr.get("lon"))
                    if any(abs(lat_f - clat) < min_spacing_deg and abs(lon_f - clon) < min_spacing_deg for clat, clon in chosen_coords):
                        continue
                    chosen.append(cand)
                    aoi_counts[aoi] = aoi_counts.get(aoi, 0) + 1
                    chosen_coords.append((lat_f, lon_f))
                    added += 1
                    progressed = True
                    break
                if idx_map[k] >= len(items):
                    keys.remove(k)
                if added >= quota:
                    break
            if not progressed:
                break

    mid_quota = int(round(target_n * max(0.0, min(1.0, mid_share))))
    _round_robin_pick(eligible_mid, mid_quota)
    _round_robin_pick(eligible_edge, target_n - len(chosen))
    # Top up from remaining mid-band if edge pool was smaller than remaining quota
    if len(chosen) < target_n:
        _round_robin_pick(eligible_mid, target_n - len(chosen))

    state_counts: dict[str, int] = {}
    for f in chosen:
        st = _norm((f.get("properties") or {}).get("state")) or "unknown"
        state_counts[st] = state_counts.get(st, 0) + 1

    summary = {
        "input_features": len(features),
        "selected_n": len(chosen),
        "skipped_frozen_test_region": skipped_frozen,
        "skipped_out_of_score_band": skipped_score,
        "max_per_aoi": max_per_aoi,
        "score_band": [score_min, score_max],
        "mid_band": [mid_min, mid_max],
        "state_counts": dict(sorted(state_counts.items())),
        "allowed_audit_tags": list(ALLOWED_AUDIT_TAGS),
    }
    return chosen, summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build leak-free hard-negative audit queue from dense sweep GeoJSON.")
    p.add_argument("--proposals-in", required=True, help="Input dense sweep GeoJSON.")
    p.add_argument("--out-geojson", required=True, help="Output sampled GeoJSON (preserves stage2_features).")
    p.add_argument("--out-csv", required=True, help="Output audit sheet CSV with blank audit_tag column.")
    p.add_argument("--target-n", type=int, default=350, help="Target batch size (recommended 300-400/round).")
    p.add_argument("--max-per-aoi", type=int, default=3, help="Cap selected proposals per AOI/site.")
    p.add_argument("--min-spacing-deg", type=float, default=0.004, help="Min coordinate spacing (~440 m).")
    p.add_argument("--score-min", type=float, default=0.45)
    p.add_argument("--score-max", type=float, default=0.80)
    p.add_argument("--mid-min", type=float, default=0.50)
    p.add_argument("--mid-max", type=float, default=0.72)
    p.add_argument("--mid-share", type=float, default=0.70)
    p.add_argument("--freeze-states", default="", help="Comma-separated test states to exclude completely.")
    p.add_argument("--freeze-lgas", default="", help="Comma-separated test LGAs to exclude completely.")
    p.add_argument("--freeze-blocks-csv", default="", help="Optional CSV of frozen block_id or lat,lon test sites.")
    p.add_argument("--block-deg", type=float, default=0.25)
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)

    payload = json.loads(Path(args.proposals_in).expanduser().read_text(encoding="utf-8"))
    features = payload.get("features", [])
    freeze_states = {s.strip() for s in args.freeze_states.split(",") if s.strip()}
    freeze_lgas = {s.strip() for s in args.freeze_lgas.split(",") if s.strip()}
    freeze_blocks = _load_frozen_blocks(
        Path(args.freeze_blocks_csv).expanduser() if args.freeze_blocks_csv else None,
        block_deg=args.block_deg,
    )

    chosen, summary = build_harvest_queue(
        features,
        target_n=args.target_n,
        score_min=args.score_min,
        score_max=args.score_max,
        mid_min=args.mid_min,
        mid_max=args.mid_max,
        mid_share=args.mid_share,
        max_per_aoi=args.max_per_aoi,
        min_spacing_deg=args.min_spacing_deg,
        freeze_states=freeze_states,
        freeze_lgas=freeze_lgas,
        freeze_blocks=freeze_blocks,
        block_deg=args.block_deg,
    )

    out_gj = Path(args.out_geojson).expanduser()
    out_gj.parent.mkdir(parents=True, exist_ok=True)
    out_gj.write_text(
        json.dumps({"type": "FeatureCollection", "metadata": summary, "features": chosen}, indent=2),
        encoding="utf-8",
    )

    out_csv = Path(args.out_csv).expanduser()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "queue_id",
        "state",
        "lga",
        "aoi_name",
        "centroid_lat",
        "centroid_lon",
        "confidence",
        "raw_pixel_confidence",
        "area_ha",
        "component_class",
        "osm_overlap_frac",
        "osm_road_overlap_frac",
        "audit_tag",
        "notes",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        for idx, feat in enumerate(chosen, start=1):
            pr = feat.get("properties") or {}
            writer.writerow(
                {
                    "queue_id": f"Q-{idx:04d}",
                    "state": pr.get("state", ""),
                    "lga": pr.get("lga", ""),
                    "aoi_name": pr.get("aoi_name", ""),
                    "centroid_lat": pr.get("centroid_lat", ""),
                    "centroid_lon": pr.get("centroid_lon", ""),
                    "confidence": pr.get("confidence", ""),
                    "raw_pixel_confidence": pr.get("raw_pixel_confidence", ""),
                    "area_ha": pr.get("area_ha", ""),
                    "component_class": pr.get("component_class", ""),
                    "osm_overlap_frac": pr.get("osm_overlap_frac", ""),
                    "osm_road_overlap_frac": pr.get("osm_road_overlap_frac", ""),
                    "audit_tag": "",
                    "notes": "",
                }
            )

    logger.info("Harvest queue built: %s", json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
