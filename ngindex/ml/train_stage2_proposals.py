"""Phase 1 standalone CLI: train proposal-level Stage-2 verifier (CatBoost / HGB) with Spatial GroupKFold."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib

from ngindex.ml.site_verifier import fit_proposal_verifier_spatial_cv, load_proposal_dataset

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train Phase 1 proposal-level Stage-2 verifier with Spatial GroupKFold."
    )
    p.add_argument(
        "--proposals",
        required=True,
        help="Path to audited dense-proposal GeoJSON or CSV (with label CONFIRMED/NOT_MINE).",
    )
    p.add_argument(
        "--metrics-out",
        default="stage2_phase1_metrics.json",
        help="Path to write Spatial GroupKFold metrics JSON.",
    )
    p.add_argument(
        "--base-bundle",
        default="",
        help="Optional existing detector .joblib bundle whose Stage-2 verifier will be replaced into --model-out.",
    )
    p.add_argument(
        "--model-out",
        default="",
        help="Optional output path for the patched detector .joblib bundle (never overwrites repo default unless explicit).",
    )
    p.add_argument("--block-deg", type=float, default=0.25, help="Spatial grid block size in degrees (~25 km at 0.25).")
    p.add_argument("--splits", type=int, default=5, help="Number of Spatial GroupKFold splits.")
    p.add_argument("--target-precision", type=float, default=0.80, help="Target strict pit precision for threshold sweep.")
    p.add_argument("--backend", choices=("auto", "catboost", "hgb"), default="auto", help="Model backend.")
    p.add_argument("--depth", type=int, default=4, help="Tree depth (3-4 recommended).")
    p.add_argument("--include-non-pit-pos", action="store_true", help="Do not exclude plant/pond/ancillary positives.")
    p.add_argument("--recall-denom", type=int, default=48, help="Pinned holdout positive denominator for comparable recall reporting.")
    p.add_argument("--total-confirmed-ref", type=int, default=532, help="Pinned total confirmed label corpus reference count.")
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)

    ds = load_proposal_dataset(
        Path(args.proposals),
        pit_only_positives=not args.include_non_pit_pos,
    )
    logger.info(
        "Loaded %d proposals (pos=%d, neg=%d, skipped_unlabeled=%d, skipped_non_pit_pos=%d)",
        len(ds["y"]),
        int(ds["y"].sum()),
        int((ds["y"] == 0).sum()),
        ds["skipped_unlabeled"],
        ds["skipped_non_pit_pos"],
    )

    clf, thr, metrics = fit_proposal_verifier_spatial_cv(
        ds["X"],
        ds["y"],
        ds["lats"],
        ds["lons"],
        feature_names=ds["feature_names"],
        mine_tracks=ds["mine_tracks"],
        component_classes=ds["component_classes"],
        block_deg=args.block_deg,
        n_splits=args.splits,
        target_precision=args.target_precision,
        backend=args.backend,
        depth=args.depth,
        rng_seed=args.seed,
    )
    metrics["proposal_source"] = str(Path(args.proposals).name)
    metrics["skipped_unlabeled"] = ds["skipped_unlabeled"]
    metrics["skipped_non_pit_pos"] = ds["skipped_non_pit_pos"]
    metrics["recall_denominator_holdout"] = int(args.recall_denom)
    metrics["total_confirmed_corpus_ref"] = int(args.total_confirmed_ref)
    if args.recall_denom > 0 and metrics.get("oof_pos"):
        oof_tp_est = round(float(metrics.get("oof_recall", 0.0)) * int(metrics["oof_pos"]))
        metrics["recall_vs_holdout_denom"] = round(oof_tp_est / float(args.recall_denom), 4)

    metrics_path = Path(args.metrics_out).expanduser()
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("Wrote Phase 1 metrics to %s (status=%s, backend=%s, oof_roc=%.4f, oof_prec=%.4f, oof_rec=%.4f, lr+=%s)",
                metrics_path,
                metrics.get("status"),
                metrics.get("backend"),
                metrics.get("oof_roc_auc", 0.0),
                metrics.get("oof_precision", 0.0),
                metrics.get("oof_recall", 0.0),
                metrics.get("oof_lr_plus"))

    if clf is not None and args.model_out:
        out_path = Path(args.model_out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if args.base_bundle:
            bundle: dict[str, Any] = joblib.load(Path(args.base_bundle).expanduser())
        else:
            bundle = {}
        bundle["site_verifier"] = clf
        bundle["site_threshold"] = float(thr)
        bundle["site_object_features"] = tuple(metrics["feature_names"])
        bundle.setdefault("metrics", {})["stage2_phase1"] = metrics
        joblib.dump(bundle, out_path, compress=3)
        logger.info("Saved Phase 1 bundle to %s (site_threshold=%.4f)", out_path, thr)

    return 0 if clf is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
