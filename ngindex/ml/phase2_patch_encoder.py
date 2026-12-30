"""Phase 2: 2D context patch-crop exporter, frozen pretrained vision encoder, and leak-free Spatial GroupKFold ablation.

Subcommands:
  export  Extract centered (C, P, P) context patches (RGB + SWIR16 + NDVI + BSI + Stage-1 prob + optional mask)
          for audited proposals into a compact float16 .npz archive.
  embed   Compute frozen pretrained vision embeddings (dual-view RGB + false-color SWIR/NDVI/BSI) on Kaggle GPU
          using resnet50 / convnext_tiny / dinov2_vits14, or pure-numpy spatial/radial stats fallback.
  eval    Compare (1) tabular_only, (2) embed_probe_only, and (3) tabular_plus_embed_oof (CatBoost/HGB) on the
          exact same Spatial GroupKFold blocks, with inside-fold PCA/probe fitting and north/south thresholds.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from pyproj import Transformer
from rasterio.transform import rowcol
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ngindex.ml.site_verifier import (
    SITE_OBJECT_FEATURE_NAMES,
    _compute_lr_plus,
    _evaluate_per_region_thresholds,
    _make_phase1_estimator,
    _sweep_threshold,
    _track_eval_block,
    load_proposal_dataset,
    spatial_block_groups,
    wilson_ci,
)
from ngindex.satellite.sentinel2_cog import FEATURE_NAMES

logger = logging.getLogger(__name__)

FEAT_IDX = {name: i for i, name in enumerate(FEATURE_NAMES)}
PATCH_CHANNEL_NAMES: tuple[str, ...] = (
    "red",
    "green",
    "blue",
    "swir16",
    "ndvi_now",
    "bsi_now",
    "stage1_prob",
    "proposal_mask",
)


def extract_proposal_patch(
    chip: Any,
    lat: float,
    lon: float,
    *,
    prob_map: np.ndarray | None = None,
    proposal_mask: np.ndarray | None = None,
    patch_size: int = 64,
) -> np.ndarray:
    """Extract a zero-padded centered (8, patch_size, patch_size) float32 context patch from a SentinelChip."""
    p = int(max(16, patch_size))
    half = p // 2
    out = np.zeros((len(PATCH_CHANNEL_NAMES), p, p), dtype=np.float32)

    transformer = Transformer.from_crs("EPSG:4326", chip.crs, always_xy=True)
    x_utm, y_utm = transformer.transform(float(lon), float(lat))
    cy, cx = rowcol(chip.transform, x_utm, y_utm)
    cy, cx = int(cy), int(cx)

    h, w = int(chip.height), int(chip.width)
    y0_src, y1_src = max(0, cy - half), min(h, cy - half + p)
    x0_src, x1_src = max(0, cx - half), min(w, cx - half + p)
    if y1_src <= y0_src or x1_src <= x0_src:
        return out

    y0_dst = y0_src - (cy - half)
    y1_dst = y0_dst + (y1_src - y0_src)
    x0_dst = x0_src - (cx - half)
    x1_dst = x0_dst + (x1_src - x0_src)

    for ci, fname in enumerate(("red", "green", "blue", "swir16", "ndvi_now", "bsi_now")):
        idx = FEAT_IDX[fname]
        src = chip.features[idx, y0_src:y1_src, x0_src:x1_src]
        out[ci, y0_dst:y1_dst, x0_dst:x1_dst] = np.nan_to_num(src, nan=0.0, posinf=0.0, neginf=0.0)

    if prob_map is not None:
        src_p = prob_map[y0_src:y1_src, x0_src:x1_src]
        out[6, y0_dst:y1_dst, x0_dst:x1_dst] = np.nan_to_num(src_p, nan=0.0, posinf=0.0, neginf=0.0)

    if proposal_mask is not None:
        src_m = proposal_mask[y0_src:y1_src, x0_src:x1_src].astype(np.float32)
        out[7, y0_dst:y1_dst, x0_dst:x1_dst] = src_m

    return out


def compute_spatial_radial_stats_embeddings(patches: np.ndarray) -> np.ndarray:
    """Pure-numpy multi-ring spatial/gradient context embeddings (core vs mid vs outer + gradient energy)."""
    n, c, h, w = patches.shape
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    r = np.hypot(yy - cy, xx - cx)
    max_r = max(1.0, min(h, w) / 2.0)

    m_core = r <= 0.22 * max_r
    m_mid = (r > 0.22 * max_r) & (r <= 0.55 * max_r)
    m_out = r > 0.55 * max_r

    # Channel subset: first 7 (spectral + stage1_prob)
    use_c = min(c, 7)
    feats = np.zeros((n, use_c * 7), dtype=np.float32)
    for ci in range(use_c):
        arr = np.nan_to_num(patches[:, ci, :, :].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        core_m = arr[:, m_core].mean(axis=1)
        mid_m = arr[:, m_mid].mean(axis=1)
        out_m = arr[:, m_out].mean(axis=1)
        core_s = arr[:, m_core].std(axis=1)
        gy = np.diff(arr, axis=1)
        gx = np.diff(arr, axis=2)
        grad_e = np.sqrt(np.mean(gy * gy, axis=(1, 2)) + np.mean(gx * gx, axis=(1, 2)) + 1e-12)
        base = ci * 7
        feats[:, base + 0] = core_m
        feats[:, base + 1] = mid_m
        feats[:, base + 2] = out_m
        feats[:, base + 3] = core_m - out_m
        feats[:, base + 4] = core_m - mid_m
        feats[:, base + 5] = core_s
        feats[:, base + 6] = grad_e
    return feats


def _norm_rgb_view(arr_3ch: np.ndarray, *, scale_mode: str = "rgb") -> np.ndarray:
    """Normalize a 3-channel (N, 3, H, W) array to [0, 1] float32 for pretrained vision backbones."""
    x = np.nan_to_num(arr_3ch.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if scale_mode == "rgb":
        return np.clip(x / 0.35, 0.0, 1.0)
    # False-color [swir16, ndvi_now, bsi_now]
    out = np.empty_like(x)
    out[:, 0] = np.clip(x[:, 0] / 0.45, 0.0, 1.0)
    out[:, 1] = np.clip((x[:, 1] + 0.2) / 1.0, 0.0, 1.0)
    out[:, 2] = np.clip((x[:, 2] + 0.3) / 0.8, 0.0, 1.0)
    return out


def compute_frozen_backbone_embeddings(
    patches: np.ndarray,
    *,
    backbone: str = "resnet50",
    batch_size: int = 32,
    device: str = "auto",
) -> tuple[np.ndarray, str]:
    """Extract frozen dual-view (RGB + SWIR/NDVI/BSI) embeddings via PyTorch/torchvision, or stats fallback."""
    if backbone == "stats":
        return compute_spatial_radial_stats_embeddings(patches), "stats"

    import torch
    import torch.nn.functional as F

    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    name = backbone.lower()
    if name == "dinov2_vits14":
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
        img_sz = 224
    else:
        import torchvision.models as tvm

        if name == "convnext_tiny":
            net = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.DEFAULT)
            net.classifier[2] = torch.nn.Identity()
            model = net
        elif name == "swin_t":
            net = tvm.swin_t(weights=tvm.Swin_T_Weights.DEFAULT)
            net.head = torch.nn.Identity()
            model = net
        elif name == "swin_s":
            net = tvm.swin_s(weights=tvm.Swin_S_Weights.DEFAULT)
            net.head = torch.nn.Identity()
            model = net
        else:
            name = "resnet50"
            net = tvm.resnet50(weights=tvm.ResNet50_Weights.DEFAULT)
            net.fc = torch.nn.Identity()
            model = net
        img_sz = 224

    model.eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    rgb_view = _norm_rgb_view(patches[:, 0:3], scale_mode="rgb")
    fc_view = _norm_rgb_view(patches[:, 3:6], scale_mode="fc")

    def _encode_view(arr: np.ndarray) -> np.ndarray:
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(arr), max(1, int(batch_size))):
                b = torch.from_numpy(arr[i : i + batch_size]).to(dev)
                if b.shape[-1] != img_sz or b.shape[-2] != img_sz:
                    b = F.interpolate(b, size=(img_sz, img_sz), mode="bilinear", align_corners=False)
                b = (b - mean) / std
                emb = model(b)
                if emb.ndim > 2:
                    emb = emb.flatten(1)
                chunks.append(emb.detach().cpu().numpy().astype(np.float32))
        return np.vstack(chunks) if chunks else np.zeros((0, 0), dtype=np.float32)

    e_rgb = _encode_view(rgb_view)
    e_fc = _encode_view(fc_view)
    e_stats = compute_spatial_radial_stats_embeddings(patches)
    combined = np.hstack([e_rgb, e_fc, e_stats]).astype(np.float32)
    return combined, f"{name}_dualview_plus_stats"


def _summarize_oof(
    yv: np.ndarray,
    pv: np.ndarray,
    lat_v: np.ndarray,
    *,
    target_precision: float,
    split_lat: float,
    mine_tracks: np.ndarray | None = None,
) -> dict[str, Any]:
    thr = _sweep_threshold(yv, pv, target_precision=target_precision, min_preds=5)
    preds = (pv >= thr).astype(np.uint8)
    tp = int(((preds == 1) & (yv == 1)).sum())
    n_pred = int((preds == 1).sum())
    out: dict[str, Any] = {
        "site_threshold": thr,
        "oof_n": int(len(yv)),
        "oof_pos": int(yv.sum()),
        "oof_neg": int((yv == 0).sum()),
        "oof_roc_auc": round(float(roc_auc_score(yv, pv)), 4),
        "oof_pr_auc": round(float(average_precision_score(yv, pv)), 4),
        "oof_precision": round(float(precision_score(yv, preds, zero_division=0)), 4),
        "oof_precision_ci95": list(wilson_ci(tp, n_pred)),
        "oof_recall": round(float(recall_score(yv, preds, zero_division=0)), 4),
        "oof_f1": round(float(f1_score(yv, preds, zero_division=0)), 4),
        "oof_lr_plus": _compute_lr_plus(yv, preds),
        "oof_predicted_pos": n_pred,
        "oof_by_region": {
            reg: _track_eval_block(yv[m], preds[m])
            for reg, m in (("north", lat_v >= split_lat), ("south", lat_v < split_lat))
            if int(m.sum()) > 0
        },
        "oof_per_region_thresholds": _evaluate_per_region_thresholds(
            yv, pv, lat_v, split_lat=split_lat, target_precision=target_precision
        ),
    }
    if mine_tracks is not None and len(mine_tracks) == len(yv):
        out["oof_by_track"] = {
            tr: _track_eval_block(yv[m], preds[m])
            for tr in ("industrial", "artisanal")
            if int((m := mine_tracks == tr).sum()) > 0
        }
    return out


def evaluate_phase2_ablation_spatial_cv(
    X_tab: np.ndarray,
    E_emb: np.ndarray,
    y: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    *,
    mine_tracks: list[str] | None = None,
    is_transfer: np.ndarray | None = None,
    transfer_weight: float = 0.4,
    block_deg: float = 0.5,
    n_splits: int = 5,
    target_precision: float = 0.80,
    backend: str = "auto",
    depth: int = 4,
    n_pca: int = 16,
    split_lat: float = 10.0,
    recall_denom: int = 48,
    total_confirmed_ref: int = 532,
    rng_seed: int = 42,
) -> dict[str, Any]:
    """Compare tabular_only vs embed_probe_only vs tabular_plus_embed_oof with strict inside-fold fitting.

    When `is_transfer` is provided (bool array marking Ghana/CI/Brazil/DRC transfer rows),
    those rows are injected ONLY into training folds with weight `transfer_weight` (0.3-0.5)
    and NEVER enter Nigeria validation/test folds.
    """
    Xt = np.nan_to_num(np.asarray(X_tab, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    Ee = np.nan_to_num(np.asarray(E_emb, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y_arr = np.asarray(y, dtype=np.uint8)
    lat_arr = np.asarray(lats, dtype=np.float64)
    lon_arr = np.asarray(lons, dtype=np.float64)

    n_all = len(y_arr)
    if is_transfer is not None and len(is_transfer) == n_all:
        tr_mask = np.asarray(is_transfer, dtype=bool)
    else:
        tr_mask = np.zeros(n_all, dtype=bool)
    ng_idx = np.where(~tr_mask)[0]
    tx_idx = np.where(tr_mask)[0]
    tw = float(np.clip(transfer_weight, 0.0, 1.0))

    eff_block = float(block_deg)
    groups = spatial_block_groups(lat_arr[ng_idx], lon_arr[ng_idx], block_deg=eff_block)
    for fb in (block_deg, 0.25, 0.10, 0.05):
        g_try = spatial_block_groups(lat_arr[ng_idx], lon_arr[ng_idx], block_deg=fb)
        if len(np.unique(g_try)) >= 2:
            eff_block = float(fb)
            groups = g_try
            break

    n_groups = len(np.unique(groups))
    eff_splits = max(2, min(int(n_splits), n_groups))
    gkf = GroupKFold(n_splits=eff_splits)

    oof_tab = np.zeros(len(ng_idx), dtype=np.float32)
    oof_emb = np.zeros(len(ng_idx), dtype=np.float32)
    oof_fused = np.zeros(len(ng_idx), dtype=np.float32)
    valid = np.zeros(len(ng_idx), dtype=bool)
    used_backend = "hgb"

    for rel_tr, rel_te in gkf.split(Xt[ng_idx], y_arr[ng_idx], groups):
        tr_i = np.concatenate([ng_idx[rel_tr], tx_idx]) if len(tx_idx) > 0 and tw > 0.0 else ng_idx[rel_tr]
        te_i = ng_idx[rel_te]
        if len(np.unique(y_arr[tr_i])) < 2:
            continue
        sw = np.concatenate([np.ones(len(rel_tr), dtype=np.float32), np.full(len(tx_idx), tw, dtype=np.float32)]) if len(tx_idx) > 0 and tw > 0.0 else None

        # 1) Tabular-only Phase 1 baseline
        clf_t, used_backend = _make_phase1_estimator(backend, rng_seed, depth=depth)
        if sw is not None:
            clf_t.fit(Xt[tr_i], y_arr[tr_i], sample_weight=sw)
        else:
            clf_t.fit(Xt[tr_i], y_arr[tr_i])
        oof_tab[rel_te] = clf_t.predict_proba(Xt[te_i])[:, 1].astype(np.float32)

        # 2) Frozen embedding L2 linear probe (fit strictly inside fold)
        probe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000, random_state=rng_seed)),
            ]
        )
        if sw is not None:
            probe.fit(Ee[tr_i], y_arr[tr_i], clf__sample_weight=sw)
        else:
            probe.fit(Ee[tr_i], y_arr[tr_i])
        p_emb_te = probe.predict_proba(Ee[te_i])[:, 1].astype(np.float32)
        p_emb_tr = probe.predict_proba(Ee[tr_i])[:, 1].astype(np.float32)
        oof_emb[rel_te] = p_emb_te

        # 3) Inside-fold PCA + embedding probe score fused with tabular features into CatBoost/HGB
        scaler_e = StandardScaler()
        E_tr_s = scaler_e.fit_transform(Ee[tr_i])
        E_te_s = scaler_e.transform(Ee[te_i])
        k_pca = max(1, min(int(n_pca), E_tr_s.shape[0] - 1, E_tr_s.shape[1]))
        pca = PCA(n_components=k_pca, random_state=rng_seed)
        Z_tr = pca.fit_transform(E_tr_s).astype(np.float32)
        Z_te = pca.transform(E_te_s).astype(np.float32)

        X_tr_f = np.hstack([Xt[tr_i], p_emb_tr[:, None], Z_tr])
        X_te_f = np.hstack([Xt[te_i], p_emb_te[:, None], Z_te])
        clf_f, used_backend = _make_phase1_estimator(backend, rng_seed, depth=depth)
        if sw is not None:
            clf_f.fit(X_tr_f, y_arr[tr_i], sample_weight=sw)
        else:
            clf_f.fit(X_tr_f, y_arr[tr_i])
        oof_fused[rel_te] = clf_f.predict_proba(X_te_f)[:, 1].astype(np.float32)
        valid[rel_te] = True

    if int(valid.sum()) < 6 or len(np.unique(y_arr[ng_idx][valid])) < 2:
        return {"status": "skipped_degenerate_spatial_folds", "n_spatial_groups": n_groups}

    yv = y_arr[ng_idx][valid]
    lv = lat_arr[ng_idx][valid]
    tr_v = np.asarray(mine_tracks)[ng_idx][valid] if mine_tracks and len(mine_tracks) == n_all else None

    return {
        "status": "ok",
        "version": "phase2_spatial_cv_ablation",
        "backend": used_backend,
        "depth": int(depth),
        "block_deg": eff_block,
        "n_spatial_groups": n_groups,
        "oof_folds": eff_splits,
        "n_pca": int(n_pca),
        "embed_dim": int(Ee.shape[1]),
        "transfer_rows_train_only": int(len(tx_idx)),
        "transfer_weight": tw,
        "recall_denominator_holdout": int(recall_denom),
        "total_confirmed_corpus_ref": int(total_confirmed_ref),
        "tabular_only": _summarize_oof(yv, oof_tab[valid], lv, target_precision=target_precision, split_lat=split_lat, mine_tracks=tr_v),
        "embed_probe_only": _summarize_oof(yv, oof_emb[valid], lv, target_precision=target_precision, split_lat=split_lat, mine_tracks=tr_v),
        "tabular_plus_embed_oof": _summarize_oof(yv, oof_fused[valid], lv, target_precision=target_precision, split_lat=split_lat, mine_tracks=tr_v),
    }


def _cmd_export(args: argparse.Namespace) -> int:
    from ngindex.ml.detector import load_detector_bundle, predict_chip_probabilities
    from ngindex.satellite.sentinel2_cog import bbox_from_center, fetch_multitemporal_chip

    ds = load_proposal_dataset(Path(args.proposals), pit_only_positives=not args.include_non_pit_pos)
    n = len(ds["y"])
    if n == 0:
        logger.error("No labeled proposals loaded from %s", args.proposals)
        return 1

    bundle = load_detector_bundle(Path(args.model_path)) if args.model_path else None
    radius_km = max(0.8, (float(args.patch_size) * float(args.pixel_size_m) / 2.0) / 1000.0 * 1.15)
    patches = np.zeros((n, len(PATCH_CHANNEL_NAMES), int(args.patch_size), int(args.patch_size)), dtype=np.float16)
    ok_mask = np.zeros(n, dtype=bool)

    for i in range(n):
        lat_i, lon_i = float(ds["lats"][i]), float(ds["lons"][i])
        try:
            bbox = bbox_from_center(lat_i, lon_i, radius_km=radius_km)
            chip = fetch_multitemporal_chip(bbox, pixel_size_m=float(args.pixel_size_m), max_cloud=25.0)
            if chip is None:
                continue
            prob_map = None
            if bundle is not None:
                prob_map, _ = predict_chip_probabilities(chip, bundle)
            patch = extract_proposal_patch(chip, lat_i, lon_i, prob_map=prob_map, patch_size=int(args.patch_size))
            patches[i] = patch.astype(np.float16)
            ok_mask[i] = True
        except Exception as exc:
            logger.warning("Patch export failed for idx=%d (%.5f, %.5f): %s", i, lat_i, lon_i, exc)
        if (i + 1) % 50 == 0 or i + 1 == n:
            logger.info("Exported %d/%d patches (valid=%d)", i + 1, n, int(ok_mask.sum()))

    out_path = Path(args.out_npz).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        patches=patches[ok_mask],
        y=ds["y"][ok_mask],
        lats=ds["lats"][ok_mask],
        lons=ds["lons"][ok_mask],
        X_tab=ds["X"][ok_mask],
        mine_tracks=np.asarray(ds["mine_tracks"], dtype=object)[ok_mask],
        component_classes=np.asarray(ds["component_classes"], dtype=object)[ok_mask],
        feature_names=np.asarray(ds["feature_names"], dtype=object),
        channel_names=np.asarray(PATCH_CHANNEL_NAMES, dtype=object),
    )
    logger.info("Saved %d/%d patches to %s", int(ok_mask.sum()), n, out_path)
    return 0


def _cmd_embed(args: argparse.Namespace) -> int:
    data = np.load(Path(args.patches_npz).expanduser(), allow_pickle=True)
    patches = data["patches"].astype(np.float32)
    emb, used = compute_frozen_backbone_embeddings(
        patches,
        backbone=args.backbone,
        batch_size=args.batch_size,
        device=args.device,
    )
    out_path = Path(args.out_npz).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        embeddings=emb.astype(np.float32),
        backbone_used=np.asarray([used], dtype=object),
        y=data["y"],
        lats=data["lats"],
        lons=data["lons"],
        X_tab=data["X_tab"],
        mine_tracks=data["mine_tracks"],
        component_classes=data["component_classes"],
        feature_names=data["feature_names"],
    )
    logger.info("Saved embeddings %s (backbone=%s) to %s", emb.shape, used, out_path)
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    data = np.load(Path(args.embeddings_npz).expanduser(), allow_pickle=True)
    is_tx = data["is_transfer"] if "is_transfer" in data else None
    metrics = evaluate_phase2_ablation_spatial_cv(
        data["X_tab"],
        data["embeddings"],
        data["y"],
        data["lats"],
        data["lons"],
        mine_tracks=[str(x) for x in data["mine_tracks"].tolist()],
        is_transfer=is_tx,
        transfer_weight=args.transfer_weight,
        block_deg=args.block_deg,
        n_splits=args.splits,
        target_precision=args.target_precision,
        backend=args.backend,
        depth=args.depth,
        n_pca=args.n_pca,
        split_lat=args.split_lat,
        recall_denom=args.recall_denom,
        total_confirmed_ref=args.total_confirmed_ref,
        rng_seed=args.seed,
    )
    metrics["backbone_used"] = str(data["backbone_used"][0]) if "backbone_used" in data else "unknown"
    out_path = Path(args.metrics_out).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("Wrote Phase 2 ablation metrics to %s", out_path)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase 2 2D patch-context exporter, encoder, and Spatial GroupKFold ablation.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("export", help="Export centered 8-channel context patches to .npz")
    pe.add_argument("--proposals", required=True)
    pe.add_argument("--out-npz", required=True)
    pe.add_argument("--model-path", default="", help="Optional Stage-1 bundle to populate stage1_prob channel.")
    pe.add_argument("--patch-size", type=int, default=64)
    pe.add_argument("--pixel-size-m", type=float, default=20.0)
    pe.add_argument("--include-non-pit-pos", action="store_true")

    pm = sub.add_parser("embed", help="Compute frozen dual-view backbone embeddings on patches .npz")
    pm.add_argument("--patches-npz", required=True)
    pm.add_argument("--out-npz", required=True)
    pm.add_argument("--backbone", choices=("resnet50", "convnext_tiny", "swin_t", "swin_s", "dinov2_vits14", "stats"), default="swin_t")
    pm.add_argument("--batch-size", type=int, default=32)
    pm.add_argument("--device", default="auto")

    pv = sub.add_parser("eval", help="Run leak-free Spatial GroupKFold ablation comparing tabular vs embed vs fused")
    pv.add_argument("--embeddings-npz", required=True)
    pv.add_argument("--metrics-out", default="phase2_ablation_metrics.json")
    pv.add_argument("--block-deg", type=float, default=0.5)
    pv.add_argument("--splits", type=int, default=5)
    pv.add_argument("--target-precision", type=float, default=0.80)
    pv.add_argument("--backend", choices=("auto", "catboost", "hgb"), default="auto")
    pv.add_argument("--depth", type=int, default=4)
    pv.add_argument("--n-pca", type=int, default=16)
    pv.add_argument("--transfer-weight", type=float, default=0.4, help="Train-only weight for Ghana/CI/Brazil/DRC rows (0.3-0.5).")
    pv.add_argument("--split-lat", type=float, default=10.0)
    pv.add_argument("--recall-denom", type=int, default=48)
    pv.add_argument("--total-confirmed-ref", type=int, default=532)
    pv.add_argument("--seed", type=int, default=42)
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    if args.cmd == "export":
        return _cmd_export(args)
    if args.cmd == "embed":
        return _cmd_embed(args)
    return _cmd_eval(args)


if __name__ == "__main__":
    raise SystemExit(main())
