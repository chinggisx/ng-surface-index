"""Guard tests: the sweep must never overwrite/shrink the published map.

Regression for 2026-12-30: automated sweep da4f1bd overwrote 361
published sites (f5dfe5) with 352 renumbered, provenance-stripped
rewrites (tier_3 292 -> 86); the 10 internal-visual-audit pointers
published on top (3b0f316, 362) would have been wiped by the next sweep.

Runnable both under pytest and directly: ``python tests/test_merge_guard.py``
(the sweep workflow runs it before every batch).
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ngindex.spatial.merge_guard import (  # noqa: E402
    PublishGateError,
    ShrinkGuardError,
    assert_publishable,
    assert_never_shrink,
    union_features,
)


def _feat(site_id, lat, lon, tier="tier_3_multi_source_active",
          source="internal_visual_audit_eye_verified", half=0.001, **extra):
    props = {
        "site_id": site_id,
        "name": f"Site {site_id}",
        "state": "Kano",
        "lga": "Gano",
        "centroid_lat": lat,
        "centroid_lon": lon,
        "area_ha": 5.0,
        "detection_source": source,
        "verification_tier": tier,
        "mine_track": "industrial",
        "confidence": 0.95,
        "activity_score": 0.8,
        "is_active": True,
        "spectral_mineral_class": "verified_mine",
        "license_match_status": "candidate_extraction_titles",
        "verified_eye": True,
        "eye_audit_2026_12_30": "workings_spoil_bench_haul_seen_at_pointer",
    }
    props.update(extra)
    ring = [
        [lon - half, lat - half], [lon + half, lat - half],
        [lon + half, lat + half], [lon - half, lat + half],
        [lon - half, lat - half],
    ]
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [ring]},
        "properties": props,
    }


EXISTING = [
    _feat("VER-SITE-00001", 11.0, 8.0, north_split="blind_holdout"),
    _feat("KANO-GANO-01", 11.05, 8.05),
    _feat("IVA-20261230-01", 8.3386, 9.4661, tier="tier_2_ai_detected",
          source="internal_visual_audit", blind_split="hard_positive_queue"),
    _feat("NG-000010", 7.0, 4.0, tier="tier_1_open_satellite_seed",
          source="multi_academic_osm_verified"),
]


def test_union_preserves_existing_verbatim_and_never_shrinks():
    # Sweep-style rewrite: renumbered, demoted, provenance stripped, one
    # site missing entirely, plus one genuinely new far-away detection.
    incoming = [
        _feat("NG-000001", 11.0, 8.0, tier="tier_2_ai_detected",
              source="sentinel2_aef_ai_new"),
        _feat("NG-000002", 11.0505, 8.0505, tier="tier_2_ai_detected",
              source="sentinel2_aef_ai_new"),
        _feat("NG-000003", 9.5, 6.5, tier="tier_2_ai_detected",
              source="sentinel2_aef_ai_new"),
    ]
    merged = union_features(EXISTING, incoming)
    assert len(merged) == len(EXISTING) + 1  # only the new site is added
    by_id = {f["properties"]["site_id"]: f for f in merged}
    for original in EXISTING:
        kept = by_id[original["properties"]["site_id"]]
        assert kept == original  # id, tier, source, split flags untouched
    assert "NG-000003" in by_id
    assert "NG-000001" not in by_id and "NG-000002" not in by_id


def test_cluster_union_rewrite_with_drifted_centroid_is_duplicate():
    # A big union polygon swallowing an existing pit, centroid ~400 m off.
    incoming = [_feat("NG-000099", 11.0036, 8.0, half=0.01,
                      tier="tier_3_multi_source_active",
                      source="verified_maus_osm_academic+live_ai")]
    merged = union_features(EXISTING, incoming)
    assert len(merged) == len(EXISTING)


def test_id_collision_at_far_coords_is_kept_under_fresh_id():
    incoming = [_feat("NG-000010", 10.0, 12.0, tier="tier_2_ai_detected",
                      source="sentinel2_aef_ai_new")]
    merged = union_features(EXISTING, incoming)
    ids = [f["properties"]["site_id"] for f in merged]
    assert len(merged) == len(EXISTING) + 1
    assert len(ids) == len(set(ids))
    assert "NG-000010-R2" in ids


def test_neighbouring_distinct_pits_are_not_deduped():
    # Distinct published pits can sit ~150-300 m apart with no overlap.
    incoming = [_feat("NG-000777", 11.0027, 8.0, half=0.0004,
                      tier="tier_2_ai_detected", source="sentinel2_aef_ai_new")]
    merged = union_features(EXISTING, incoming)
    assert len(merged) == len(EXISTING) + 1


def test_assert_never_shrink_raises():
    assert_never_shrink(361, 361)
    assert_never_shrink(361, 371)
    try:
        assert_never_shrink(361, 352)
    except ShrinkGuardError:
        pass
    else:  # pragma: no cover
        raise AssertionError("shrink was not refused")


def test_export_static_shards_unions_and_preserves_custom_stats():
    from ngindex.spatial.db import export_static_shards

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / "sites.geojson").write_text(
            json.dumps({"type": "FeatureCollection", "features": EXISTING}),
            encoding="utf-8",
        )
        (out / "stats.json").write_text(
            json.dumps({"total_sites": len(EXISTING),
                        "north_blind_cohort_kano": 3,
                        "internal_visual_audit_added": 10}),
            encoding="utf-8",
        )
        # Sweep input: smaller rewritten set + one new detection record.
        def record(site_id, lat, lon):
            f = _feat(site_id, lat, lon, tier="tier_2_ai_detected",
                      source="sentinel2_aef_ai_new")
            return {**f["properties"], "geometry": f["geometry"],
                    "inferred_commodities": [], "matched_license_codes": [],
                    "matched_holders": [], "matched_license_details": []}

        stats = export_static_shards(
            [record("NG-000001", 11.0, 8.0), record("NG-000500", 9.5, 6.5)],
            licenses=[],
            queue_rows=[],
            out_dir=out,
        )
        assert stats["total_sites"] == len(EXISTING) + 1
        assert stats["north_blind_cohort_kano"] == 3
        assert stats["internal_visual_audit_added"] == 10
        assert stats["sites_by_tier"]["tier_3_multi_source_active"] == 2
        published = json.loads((out / "sites.geojson").read_text())["features"]
        assert {f["properties"]["site_id"] for f in published} == {
            *(f["properties"]["site_id"] for f in EXISTING), "NG-000500",
        }
        iva = next(f for f in published
                   if f["properties"]["site_id"] == "IVA-20261230-01")
        assert iva["properties"]["blind_split"] == "hard_positive_queue"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok {name}")
    print("merge guard tests passed")


def test_uneyed_algorithm_pointer_cannot_publish():
    water = _feat("NG-000900", 9.5, 6.5, tier="tier_2_ai_detected",
                  source="sentinel2_aef_ai_new", verified_eye=False,
                  eye_audit_2026_12_30="water_only_or_water_centred")
    try:
        assert_publishable(water)
    except PublishGateError:
        pass
    else:  # pragma: no cover
        raise AssertionError("uneyed water pointer was publishable")
    try:
        union_features(EXISTING, [water])
    except PublishGateError:
        pass
    else:  # pragma: no cover
        raise AssertionError("sweep added an uneyed pointer")


def test_eye_audit_removed_id_never_resurrects():
    removed = _feat("VER-SITE-02049", 9.5, 6.5)
    merged = union_features(EXISTING, [removed], blocked_ids={"VER-SITE-02049"})
    assert "VER-SITE-02049" not in {f["properties"]["site_id"] for f in merged}
