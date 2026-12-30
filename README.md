# ng-surface-index

Automated 64-dimensional geospatial foundation embedding + multi-temporal Sentinel-2 L2A surface extraction index and public mineral cadastre spatial ledger for Nigeria.

## Pipeline
- Fuses 4 open mining polygon sources (Maus et al. FINEPRINT v2, Maus-OSM global polygons, live OpenStreetMap quarry/mine footprints, and West African verified reference masks) with public mineral title registries (personal contact fields excluded).
- Streams 64-dimensional 10 m annual foundation-model embeddings (AlphaEarth Foundations COGs) co-registered with dry-season multi-temporal Sentinel-2 L2A surface reflectance via STAC byte-range reads.
- Runs an 80-feature spatial-block-validated ensemble with a 4-gate post-vectorization veto (reflectance physics, 64D foundation embedding prototype margin, Polsby-Popper road-ribbon elongation veto, and live OpenStreetMap residential/building/farmland exclusion).
- Prioritizes critical and rare-earth minerals (monazite, zircon, lithium pegmatites, cassiterite/columbite/tantalite, gold, lead/zinc/barite) alongside major industrial extraction (limestone, marble/dolomite, granite, coal, iron/laterite).
- Scheduled automation runs every 30 minutes to sweep queued mineral-belt sectors and republish static GeoJSON/JSON/KML/CSV shards to `docs/data/`.

## Local Commands
```bash
make install
make run-all
make test
make serve
```

## Portable CLI (stdlib only)
```bash
python3 cli/ngindex.py --data-dir docs/data stats
python3 cli/ngindex.py --data-dir docs/data search --mineral lithium --min-area 2
python3 cli/ngindex.py --data-dir docs/data near --lat 6.442 --lon 8.002 --km 20
```

## Publishing freeze & eye-audit rule (2026-12-30)

Full eye audit of all 353 pointers live at `d551399` (rebased onto
`a2c9204`, Mustafa labels): 206 clear spoil/bench/haul workings,
20 water-only/water-centred, 66 farm/settlement/forest, 10 plant/rock,
51 unclear at the pointer. Published map now keeps 210 (202 workings +
8 Mustafa-confirmed overrides; north 41 / south 169) and removes 135;
see `docs/data/eye_audit_2026-12-30.json`.

- **No algorithm/water pointer publishes without an eye check** recording
  spoil/bench/haul workings at the pointer (`verified_eye=true` +
  `eye_audit_2026_12_30=workings_spoil_bench_haul...`), enforced by
  `ngindex.spatial.merge_guard.assert_publishable` in the export path.
  Removed ids are blocked from resurrection by the sweep.
- The 30-minute sweep schedule is **disabled** (manual dispatch only,
  still gated).
- `confidence`/`match_confidence` were uncalibrated provenance constants
  (0.95/0.90 by source; title match flat 0.50), not probabilities, and
  are now hidden (`null`, raw retained). Do not display a % until a
  calibrated, region-sliced (north lat>=10 / south) precision exists.
- North/south texture split status: Sobel/Gabor/GLCM texture features
  exist and Phase2 CPU fused prec@40 was ~41% overall / ~39-42% south
  (FAIL); the north slice/threshold was never reported and there are no
  separate north/south production thresholds. HOLD on algorithm
  publishing until both slices are reported and eye-gated.

## Edo Iguoshodin Nebudin sweep (2026-12-30)

Mustafa pin 6.448639,5.523080 was already captured as VER-SITE-01093
(50 m) in the frozen live 210 at `40f1c7b` (the 345 in his screenshot
is the pre-freeze total). Esri z15 5 km sweep + z16/z17 eye-check of the
pale north/east/south-west neighbours added 5 verified workings
(EDO-IGUOSHODIN-01..05, spoil/bench/haul seen at pointer), 0 candidates
(candidate only where workings are seen; pale colour alone is held),
and held the ENE branching red clearing (no bench/spoil/haul) plus
farm/road red patches at 2.65-4.6 km. New total 215. South split
(seed 20261230): blind_holdout 01/04, training 02/03/05; blind sites
must not train/tune. South depth/texture rule: pale colour, texture
or DEM depth alone never publishes in the south and no south
texture/depth threshold exists yet (Phase2 south prec@40 ~39-42%,
FAIL); eye workings via the merge guard are required. See
`docs/data/edo_iguoshodin_2026-12-30.json`. No holder/title/commodity
asserted.

## Ore, Ondo — Woda Quarry / Coswen sweep (2026-12-30)

Mustafa pin 6.771000,4.963863 (Woda Quarry Safety / Coswen, Ore):
the 210 screenshot's single green polygon is NG-000073
(6.767060,4.965560), the east quarry by Tee J/Agbede Abo — already
captured. The black-marked Woda pit at the pin and the yellow
south workings (Ken-Clinton/Alagbado, 2.4-3.6 km SW) were missed.
Deduped against latest live 215 at `9f524fd` (frozen 210 + Edo 5).
Esri z14/z15 5 km sweep + z16/z17 eye-check added 4 verified
workings (ORE-ONDO-01 Woda pit; 02 SW east pond spoil, pointer on
spoil south of sump pond not water; 03 SW central benches;
04 SW west pit/plant), 0 candidates, held NW rectangular clearing
and farm/settlement/powerline clearings. New total 219. South
split (seed 20261230, complex as one unit to avoid leakage):
blind_holdout 02-04, training 01. Holder Coswen is reported from
the screenshot label only, pending legal corroboration; no
title/commodity asserted. See `docs/data/ore_ondo_2026-12-30.json`.
