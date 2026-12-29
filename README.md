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
