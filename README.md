# ng-surface-index

Automated Sentinel-2 L2A multi-temporal surface extraction index and public mineral cadastre ledger for Nigeria.

## Pipeline
- Fetches public mineral title spreadsheets and normalizes state/LGA attributes (personal contact fields excluded).
- Streams windowed dry-season Sentinel-2 L2A bands via STAC Cloud-Optimized GeoTIFF range reads.
- Runs a spatial-block-validated scikit-learn ensemble and writes static GeoJSON/JSON/KML/CSV shards to `docs/data/`.
- Scheduled automation runs every 30 minutes to sweep additional queued LGA sectors and republish `docs/`.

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
python3 cli/ngindex.py --data-dir docs/data search --mineral limestone --min-area 2
python3 cli/ngindex.py --data-dir docs/data near --lat 6.898 --lon 3.210 --km 20
```
