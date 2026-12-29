"""Central paths, constants, and public data endpoints for ng-surface-index."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
CACHE_DIR = DATA_DIR / "cache"
MODELS_DIR = ROOT_DIR / "models"
DOCS_DIR = ROOT_DIR / "docs"
DOCS_DATA_DIR = DOCS_DIR / "data"
SQLITE_PATH = DATA_DIR / "surface_index.sqlite"
MODEL_PATH = MODELS_DIR / "surface_detector.joblib"

# Public cadastre endpoints
MCO_PUBLICATIONS_URL = "https://www.miningcadastre.gov.ng/publication"
MCO_FALLBACK_VALID_XLSX = "https://www.miningcadastre.gov.ng/img/publications/1792057400_pub.xlsx"
MCO_FALLBACK_REVOKED_XLSX = "https://www.miningcadastre.gov.ng/img/publications/1754490803_pub.xlsx"

# Open administrative boundaries & academic mining datasets
GEOBOUNDARIES_ADM1_API = "https://www.geoboundaries.org/api/current/gbOpen/NGA/ADM1/"
GEOBOUNDARIES_ADM2_API = "https://www.geoboundaries.org/api/current/gbOpen/NGA/ADM2/"
ZENODO_MERGED_POLYGONS_API = "https://zenodo.org/api/records/7307210"
ZENODO_ML_READY_API = "https://zenodo.org/api/records/14195737"
PANGAEA_MAUS_V2_URL = "https://download.pangaea.de/dataset/942325/files/global_mining_polygons_v2.gpkg"

# Live OpenStreetMap Overpass mirrors (for both 2026 quarries AND residential/road/farm veto)
OVERPASS_URLS: tuple[str, ...] = (
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)

# Geospatial Foundation Model Embeddings (AlphaEarth Foundations 64-dim 10m COGs + Earth Index STAC)
AEF_INDEX_PARQUET_URL = "https://data.source.coop/tge-labs/aef/v1/annual/aef_index_stac_geoparquet.parquet"
SOURCE_COOP_HTTPS_PREFIX = "https://data.source.coop/"
SOURCE_COOP_S3_PREFIX = "s3://us-west-2.opendata.source.coop/"
EARTH_INDEX_STAC_URL = "https://stac.earthgenome.org"

# Zero-key Sentinel-2 L2A STAC API
EARTH_SEARCH_STAC_URL = "https://earth-search.aws.element84.com/v1/search"
SENTINEL2_COLLECTION = "sentinel-2-l2a"

NIGERIA_BBOX = (2.67, 4.27, 14.68, 13.89)
CU_AREA_SQKM = 0.2025
CU_AREA_HA = 20.25

COMMODITY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "rare_earth_critical": (
        "monazite",
        "rare earth",
        "bastnasite",
        "xenotime",
        "zircon",
        "ilmenite",
        "rutile",
        "uranium",
        "thorium",
    ),
    "lithium_pegmatite": (
        "lithium",
        "spodumene",
        "lepidolite",
        "amblygonite",
        "petalite",
        "beryl",
        "tourmaline",
        "feldspar",
        "mica",
    ),
    "tin_columbite": (
        "cassiterite",
        "tin",
        "columbite",
        "tantalite",
        "tantalum",
        "niobium",
        "wolfram",
        "tungsten",
        "molybdenum",
    ),
    "gold": ("gold",),
    "lead_zinc": ("lead", "zinc", "galena", "sphalerite", "barite", "baryte", "copper", "chalcopyrite", "silver"),
    "limestone": ("limestone", "calcite", "chalk", "shell"),
    "granite": ("granite", "gneiss", "basalt", "quarry", "migmatite", "charnockite", "dolerite", "gabbro", "syenite"),
    "coal": ("coal", "lignite"),
    "marble_dolomite": ("marble", "dolomite"),
    "iron_laterite": ("iron", "laterite", "hematite", "magnetite", "bauxite", "manganese"),
    "sand_clay": ("sand", "clay", "kaolin", "gypsum", "ball clay", "silica", "gravel", "shale", "quartz"),
}

# Both critical/rare-earth minerals AND major industrial extraction minerals are prioritized
PRIORITY_EXTRACTION_COMMODITIES = frozenset(
    {
        "rare_earth_critical",
        "lithium_pegmatite",
        "tin_columbite",
        "gold",
        "lead_zinc",
        "limestone",
        "granite",
        "coal",
        "marble_dolomite",
        "iron_laterite",
    }
)
INDUSTRIAL_COMMODITIES = PRIORITY_EXTRACTION_COMMODITIES

# Verified exact coordinates of major Nigerian active mining & critical-mineral belts
# (Centered directly on confirmed mineral belts, NOT on urban LGA town halls!)
INDUSTRIAL_HOTSPOT_ANCHORS: list[dict] = [
    {"name": "Obajana Limestone Megamine", "state": "Kogi", "lga": "Lokoja", "lat": 8.0019, "lon": 6.4422, "radius_km": 3.5, "hint": "limestone"},
    {"name": "Obajana South Quarry", "state": "Kogi", "lga": "Lokoja", "lat": 7.9305, "lon": 6.4213, "radius_km": 3.5, "hint": "limestone"},
    {"name": "Ibese-Ewekoro Cement Quarry Belt", "state": "Ogun", "lga": "Ewekoro", "lat": 6.9880, "lon": 3.0520, "radius_km": 3.8, "hint": "limestone"},
    {"name": "Ewekoro Main Limestone Pit", "state": "Ogun", "lga": "Ewekoro", "lat": 6.9020, "lon": 3.2080, "radius_km": 3.2, "hint": "limestone"},
    {"name": "Sagamu Limestone Quarry", "state": "Ogun", "lga": "Sagamu", "lat": 6.8350, "lon": 3.6330, "radius_km": 3.2, "hint": "limestone"},
    {"name": "Maiganga Open-Cast Coal Mine", "state": "Gombe", "lga": "Akko", "lat": 9.9875, "lon": 11.1480, "radius_km": 3.2, "hint": "coal"},
    {"name": "Ashaka Limestone Quarry", "state": "Gombe", "lga": "Funakaye", "lat": 10.9372, "lon": 11.4515, "radius_km": 3.2, "hint": "limestone"},
    {"name": "Itakpe Iron Ore Open Pit", "state": "Kogi", "lga": "Adavi", "lat": 7.6210, "lon": 6.3170, "radius_km": 3.2, "hint": "iron_laterite"},
    {"name": "Okaba / Ankpa Coal Mine Belt", "state": "Kogi", "lga": "Ankpa", "lat": 7.4782, "lon": 7.7292, "radius_km": 3.5, "hint": "coal"},
    {"name": "Okpella Marble & Limestone Belt", "state": "Edo", "lga": "Etsako East", "lat": 7.2740, "lon": 6.3460, "radius_km": 3.5, "hint": "marble_dolomite"},
    {"name": "Etsako West Dolomite & Marble Quarries", "state": "Edo", "lga": "Etsako West", "lat": 7.1430, "lon": 6.2420, "radius_km": 3.5, "hint": "marble_dolomite"},
    {"name": "Ilesa / Atakunmosa Gold Alluvial Belt", "state": "Osun", "lga": "Atakunmosa West", "lat": 7.5520, "lon": 4.6310, "radius_km": 3.5, "hint": "gold"},
    {"name": "Bukuru-Jos Tin & Columbite Belt", "state": "Plateau", "lga": "Jos South", "lat": 9.7680, "lon": 8.8780, "radius_km": 3.5, "hint": "tin_columbite"},
    {"name": "Barkin Ladi Cassiterite & Monazite Pits", "state": "Plateau", "lga": "Barkin Ladi", "lat": 9.5420, "lon": 8.8950, "radius_km": 3.5, "hint": "rare_earth_critical"},
    {"name": "Awe Lead-Zinc-Barite & Salt Belt", "state": "Nasarawa", "lga": "Awe", "lat": 8.2252, "lon": 9.0178, "radius_km": 3.5, "hint": "lead_zinc"},
    {"name": "Karu / Uke Lithium-Pegmatite Belt", "state": "Nasarawa", "lga": "Karu", "lat": 8.9250, "lon": 7.7250, "radius_km": 3.2, "hint": "lithium_pegmatite"},
    {"name": "Nasarawa Endo Lithium & Tantalite Belt", "state": "Nasarawa", "lga": "Nasarawa", "lat": 8.5850, "lon": 7.7650, "radius_km": 3.2, "hint": "lithium_pegmatite"},
    {"name": "Mpape Crushed Granite Quarry Cluster", "state": "FCT", "lga": "Bwari", "lat": 9.1360, "lon": 7.4980, "radius_km": 2.8, "hint": "granite"},
    {"name": "Mfamosing / Akamkpa Limestone & Granite", "state": "Cross River", "lga": "Akamkpa", "lat": 5.0720, "lon": 8.5150, "radius_km": 3.5, "hint": "limestone"},
    {"name": "Ishiagu / Ivo Lead-Zinc & Granite Quarries", "state": "Ebonyi", "lga": "Ivo", "lat": 5.9538, "lon": 7.5802, "radius_km": 3.5, "hint": "lead_zinc"},
    {"name": "Umu-Nneochi Granite Quarry Cluster", "state": "Abia", "lga": "Umu-Nneochi", "lat": 5.9377, "lon": 7.4721, "radius_km": 3.2, "hint": "granite"},
    {"name": "Guyuk Limestone Complex", "state": "Adamawa", "lga": "Guyuk", "lat": 9.9818, "lon": 11.9721, "radius_km": 3.5, "hint": "limestone"},
    {"name": "Gboko / Yandev Limestone Pit", "state": "Benue", "lga": "Gboko", "lat": 7.3860, "lon": 9.0480, "radius_km": 3.2, "hint": "limestone"},
    {"name": "Wasagu-Danko Gold Belt", "state": "Kebbi", "lga": "Wasagu-Danko", "lat": 11.4043, "lon": 5.4470, "radius_km": 3.2, "hint": "gold"},
    {"name": "Maru / Anka Gold & Schist Belt", "state": "Zamfara", "lga": "Anka", "lat": 12.1120, "lon": 5.9320, "radius_km": 3.2, "hint": "gold"},
    {"name": "Alkaleri Kaolin & Pegmatite Belt", "state": "Bauchi", "lga": "Alkaleri", "lat": 9.5882, "lon": 10.8055, "radius_km": 3.2, "hint": "lithium_pegmatite"},
]

# Comprehensive Nigerian hard-negative bank: housing estates, dense cities, highways,
# dry harvested farmland, burned savanna, river sandbars, and natural granite inselbergs!
HARD_NEGATIVE_ANCHORS: list[dict] = [
    {"name": "Abuja Wuse Urban Grid", "lat": 9.068, "lon": 7.466, "radius_km": 2.0, "kind": "urban"},
    {"name": "Abuja Gwarinpa Housing Estate", "lat": 9.108, "lon": 7.402, "radius_km": 2.0, "kind": "housing_estate"},
    {"name": "Abuja Lugbe New Housing Estates", "lat": 8.978, "lon": 7.372, "radius_km": 2.0, "kind": "housing_estate"},
    {"name": "Lagos Ikeja Urban Core", "lat": 6.601, "lon": 3.351, "radius_km": 2.0, "kind": "urban"},
    {"name": "Lagos Lekki New Estates", "lat": 6.448, "lon": 3.542, "radius_km": 2.0, "kind": "housing_estate"},
    {"name": "Kano Dense Urban Roofs", "lat": 12.002, "lon": 8.516, "radius_km": 2.0, "kind": "urban"},
    {"name": "Kano Dawakin Tofa Dry Farmland", "lat": 12.124, "lon": 8.374, "radius_km": 2.2, "kind": "dry_farmland"},
    {"name": "Zaria Dry Savanna Farmland", "lat": 11.150, "lon": 7.820, "radius_km": 2.2, "kind": "dry_farmland"},
    {"name": "Kaduna Chikun Fallow Cropland", "lat": 10.366, "lon": 7.189, "radius_km": 2.2, "kind": "dry_farmland"},
    {"name": "Nasarawa Burned Savanna & Farms", "lat": 8.357, "lon": 7.736, "radius_km": 2.2, "kind": "burned_savanna"},
    {"name": "Bauchi Ganjuwa Dry Millet Fields", "lat": 10.745, "lon": 10.015, "radius_km": 2.2, "kind": "dry_farmland"},
    {"name": "Gombe Yamaltu Irrigated & Dry Farms", "lat": 10.220, "lon": 11.390, "radius_km": 2.2, "kind": "dry_farmland"},
    {"name": "Makurdi Benue River Sandbar", "lat": 7.738, "lon": 8.535, "radius_km": 2.0, "kind": "river_sand"},
    {"name": "Lokoja Niger Confluence Sandbars", "lat": 7.805, "lon": 6.755, "radius_km": 2.0, "kind": "river_sand"},
    {"name": "Ondo Tropical Forest Reserve", "lat": 6.820, "lon": 4.920, "radius_km": 2.0, "kind": "forest"},
    {"name": "Sokoto Semi-Arid Plain", "lat": 13.095, "lon": 5.340, "radius_km": 2.0, "kind": "arid_soil"},
    {"name": "Abuja-Kaduna Expressway Corridor", "lat": 9.380, "lon": 7.385, "radius_km": 2.0, "kind": "highway"},
    {"name": "Zuma Rock Natural Granite Inselberg", "lat": 9.130, "lon": 7.233, "radius_km": 1.8, "kind": "natural_outcrop"},
]


def ensure_dirs() -> None:
    """Create all project working and output directories if missing."""
    for d in (DATA_DIR, RAW_DIR, CACHE_DIR, MODELS_DIR, DOCS_DIR, DOCS_DATA_DIR):
        d.mkdir(parents=True, exist_ok=True)
