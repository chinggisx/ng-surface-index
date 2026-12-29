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

# Open administrative boundaries & global polygon seeds
GEOBOUNDARIES_ADM1_API = "https://www.geoboundaries.org/api/current/gbOpen/NGA/ADM1/"
GEOBOUNDARIES_ADM2_API = "https://www.geoboundaries.org/api/current/gbOpen/NGA/ADM2/"
ZENODO_MERGED_POLYGONS_API = "https://zenodo.org/api/records/7307210"
ZENODO_ML_READY_API = "https://zenodo.org/api/records/14195737"

# Zero-key Sentinel-2 L2A STAC API
EARTH_SEARCH_STAC_URL = "https://earth-search.aws.element84.com/v1/search"
SENTINEL2_COLLECTION = "sentinel-2-l2a"

NIGERIA_BBOX = (2.67, 4.27, 14.68, 13.89)
CU_AREA_SQKM = 0.2025
CU_AREA_HA = 20.25

COMMODITY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "limestone": ("limestone", "calcite", "chalk", "shell"),
    "granite": ("granite", "gneiss", "basalt", "quarry", "migmatite", "charnockite", "dolerite", "gabbro", "syenite"),
    "coal": ("coal", "lignite"),
    "marble_dolomite": ("marble", "dolomite"),
    "iron_laterite": ("iron", "laterite", "hematite", "magnetite", "bauxite"),
    "gold": ("gold",),
    "lithium_pegmatite": ("lithium", "spodumene", "lepidolite", "beryl", "tourmaline", "feldspar", "mica", "quartz"),
    "tin_columbite": ("cassiterite", "tin", "columbite", "tantalite", "wolfram", "niobium"),
    "lead_zinc": ("lead", "zinc", "galena", "sphalerite", "barite", "baryte"),
    "sand_clay": ("sand", "clay", "kaolin", "gypsum", "ball clay", "silica", "gravel", "shale"),
}

INDUSTRIAL_COMMODITIES = frozenset(
    {"limestone", "granite", "coal", "marble_dolomite", "iron_laterite"}
)

INDUSTRIAL_HOTSPOT_ANCHORS: list[dict] = [
    {"name": "Ewekoro Sector", "state": "Ogun", "lga": "Ewekoro", "lat": 6.898, "lon": 3.210, "radius_km": 4.5, "hint": "limestone"},
    {"name": "Sagamu Sector", "state": "Ogun", "lga": "Sagamu", "lat": 6.826, "lon": 3.605, "radius_km": 4.5, "hint": "limestone"},
    {"name": "Obajana Sector", "state": "Kogi", "lga": "Lokoja", "lat": 7.915, "lon": 6.430, "radius_km": 4.5, "hint": "limestone"},
    {"name": "Okpella Sector", "state": "Edo", "lga": "Etsako East", "lat": 7.265, "lon": 6.340, "radius_km": 4.5, "hint": "limestone"},
    {"name": "Akoko-Edo Sector", "state": "Edo", "lga": "Akoko-Edo", "lat": 7.285, "lon": 6.085, "radius_km": 4.5, "hint": "granite"},
    {"name": "Itakpe Sector", "state": "Kogi", "lga": "Adavi", "lat": 7.626, "lon": 6.320, "radius_km": 4.5, "hint": "iron_laterite"},
    {"name": "Ankpa Sector", "state": "Kogi", "lga": "Ankpa", "lat": 7.420, "lon": 7.720, "radius_km": 4.5, "hint": "coal"},
    {"name": "Mpape Sector", "state": "FCT", "lga": "Bwari", "lat": 9.128, "lon": 7.495, "radius_km": 4.5, "hint": "granite"},
    {"name": "Katampe Sector", "state": "FCT", "lga": "Abuja Municipal", "lat": 9.075, "lon": 7.365, "radius_km": 4.5, "hint": "granite"},
    {"name": "Gboko Sector", "state": "Benue", "lga": "Gboko", "lat": 7.385, "lon": 9.055, "radius_km": 4.5, "hint": "limestone"},
    {"name": "Akamkpa Sector", "state": "Cross River", "lga": "Akamkpa", "lat": 5.310, "lon": 8.345, "radius_km": 4.5, "hint": "granite"},
    {"name": "Maiganga Sector", "state": "Gombe", "lga": "Akko", "lat": 10.005, "lon": 11.175, "radius_km": 4.5, "hint": "coal"},
    {"name": "Enugu Sector", "state": "Enugu", "lga": "Enugu North", "lat": 6.445, "lon": 7.460, "radius_km": 4.5, "hint": "coal"},
    {"name": "Ashaka Sector", "state": "Gombe", "lga": "Funakaye", "lat": 10.892, "lon": 11.495, "radius_km": 4.5, "hint": "limestone"},
    {"name": "Igabi Sector", "state": "Kaduna", "lga": "Igabi", "lat": 10.665, "lon": 7.515, "radius_km": 4.5, "hint": "granite"},
    {"name": "Ajaokuta Sector", "state": "Kogi", "lga": "Ajaokuta", "lat": 7.555, "lon": 6.665, "radius_km": 4.5, "hint": "iron_laterite"},
    {"name": "Ibese Sector", "state": "Ogun", "lga": "Yewa North", "lat": 7.012, "lon": 3.045, "radius_km": 4.5, "hint": "limestone"},
    {"name": "Ado-Odo Sector", "state": "Ogun", "lga": "Ado-Odo/Ota", "lat": 6.695, "lon": 3.160, "radius_km": 4.5, "hint": "granite"},
    {"name": "Jos South Sector", "state": "Plateau", "lga": "Jos South", "lat": 9.760, "lon": 8.885, "radius_km": 4.5, "hint": "tin_columbite"},
    {"name": "Nkalagu Sector", "state": "Ebonyi", "lga": "Ishielu", "lat": 6.480, "lon": 7.775, "radius_km": 4.5, "hint": "limestone"},
]

HARD_NEGATIVE_ANCHORS: list[dict] = [
    {"name": "Urban Core A", "lat": 9.068, "lon": 7.466, "radius_km": 2.0, "kind": "urban"},
    {"name": "Urban Core B", "lat": 6.601, "lon": 3.351, "radius_km": 2.0, "kind": "urban"},
    {"name": "Urban Core C", "lat": 12.002, "lon": 8.516, "radius_km": 2.0, "kind": "urban"},
    {"name": "Savanna Farm", "lat": 11.150, "lon": 7.820, "radius_km": 2.0, "kind": "savanna_farm"},
    {"name": "River Sandbar", "lat": 7.738, "lon": 8.535, "radius_km": 2.0, "kind": "river_sand"},
    {"name": "Forest Reserve", "lat": 6.820, "lon": 4.920, "radius_km": 2.0, "kind": "forest"},
    {"name": "Semi-Arid Plain", "lat": 13.095, "lon": 5.340, "radius_km": 2.0, "kind": "arid_soil"},
    {"name": "Highway Corridor", "lat": 6.955, "lon": 3.630, "radius_km": 2.0, "kind": "highway"},
]


def ensure_dirs() -> None:
    """Create all project working and output directories if missing."""
    for d in (DATA_DIR, RAW_DIR, CACHE_DIR, MODELS_DIR, DOCS_DIR, DOCS_DATA_DIR):
        d.mkdir(parents=True, exist_ok=True)
