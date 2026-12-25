"""Central configuration for the Sana'a Public Transit Demand & Route Optimization Pipeline."""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Raw & cached data files
WORLDPOP_RASTER_PATH = DATA_DIR / "yem_ppp_2020_UNadj.tif"
BOUNDARY_CACHE_PATH = DATA_DIR / "sanaa_boundary.geojson"
ROAD_GRAPH_CACHE_PATH = DATA_DIR / "sanaa_drive.graphml"
OSM_POIS_CACHE_PATH = DATA_DIR / "sanaa_pois.geojson"
OSM_PLACES_CACHE_PATH = DATA_DIR / "sanaa_places.geojson"
CIVIC_ANCHORS_CACHE_PATH = DATA_DIR / "civic_anchors.geojson"
OPTIONAL_TRUFI_POIS_PATH = DATA_DIR / "trufi_pois.geojson"

# Pipeline outputs
ZONES_OUTPUT_PATH = OUTPUTS_DIR / "sanaa_zones.geojson"
OD_MATRIX_OUTPUT_PATH = OUTPUTS_DIR / "sanaa_od_matrix.csv"
MANDATORY_ANCHORS_OUTPUT_PATH = OUTPUTS_DIR / "mandatory_anchors.json"
DEMAND_MAP_OUTPUT_PATH = OUTPUTS_DIR / "sanaa_demand_map.html"
PROPOSED_ROUTES_OUTPUT_PATH = OUTPUTS_DIR / "proposed_routes.geojson"
PROPOSED_ROUTES_MAP_OUTPUT_PATH = OUTPUTS_DIR / "proposed_routes_map.html"
PROPOSED_STATIONS_OUTPUT_PATH = OUTPUTS_DIR / "proposed_stations.geojson"
STATION_CATCHMENT_OUTPUT_PATH = OUTPUTS_DIR / "station_catchment_500m.geojson"
STATION_CATCHMENT_PHASE1_OUTPUT_PATH = OUTPUTS_DIR / "station_catchment_phase1_500m.geojson"
MASTERPLAN_MAP_OUTPUT_PATH = OUTPUTS_DIR / "sanaa_brt_masterplan.html"
GTFS_OUTPUT_PATH = OUTPUTS_DIR / "sanaa_brt_gtfs.zip"
LIVE_SIM_HTML_OUTPUT_PATH = OUTPUTS_DIR / "sanaa_brt_live_sim.html"
IMPACT_REPORT_JSON_PATH = OUTPUTS_DIR / "impact_report.json"
IMPACT_REPORT_MD_PATH = OUTPUTS_DIR / "IMPACT_REPORT.md"
DOCS_DIR = PROJECT_ROOT / "docs"

# ---------------------------------------------------------------------------
# Spatial Reference Systems & Study Area
# ---------------------------------------------------------------------------
CRS_WGS84 = "EPSG:4326"
CRS_METRIC = "EPSG:32638"  # UTM Zone 38N (metric CRS for Sana'a, Yemen)

# Primary place queries for geocoding Sana'a via OSMnx/Nominatim
PLACE_QUERIES = [
    "Amanat Al Asimah, Yemen",
    "Sana'a, Yemen",
    "Sanaa, Yemen",
]

# Fallback bounding box for Sana'a metropolitan area (west, south, east, north) in WGS84
# Used only if Nominatim returns a point instead of a polygon boundary.
SANAA_FALLBACK_BBOX = (44.11, 15.24, 44.30, 15.49)
SANAA_CENTER_LATLON = (15.3694, 44.1910)

# ---------------------------------------------------------------------------
# Zone Grid & Population Parameters
# ---------------------------------------------------------------------------
GRID_SIZE_M = 1000.0  # 1,000 m x 1,000 m TAZ cells
MIN_POPULATION = 100.0  # Drop TAZ cells with fewer than 100 residents

# ---------------------------------------------------------------------------
# OSM POI Tags & Attraction Weights
# ---------------------------------------------------------------------------
OSM_POI_TAGS: dict[str, bool | list[str]] = {
    "shop": True,
    "amenity": [
        "university",
        "college",
        "hospital",
        "marketplace",
        "bank",
        "school",
    ],
    "tourism": ["attraction", "museum", "hotel"],
    "office": True,
    "landuse": ["commercial", "retail"],
}

# Explicit attraction weights by OSM tag value
POI_VALUE_WEIGHTS: dict[str, float] = {
    # Major trip generators
    "university": 15.0,
    "marketplace": 15.0,
    # Commercial & retail districts (landuse centroids)
    "commercial": 10.0,
    "retail": 10.0,
    # Cultural & civic hubs
    "attraction": 8.0,
    "museum": 8.0,
    # Secondary generators
    "college": 5.0,
    "school": 5.0,
    "office": 5.0,
    # Clinics/hospitals down-weighted to prevent over-tagged small clinic bias
    "hospital": 4.0,
    # Other POIs
    "bank": 1.0,
    "hotel": 1.0,
    "shop": 1.0,
}
DEFAULT_POI_WEIGHT = 1.0

# Mixed-use zone attraction blend: ATTRACTION_POI_BLEND * norm(poi_weight) + ATTRACTION_POP_BLEND * norm(pop)
ATTRACTION_POI_BLEND = 0.70
ATTRACTION_POP_BLEND = 0.30

# Mandatory civic/cultural anchors dynamically geocoded via OSMnx/Overpass & cached to data/civic_anchors.geojson
MANDATORY_ANCHORS: list[dict[str, object]] = [
    {
        "anchor_id": "bab_al_yemen",
        "name": "Bab al-Yemen (Old City / Souk al-Milh)",
        "short_name": "Bab al-Yemen",
        "queries": [
            "Bab al-Yemen, Sanaa, Yemen",
            "Bab al-Yaman, Sanaa, Yemen",
            "باب اليمن, صنعاء, اليمن",
        ],
        "overpass_tags": {"tourism": True, "historic": True, "barrier": "gate"},
        "overpass_names": ["باب اليمن", "bab al-yemen", "bab al-yaman"],
        "weight": 50.0,
        "min_lines": 2,  # Multi-line transfer hub
    },
    {
        "anchor_id": "sanaa_university",
        "name": "Sana'a University",
        "short_name": "Sana'a University",
        "queries": [
            "Sanaa University, Sanaa, Yemen",
            "Sana'a University, Sanaa, Yemen",
            "جامعة صنعاء, صنعاء, اليمن",
        ],
        "overpass_tags": {"amenity": "university"},
        "overpass_names": ["جامعة صنعاء", "sanaa university", "sana'a university"],
        "weight": 50.0,
        "min_lines": 1,
    },
    {
        "anchor_id": "al_saleh_mosque",
        "name": "Al-Saleh Mosque (Al-Sabeen)",
        "short_name": "Al-Saleh Mosque",
        "queries": [
            "Al-Saleh Mosque, Sanaa, Yemen",
            "جامع الصالح, صنعاء, اليمن",
        ],
        "overpass_tags": {"amenity": "place_of_worship"},
        "overpass_names": ["جامع الصالح", "al-saleh mosque", "al saleh mosque"],
        "weight": 50.0,
        "min_lines": 1,
    },
]

# Termini naming lookup thresholds
ANCHOR_LABEL_RADIUS_M = 500.0
PLACE_LABEL_RADIUS_M = 2000.0
OSM_PLACE_TAGS: dict[str, list[str]] = {
    "place": ["suburb", "neighbourhood", "quarter"],
}

# ---------------------------------------------------------------------------
# Network & Gravity Model Parameters
# ---------------------------------------------------------------------------
TRIPS_PER_PERSON = 1.5
BETA = 0.08  # Impedance decay parameter (per minute)
ACCESS_PENALTY_MIN = 5.0  # Access + egress penalty added to network travel time
MIN_DAILY_TRIPS = 10.0  # Filter out OD pairs below this daily trip threshold

# Fallback urban road speeds (km/h) for Sana'a when OSM maxspeed tags are missing
DEFAULT_HIGHWAY_SPEEDS_KPH: dict[str, float] = {
    "motorway": 70.0,
    "trunk": 55.0,
    "primary": 45.0,
    "secondary": 35.0,
    "tertiary": 30.0,
    "unclassified": 25.0,
    "residential": 20.0,
    "living_street": 15.0,
    "service": 15.0,
}
FALLBACK_ROAD_SPEED_KPH = 25.0

# ---------------------------------------------------------------------------
# Visualization Parameters
# ---------------------------------------------------------------------------
TOP_OD_CORRIDORS = 50
TOP_ATTRACTION_HUBS = 20

# ---------------------------------------------------------------------------
# Route Optimization Parameters (NSGA-II)
# ---------------------------------------------------------------------------
MAJOR_HIGHWAY_TYPES = {
    "trunk",
    "trunk_link",
    "primary",
    "primary_link",
    "secondary",
    "secondary_link",
}
NUM_TRUNK_LINES = 6  # Default number of trunk BRT/bus corridors (5-8 recommended)
TOP_DEMAND_ZONES_FOR_CANDIDATES = 48
MAX_CANDIDATE_ROUTES = 80
MIN_CORRIDOR_LENGTH_KM = 8.0  # Enforce full cross-city trunk corridors
MAX_CORRIDOR_LENGTH_KM = 15.0
CANDIDATE_OVERLAP_THRESHOLD = 0.65  # Edge-length Jaccard cutoff for candidate pool diversity
MAX_PAIRWISE_OVERLAP = 0.25  # Hard/penalized max 25% pairwise edge or zone-sequence overlap
CORRIDOR_CATCHMENT_M = 750.0  # Catchment buffer around trunk lines in meters
BRT_MAX_SPEED_KPH = 24.0  # Realistic BRT commercial speed cap (22-25 km/h)
BRT_DWELL_SEC_PER_STOP = 40.0  # 40-second dwell penalty per traversed zone/stop
TRANSFER_PENALTY_MIN = 6.0  # Waiting + transfer penalty between two trunk lines
UNCOVERED_TRIP_PENALTY_MIN = 75.0  # Penalty travel time for unserved OD pairs

# ---------------------------------------------------------------------------
# Stage 4: BRT Station Placement & 500 m Walk-Catchment Parameters
# ---------------------------------------------------------------------------
STATION_SPACING_MIN_M = 500.0
STATION_SPACING_TARGET_M = 650.0
STATION_SPACING_MAX_M = 800.0
STATION_HARD_MIN_SPACING_M = 400.0
TRANSFER_HUB_MERGE_RADIUS_M = 150.0
STATION_CATCHMENT_RADIUS_M = 500.0
BRT_STATION_CRUISE_SPEED_KPH = 25.0
BRT_STATION_DWELL_SEC = 40.0

# ---------------------------------------------------------------------------
# Stage 5: GTFS Export Parameters
# ---------------------------------------------------------------------------
GTFS_AGENCY_ID = "SANAA_BRT"
GTFS_AGENCY_NAME = "Sana'a BRT Authority"
GTFS_AGENCY_URL = "https://sanaa-brt.yemen-transit.org"
GTFS_AGENCY_TIMEZONE = "Asia/Aden"
GTFS_AGENCY_LANG = "ar"
GTFS_SERVICE_ID = "DAILY"
GTFS_START_DATE = "20260101"
GTFS_END_DATE = "20271231"
GTFS_SERVICE_START_MIN = 6 * 60   # 06:00
GTFS_SERVICE_END_MIN = 23 * 60    # 23:00
GTFS_PEAK_WINDOWS_MIN = [(7 * 60, 10 * 60), (15 * 60, 19 * 60)]  # 07:00-10:00, 15:00-19:00
GTFS_PEAK_HEADWAY_MIN = 5
GTFS_OFFPEAK_HEADWAY_MIN = 10

# Demand-responsive per-line headways (minutes)
GTFS_LINE_HEADWAYS_MIN: dict[str, dict[str, int]] = {
    "BRT-1": {"peak": 3, "offpeak": 8},   # Central N-S Spine
    "BRT-2": {"peak": 5, "offpeak": 10},  # Al-Saleh Mosque
    "BRT-3": {"peak": 3, "offpeak": 8},   # University Corridor
    "BRT-4": {"peak": 2, "offpeak": 6},   # Zubairi St. Spine
    "BRT-5": {"peak": 10, "offpeak": 15}, # SW Feeder
    "BRT-6": {"peak": 10, "offpeak": 15}, # East Corridor
}
GTFS_TERMINAL_LAYOVER_MIN = 10.0  # Round-trip terminal recovery/layover time (minutes)
GTFS_FLEET_SPARE_RATIO = 0.15     # 15% maintenance & operational spare fleet ratio
PHASE1_ROUTES = ("BRT-1", "BRT-4")  # Phase 1 Starter Spine (28.2 km)

# ---------------------------------------------------------------------------
# Stage 7: Live BRT Operations & Capacity Simulation Parameters
# ---------------------------------------------------------------------------
BRT_MODE_SHARE = 0.15  # 15% of modeled citywide trips choosing BRT
BRT_VEHICLE_CAPACITY = 150  # Articulated BRT bus capacity (passengers)
SIM_ZONE_MAX_ACCESS_M = 1000.0  # Max distance from zone centroid to nearest BRT station
SIM_TRANSFER_WAIT_PENALTY_SEC = 300.0  # 5-min transfer routing penalty when picking paths
SIM_SEED = 42

NSGA2_POP_SIZE = 100
NSGA2_N_GEN = 150
NSGA2_SEED = 42

# WorldPop download instructions
WORLDPOP_DOWNLOAD_URL = "https://hub.worldpop.org/geodata/summary?id=49777"
WORLDPOP_DIRECT_URL = (
    "https://data.worldpop.org/GIS/Population/Global_2000_2020/2020/YEM/"
    "yem_ppp_2020_UNadj.tif"
)
