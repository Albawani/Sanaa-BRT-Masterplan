#!/usr/bin/env python3
"""Stage 3: Multi-objective NSGA-II (pymoo) transit trunk corridor optimizer.

Features:
    - Enforces cross-city trunk lengths (8.0 - 15.0 km) using spatially stratified terminals.
    - Realistic BRT run times (24 km/h commercial speed cap + 40 s dwell per traversed zone/stop).
    - Strictly deduplicated network-wide OD demand coverage (union across all selected lines).
    - Pairwise overlap constraint & penalty limiting shared road edges / zone sequences to <= 25%.
    - Mandatory civic anchor coverage constraint (Bab al-Yemen >= 2 lines, Sana'a University >= 1,
      Al-Saleh Mosque >= 1) with permanent star markers on the output map.
    - Clean geographic termini names resolved via mandatory anchors (<500 m), OSM place tags
      (suburb/neighbourhood/quarter), or nearest major arterial street.

Inputs:
    - outputs/sanaa_zones.geojson
    - outputs/sanaa_od_matrix.csv
    - outputs/mandatory_anchors.json
    - data/sanaa_drive.graphml
Caches:
    - data/sanaa_places.geojson
Outputs:
    - outputs/proposed_routes.geojson
    - outputs/proposed_routes_map.html
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import branca.colormap as cm
import folium
import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import ElementwiseProblem
from pymoo.core.repair import Repair
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.operators.sampling.rnd import BinaryRandomSampling
from pymoo.optimize import minimize
from shapely.geometry import LineString, Point

from src import config

ROUTE_PALETTE = [
    "#00e5ff",  # Electric Cyan
    "#ff4d6d",  # Coral Red
    "#a3e635",  # Lime
    "#fbbf24",  # Amber Gold
    "#c084fc",  # Violet
    "#fb7185",  # Rose
    "#34d399",  # Emerald
    "#60a5fa",  # Sky Blue
]


@dataclass
class MandatoryAnchor:
    """Resolved mandatory civic anchor point and TAZ zone index."""

    anchor_id: str
    name: str
    short_name: str
    lat: float
    lon: float
    weight: float
    min_lines: int
    zone_id: str
    zone_idx: int
    point_metric: Point


@dataclass
class CandidateRoute:
    """Represents a single candidate trunk transit corridor on the OSM major road graph."""

    cand_id: int
    origin_zone: str
    dest_zone: str
    origin_label: str
    dest_label: str
    node_path: list[int]
    edge_keys: set[tuple[int, int]]
    edge_lengths: dict[tuple[int, int], float]
    geometry_metric: LineString
    geometry_wgs84: LineString
    length_km: float
    run_time_min: float
    commercial_speed_kph: float
    corridor_streets: str
    traversed_zone_indices: set[int]
    served_zone_indices: np.ndarray
    served_anchor_mask: np.ndarray  # bool array of shape (n_anchors,)
    zone_time_from_start: np.ndarray  # shape (n_zones,), np.nan if not served
    direct_daily_trips: float


def _clean_text(val: Any) -> str:
    """Strip Arabic tatweel, backticks, and redundant whitespace from OSM names."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    text = str(val).strip()
    if text.lower() in {"nan", "none", ""}:
        return ""
    # Remove decorative Arabic tatweel elongation character
    text = text.replace("\u0640", "")
    # Normalize backtick transliterations like `Attan or Mi`yad
    text = text.replace("`", "'").lstrip("'")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _normalize_highway_values(hw_val: Any) -> set[str]:
    """Normalize an OSM edge `highway` attribute (str or list) into a set of strings."""
    if hw_val is None:
        return set()
    if isinstance(hw_val, (list, tuple, set)):
        return {str(v).strip().lower() for v in hw_val if v is not None}
    text = str(hw_val).strip()
    if text.startswith("[") and text.endswith("]"):
        cleaned = text.strip("[]").replace("'", "").replace('"', "")
        return {part.strip().lower() for part in cleaned.split(",") if part.strip()}
    return {text.lower()} if text else set()


def _extract_street_name(name_val: Any) -> str:
    """Normalize an OSM edge `name` attribute (str or list) into a clean string."""
    if name_val is None:
        return ""
    if isinstance(name_val, (list, tuple)):
        parts = [_clean_text(v) for v in name_val if _clean_text(v)]
        return parts[0] if parts else ""
    text = str(name_val).strip()
    if text.lower() in {"nan", "none", ""}:
        return ""
    if text.startswith("[") and text.endswith("]"):
        cleaned = text.strip("[]").replace("'", "").replace('"', "")
        parts = [_clean_text(p) for p in cleaned.split(",") if _clean_text(p)]
        return parts[0] if parts else ""
    return _clean_text(text)


def _ensure_travel_times(G: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """Ensure edges in loaded GraphML have numeric length and travel_time."""
    sample_edge = next(iter(G.edges(data=True)), None)
    if sample_edge is None or "travel_time" not in sample_edge[2]:
        G = ox.routing.add_edge_speeds(
            G,
            hwy_speeds=config.DEFAULT_HIGHWAY_SPEEDS_KPH,
            fallback=config.FALLBACK_ROAD_SPEED_KPH,
        )
        G = ox.routing.add_edge_travel_times(G)
    else:
        for _, _, data in G.edges(data=True):
            if "travel_time" in data:
                data["travel_time"] = float(data["travel_time"])
            if "length" in data:
                data["length"] = float(data["length"])
    return G


def load_mandatory_anchors(
    anchors_path: Path,
    anchors_cache_path: Path,
    zones_metric: gpd.GeoDataFrame,
    zone_to_idx: dict[str, int],
) -> list[MandatoryAnchor]:
    """Load dynamically resolved mandatory civic anchors from JSON or cached GeoJSON."""
    raw_list: list[dict[str, Any]] = []
    if anchors_path.exists():
        print(f"[Anchors] Loading mandatory civic anchors from {anchors_path}")
        raw_list = json.loads(anchors_path.read_text(encoding="utf-8"))
    elif anchors_cache_path.exists():
        print(f"[Anchors] Loading cached civic anchors from {anchors_cache_path}")
        gdf = gpd.read_file(anchors_cache_path).to_crs(config.CRS_WGS84)
        for _, row in gdf.iterrows():
            pt = row.geometry.centroid
            raw_list.append(
                {
                    "anchor_id": row["anchor_id"],
                    "name": row["name"],
                    "short_name": row.get("short_name", row["name"]),
                    "lat": float(row.get("lat", pt.y)),
                    "lon": float(row.get("lon", pt.x)),
                    "weight": float(row.get("weight", 50.0)),
                    "min_lines": int(row.get("min_lines", 1)),
                }
            )
    else:
        raise FileNotFoundError(
            f"Neither {anchors_path} nor {anchors_cache_path} exists. "
            "Run `python src/01_build_od_matrix.py` first to geocode and cache civic anchors."
        )

    anchors: list[MandatoryAnchor] = []
    for item in raw_list:
        lat = float(item["lat"])
        lon = float(item["lon"])
        pt_metric = (
            gpd.GeoSeries([Point(lon, lat)], crs=config.CRS_WGS84)
            .to_crs(config.CRS_METRIC)
            .iloc[0]
        )

        zone_id = str(item.get("zone_id", ""))
        if zone_id in zone_to_idx:
            z_idx = zone_to_idx[zone_id]
        else:
            hits = zones_metric[zones_metric.geometry.contains(pt_metric)]
            if not hits.empty:
                z_idx = int(hits.index[0])
            else:
                z_idx = int(zones_metric.geometry.distance(pt_metric).idxmin())
            zone_id = str(zones_metric.loc[z_idx, "zone_id"])

        anchors.append(
            MandatoryAnchor(
                anchor_id=str(item["anchor_id"]),
                name=str(item["name"]),
                short_name=str(item.get("short_name", item["name"])),
                lat=lat,
                lon=lon,
                weight=float(item.get("weight", 50.0)),
                min_lines=int(item.get("min_lines", 1)),
                zone_id=zone_id,
                zone_idx=z_idx,
                point_metric=pt_metric,
            )
        )

    for a in anchors:
        print(
            f"  - {a.name} -> {a.zone_id} (min_lines >= {a.min_lines})"
        )
    return anchors


def load_or_fetch_osm_places(
    boundary_path: Path,
    places_cache_path: Path,
    zones_wgs84: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Load cached OSM place labels (suburb, neighbourhood, quarter) or fetch from Overpass."""
    if places_cache_path.exists():
        print(f"[Cache] Loading OSM place labels from {places_cache_path}")
        places_gdf = gpd.read_file(places_cache_path)
        if places_gdf.crs is None:
            places_gdf = places_gdf.set_crs(config.CRS_WGS84)
        return places_gdf.to_crs(config.CRS_METRIC)

    print("[OSM] Fetching place labels (suburb, neighbourhood, quarter) for clean termini names...")
    if boundary_path.exists():
        boundary_poly = gpd.read_file(boundary_path).to_crs(config.CRS_WGS84).geometry.union_all()
    else:
        boundary_poly = zones_wgs84.to_crs(config.CRS_WGS84).geometry.union_all()

    try:
        raw_places = ox.features_from_polygon(boundary_poly, tags=config.OSM_PLACE_TAGS)
    except Exception as exc:
        print(f"[OSM] Warning: place label download failed ({exc}); using street fallback.")
        return gpd.GeoDataFrame(
            columns=["place_type", "clean_name", "has_en", "geometry"],
            geometry="geometry",
            crs=config.CRS_METRIC,
        )

    if raw_places.empty:
        return gpd.GeoDataFrame(
            columns=["place_type", "clean_name", "has_en", "geometry"],
            geometry="geometry",
            crs=config.CRS_METRIC,
        )

    raw_places = raw_places[raw_places.geometry.notna() & ~raw_places.geometry.is_empty].copy()
    metric_geoms = raw_places.to_crs(config.CRS_METRIC).geometry
    pts_metric = metric_geoms.where(metric_geoms.geom_type == "Point", metric_geoms.centroid)
    pts_wgs84 = gpd.GeoSeries(pts_metric, crs=config.CRS_METRIC).to_crs(config.CRS_WGS84)

    rows: list[dict[str, Any]] = []
    valid_geoms: list[Point] = []
    for (_, row), geom in zip(raw_places.iterrows(), pts_wgs84.values):
        name_en = _clean_text(row.get("name:en"))
        name_def = _clean_text(row.get("name"))
        name_ar = _clean_text(row.get("name:ar"))
        clean_name = name_en or name_def or name_ar
        if not clean_name:
            continue
        place_type = _clean_text(row.get("place")).lower() or "neighbourhood"
        rows.append(
            {
                "place_type": place_type,
                "clean_name": clean_name,
                "has_en": bool(name_en),
            }
        )
        valid_geoms.append(geom)

    places_wgs84 = gpd.GeoDataFrame(rows, geometry=valid_geoms, crs=config.CRS_WGS84)
    places_cache_path.parent.mkdir(parents=True, exist_ok=True)
    places_wgs84.to_file(places_cache_path, driver="GeoJSON")
    print(f"[Cache] Saved {len(places_wgs84)} named OSM place labels to {places_cache_path}")
    return places_wgs84.to_crs(config.CRS_METRIC)


def _nearest_major_street_name(
    G_major: nx.Graph,
    node_id: int,
    node_point_metric: Point,
    major_named_edges: list[tuple[LineString, str]],
) -> str:
    """Return the nearest named primary/secondary/trunk street for a terminus node."""
    # 1. Direct incident major edges first
    for _, _, edata in G_major.edges(node_id, data=True):
        hw = _normalize_highway_values(edata.get("highway"))
        sname = _extract_street_name(edata.get("name"))
        if sname and (hw & config.MAJOR_HIGHWAY_TYPES):
            return sname

    # 2. Nearest named major edge within 800 m
    best_name = ""
    best_dist = 800.0
    for edge_geom, sname in major_named_edges:
        d = float(edge_geom.distance(node_point_metric))
        if d < best_dist:
            best_dist = d
            best_name = sname
    return best_name


def resolve_terminus_label(
    node_id: int,
    node_point_metric: Point,
    zone_id: str,
    anchors: list[MandatoryAnchor],
    places_metric: gpd.GeoDataFrame,
    G_major: nx.Graph,
    major_named_edges: list[tuple[LineString, str]],
) -> tuple[str, str]:
    """Resolve clean geographic label for a corridor terminus.

    Priority:
        1. Mandatory civic anchor within 500 m.
        2. Nearest named OSM `place` (suburb / neighbourhood / quarter) within 2,000 m.
        3. Nearest major named street (primary / secondary / trunk).
        4. Fallback to zone_id.

    Returns (primary_label, nearest_major_street).
    """
    nearest_street = _nearest_major_street_name(
        G_major=G_major,
        node_id=node_id,
        node_point_metric=node_point_metric,
        major_named_edges=major_named_edges,
    )

    # 1. Check mandatory civic anchors within 500 m
    best_anchor: tuple[float, MandatoryAnchor] | None = None
    for a in anchors:
        dist = float(node_point_metric.distance(a.point_metric))
        if dist <= config.ANCHOR_LABEL_RADIUS_M:
            if best_anchor is None or dist < best_anchor[0]:
                best_anchor = (dist, a)
    if best_anchor is not None:
        return best_anchor[1].short_name, nearest_street

    # 2. Nearest named OSM place (suburb, neighbourhood, quarter) within 2,000 m
    if not places_metric.empty:
        dists = places_metric.geometry.distance(node_point_metric).to_numpy(dtype=np.float64)
        within_idx = np.flatnonzero(dists <= config.PLACE_LABEL_RADIUS_M)
        if len(within_idx) > 0:
            # Prefer nearest place, with a gentle preference for clean suburb/English labels
            # when two places are within ~250 m of each other
            best_score = float("inf")
            best_label = ""
            for idx in within_idx:
                row = places_metric.iloc[int(idx)]
                d = float(dists[int(idx)])
                ptype = str(row.get("place_type", ""))
                has_en = bool(row.get("has_en", False))
                bonus = (120.0 if ptype in {"suburb", "quarter"} else 0.0) + (
                    150.0 if has_en else 0.0
                )
                score = max(d - bonus, 0.0)
                if score < best_score:
                    best_score = score
                    best_label = str(row["clean_name"])
            if best_label:
                return best_label, nearest_street

    # 3. Fallback to nearest major named street
    if nearest_street:
        return nearest_street, nearest_street

    return zone_id, ""


def format_route_termini_names(
    origin_label: str,
    origin_street: str,
    dest_label: str,
    dest_street: str,
) -> tuple[str, str]:
    """Disambiguate termini if both ends resolve to the exact same broad suburb name."""
    if origin_label.strip().lower() != dest_label.strip().lower():
        return origin_label, dest_label

    o_out = f"{origin_label} ({origin_street})" if origin_street else f"{origin_label} (North/West)"
    d_out = f"{dest_label} ({dest_street})" if dest_street else f"{dest_label} (South/East)"
    if o_out.strip().lower() == d_out.strip().lower():
        o_out = f"{origin_label} Terminal A"
        d_out = f"{dest_label} Terminal B"
    return o_out, d_out


def extract_major_road_graph(
    G: nx.MultiDiGraph,
    brt_max_speed_kph: float = config.BRT_MAX_SPEED_KPH,
) -> nx.Graph:
    """Extract an undirected major arterial road network (trunk, primary, secondary)
    with BRT-capped running times on every edge.
    """
    G = _ensure_travel_times(G)

    tier_sets = [
        ("trunk/primary/secondary", config.MAJOR_HIGHWAY_TYPES),
        (
            "trunk/primary/secondary/tertiary",
            config.MAJOR_HIGHWAY_TYPES | {"tertiary", "tertiary_link"},
        ),
        ("all drivable roads", None),
    ]

    selected_graph: nx.Graph | None = None
    for label, allowed_types in tier_sets:
        H = nx.Graph()
        H.graph.update(G.graph)

        for u, v, data in G.edges(data=True):
            if u == v:
                continue
            if allowed_types is not None:
                hw_vals = _normalize_highway_values(data.get("highway"))
                if not (hw_vals & allowed_types):
                    continue

            length_m = float(data.get("length", 0.0))
            car_tt_sec = float(data.get("travel_time", max(length_m / 8.0, 1.0)))
            road_speed_kph = (
                (length_m / car_tt_sec) * 3.6 if car_tt_sec > 0 and length_m > 0 else brt_max_speed_kph
            )
            brt_speed_kph = min(road_speed_kph, brt_max_speed_kph)
            brt_tt_sec = (length_m / 1000.0) / max(brt_speed_kph, 5.0) * 3600.0

            geom = data.get("geometry")
            if geom is None:
                u_data = G.nodes[u]
                v_data = G.nodes[v]
                geom = LineString(
                    [(float(u_data["x"]), float(u_data["y"])), (float(v_data["x"]), float(v_data["y"]))]
                )
            street_name = _extract_street_name(data.get("name"))

            if not H.has_node(u):
                H.add_node(u, **G.nodes[u])
            if not H.has_node(v):
                H.add_node(v, **G.nodes[v])

            if not H.has_edge(u, v) or brt_tt_sec < H[u][v]["brt_time"]:
                H.add_edge(
                    u,
                    v,
                    length=length_m,
                    travel_time=car_tt_sec,
                    brt_time=brt_tt_sec,
                    geometry=geom,
                    name=street_name,
                    highway=data.get("highway", ""),
                )

        if H.number_of_nodes() >= 2 and H.number_of_edges() >= 1:
            lcc_nodes = max(nx.connected_components(H), key=len)
            H_lcc = H.subgraph(lcc_nodes).copy()
            if H_lcc.number_of_edges() >= 15 or allowed_types is None:
                selected_graph = H_lcc
                print(
                    f"[Network] Extracted major road network ({label}): "
                    f"{selected_graph.number_of_nodes():,} nodes, "
                    f"{selected_graph.number_of_edges():,} edges "
                    f"(BRT speed cap: {brt_max_speed_kph:.0f} km/h)."
                )
                break
            else:
                print(
                    f"[Network] Subgraph ({label}) has only {H_lcc.number_of_edges()} edges; "
                    "broadening road classes for connectivity..."
                )

    if selected_graph is None or selected_graph.number_of_edges() == 0:
        raise RuntimeError("Could not extract a connected road network from the graph.")

    return selected_graph


def _build_path_linestring_wgs84(G_major: nx.Graph, node_path: list[int]) -> LineString:
    """Reconstruct an ordered WGS84 LineString along a node path in G_major."""
    coords: list[tuple[float, float]] = []
    for u, v in zip(node_path[:-1], node_path[1:]):
        edge_data = G_major[u][v]
        geom = edge_data.get("geometry")
        ux, uy = float(G_major.nodes[u]["x"]), float(G_major.nodes[u]["y"])
        vx, vy = float(G_major.nodes[v]["x"]), float(G_major.nodes[v]["y"])

        if isinstance(geom, LineString) and len(geom.coords) >= 2:
            seg = list(geom.coords)
            d_start = (seg[0][0] - ux) ** 2 + (seg[0][1] - uy) ** 2
            d_end = (seg[-1][0] - ux) ** 2 + (seg[-1][1] - uy) ** 2
            if d_end < d_start:
                seg = list(reversed(seg))
        else:
            seg = [(ux, uy), (vx, vy)]

        if coords and coords[-1] == seg[0]:
            coords.extend(seg[1:])
        else:
            coords.extend(seg)

    if len(coords) < 2:
        u, v = node_path[0], node_path[-1]
        coords = [
            (float(G_major.nodes[u]["x"]), float(G_major.nodes[u]["y"])),
            (float(G_major.nodes[v]["x"]), float(G_major.nodes[v]["y"])),
        ]
    return LineString(coords)


def compute_edge_overlap_ratio(
    edges_a: dict[tuple[int, int], float],
    edges_b: dict[tuple[int, int], float],
) -> float:
    """Compute max(length-weighted, count-based) edge overlap ratio relative to the shorter line."""
    keys_a = set(edges_a.keys())
    keys_b = set(edges_b.keys())
    common = keys_a & keys_b
    if not common:
        return 0.0

    count_overlap = len(common) / max(min(len(keys_a), len(keys_b)), 1)
    shared_len = sum(edges_a[k] for k in common)
    min_len = min(sum(edges_a.values()), sum(edges_b.values()))
    len_overlap = shared_len / max(min_len, 1e-6)
    return float(max(count_overlap, len_overlap))


def compute_zone_overlap_ratio(zones_a: set[int], zones_b: set[int]) -> float:
    """Compute centerline-traversed zone-sequence overlap ratio relative to the shorter line."""
    if not zones_a or not zones_b:
        return 0.0
    common = len(zones_a & zones_b)
    return float(common / max(min(len(zones_a), len(zones_b)), 1))


def select_stratified_terminal_zones(
    zones_metric: gpd.GeoDataFrame,
    zone_activity: np.ndarray,
    mandatory_zone_indices: list[int],
    target_count: int = config.TOP_DEMAND_ZONES_FOR_CANDIDATES,
) -> list[int]:
    """Select spatially stratified demand hubs always including all mandatory civic anchors."""
    active_indices = [int(i) for i in np.argsort(zone_activity)[::-1] if zone_activity[i] > 0]
    if len(active_indices) <= target_count:
        out = list(dict.fromkeys(mandatory_zone_indices + active_indices))
        return out

    centroids = zones_metric.geometry.centroid
    cx = centroids.x.to_numpy(dtype=np.float64)
    cy = centroids.y.to_numpy(dtype=np.float64)
    pops = zones_metric["population"].to_numpy(dtype=np.float64)
    pop_sum = max(float(pops.sum()), 1.0)
    center_x = float(np.dot(cx, pops) / pop_sum)
    center_y = float(np.dot(cy, pops) / pop_sum)

    dx = cx - center_x
    dy = cy - center_y
    radii_km = np.hypot(dx, dy) / 1000.0
    angles = np.mod(np.degrees(np.arctan2(dy, dx)), 360.0)

    selected: list[int] = []
    selected_set: set[int] = set()

    # 0. Seed mandatory civic anchors unconditionally
    for z_idx in mandatory_zone_indices:
        if z_idx not in selected_set:
            selected.append(int(z_idx))
            selected_set.add(int(z_idx))

    def _try_add(z_idx: int, min_spacing_m: float) -> bool:
        if z_idx in selected_set:
            return False
        for existing in selected:
            if np.hypot(cx[z_idx] - cx[existing], cy[z_idx] - cy[existing]) < min_spacing_m:
                return False
        selected.append(z_idx)
        selected_set.add(z_idx)
        return True

    # 1. Core high-demand anchors (spaced >= 1.2 km)
    core_quota = max(14, target_count // 3)
    for z_idx in active_indices:
        if len(selected) >= core_quota:
            break
        _try_add(z_idx, min_spacing_m=1200.0)

    # 2. Outer directional sectors (8 compass octants, 3.0 - 14.0 km from urban center)
    n_sectors = 8
    per_sector = max(3, (target_count - len(selected)) // n_sectors + 1)
    for sector in range(n_sectors):
        a_lo = sector * (360.0 / n_sectors)
        a_hi = (sector + 1) * (360.0 / n_sectors)
        sector_candidates = [
            z_idx
            for z_idx in active_indices
            if (a_lo <= angles[z_idx] < a_hi) and (3.0 <= radii_km[z_idx] <= 14.0)
        ]
        added_in_sector = 0
        for z_idx in sector_candidates:
            if added_in_sector >= per_sector or len(selected) >= target_count:
                break
            if _try_add(z_idx, min_spacing_m=1800.0):
                added_in_sector += 1

    # 3. Fill any remaining slots with highest-activity zones spaced >= 1.2 km
    for z_idx in active_indices:
        if len(selected) >= target_count:
            break
        _try_add(z_idx, min_spacing_m=1200.0)

    return selected


def generate_candidate_corridors(
    G_major: nx.Graph,
    zones_metric: gpd.GeoDataFrame,
    od_orig: np.ndarray,
    od_dest: np.ndarray,
    od_trips: np.ndarray,
    anchors: list[MandatoryAnchor],
    places_metric: gpd.GeoDataFrame,
    top_zones_count: int = config.TOP_DEMAND_ZONES_FOR_CANDIDATES,
    max_candidates: int = config.MAX_CANDIDATE_ROUTES,
    min_length_km: float = config.MIN_CORRIDOR_LENGTH_KM,
    max_length_km: float = config.MAX_CORRIDOR_LENGTH_KM,
    catchment_m: float = config.CORRIDOR_CATCHMENT_M,
    overlap_threshold: float = config.CANDIDATE_OVERLAP_THRESHOLD,
    dwell_sec_per_stop: float = config.BRT_DWELL_SEC_PER_STOP,
) -> list[CandidateRoute]:
    """Generate deduplicated 8-15 km shortest-path candidate trunk corridors on G_major."""
    n_zones = len(zones_metric)
    zone_ids = zones_metric["zone_id"].to_numpy()

    zone_activity = np.zeros(n_zones, dtype=np.float64)
    np.add.at(zone_activity, od_orig, od_trips)
    np.add.at(zone_activity, od_dest, od_trips)

    mandatory_zone_indices = [a.zone_idx for a in anchors]
    top_indices = select_stratified_terminal_zones(
        zones_metric=zones_metric,
        zone_activity=zone_activity,
        mandatory_zone_indices=mandatory_zone_indices,
        target_count=top_zones_count,
    )

    G_major_multi = nx.MultiDiGraph(G_major)
    G_major_proj = ox.project_graph(G_major_multi, to_crs=config.CRS_METRIC)

    # Precompute metric named major edges for street fallback naming
    named_edge_geoms_wgs: list[LineString] = []
    named_edge_labels: list[str] = []
    for _, _, edata in G_major.edges(data=True):
        sname = _extract_street_name(edata.get("name"))
        hw = _normalize_highway_values(edata.get("highway"))
        geom = edata.get("geometry")
        if sname and isinstance(geom, LineString) and (hw & config.MAJOR_HIGHWAY_TYPES):
            named_edge_geoms_wgs.append(geom)
            named_edge_labels.append(sname)
    if named_edge_geoms_wgs:
        named_edge_geoms_metric = (
            gpd.GeoSeries(named_edge_geoms_wgs, crs=config.CRS_WGS84)
            .to_crs(config.CRS_METRIC)
            .tolist()
        )
        major_named_edges = list(zip(named_edge_geoms_metric, named_edge_labels))
    else:
        major_named_edges = []

    centroids_metric = zones_metric.geometry.centroid
    top_cx = centroids_metric.iloc[top_indices].x.to_numpy()
    top_cy = centroids_metric.iloc[top_indices].y.to_numpy()
    snapped_nodes = ox.distance.nearest_nodes(G_major_proj, X=top_cx, Y=top_cy)

    terminal_nodes: list[tuple[int, int]] = []
    seen_nodes: set[int] = set()
    for z_idx, r_node in zip(top_indices, snapped_nodes):
        node_int = int(r_node)
        if node_int not in seen_nodes:
            seen_nodes.add(node_int)
            terminal_nodes.append((z_idx, node_int))

    # Precompute clean geographic label + nearest street for every terminal road node
    terminal_label_cache: dict[int, tuple[str, str]] = {}
    for z_idx, node_int in terminal_nodes:
        node_pt_metric = Point(
            float(G_major_proj.nodes[node_int]["x"]),
            float(G_major_proj.nodes[node_int]["y"]),
        )
        terminal_label_cache[node_int] = resolve_terminus_label(
            node_id=node_int,
            node_point_metric=node_pt_metric,
            zone_id=str(zone_ids[z_idx]),
            anchors=anchors,
            places_metric=places_metric,
            G_major=G_major,
            major_named_edges=major_named_edges,
        )

    print(
        f"[Candidates] Selected {len(terminal_nodes)} spatially stratified major-road terminals "
        f"(including all {len(anchors)} mandatory civic anchors)."
    )
    if len(terminal_nodes) < 2:
        raise RuntimeError("Fewer than 2 distinct terminal nodes found on the major road graph.")

    all_paths: dict[int, dict[int, list[int]]] = {}
    for _, node_u in terminal_nodes:
        all_paths[node_u] = nx.single_source_dijkstra_path(
            G_major, source=node_u, weight="brt_time"
        )

    zone_centroid_points: list[Point] = list(centroids_metric.values)
    zone_geoms = zones_metric.geometry
    n_anchors = len(anchors)

    def _collect_raw_candidates(min_len: float, max_len: float) -> list[CandidateRoute]:
        raw: list[CandidateRoute] = []
        cand_counter = 0
        for (zi, node_u), (zj, node_v) in combinations(terminal_nodes, 2):
            path = all_paths[node_u].get(node_v)
            if not path or len(path) < 2:
                continue

            edge_lengths: dict[tuple[int, int], float] = {}
            total_len_m = 0.0
            total_brt_running_sec = 0.0
            street_names: list[str] = []

            for u, v in zip(path[:-1], path[1:]):
                edata = G_major[u][v]
                elen = float(edata.get("length", 0.0))
                ett = float(edata.get("brt_time", edata.get("travel_time", 0.0)))
                key = (min(u, v), max(u, v))
                edge_lengths[key] = elen
                total_len_m += elen
                total_brt_running_sec += ett
                sname = str(edata.get("name", "")).strip()
                if sname and sname not in street_names:
                    street_names.append(sname)

            length_km = total_len_m / 1000.0
            if length_km < min_len or length_km > max_len:
                continue

            line_wgs84 = _build_path_linestring_wgs84(G_major, path)
            line_metric = (
                gpd.GeoSeries([line_wgs84], crs=config.CRS_WGS84)
                .to_crs(config.CRS_METRIC)
                .iloc[0]
            )
            if not isinstance(line_metric, LineString) or line_metric.length <= 0:
                continue

            # Centerline-traversed zones represent corridor stops (~1 stop per km)
            traversed_mask = zone_geoms.intersects(line_metric).to_numpy()
            traversed_indices = set(np.flatnonzero(traversed_mask).tolist())
            n_stops = max(len(traversed_indices), 2)

            # Realistic BRT runtime = speed-capped running time + 40 s dwell per stop/zone
            dwell_sec = n_stops * dwell_sec_per_stop
            run_time_min = (total_brt_running_sec + dwell_sec) / 60.0
            commercial_speed_kph = length_km / max(run_time_min / 60.0, 1e-6)

            # Walkable catchment buffer around corridor
            buffer_geom = line_metric.buffer(catchment_m)
            served_mask = zone_geoms.intersects(buffer_geom).to_numpy()
            served_indices = np.flatnonzero(served_mask)

            # Direct service check for mandatory anchors (both anchor TAZ and exact landmark point)
            served_anchor_mask = np.zeros(n_anchors, dtype=bool)
            for a_i, anchor in enumerate(anchors):
                in_zone = bool(served_mask[anchor.zone_idx])
                near_pt = float(line_metric.distance(anchor.point_metric)) <= catchment_m
                served_anchor_mask[a_i] = in_zone and near_pt

            zone_time_from_start = np.full(n_zones, np.nan, dtype=np.float64)
            line_len_m = line_metric.length
            for z_idx in served_indices:
                frac = line_metric.project(zone_centroid_points[z_idx]) / line_len_m
                zone_time_from_start[z_idx] = frac * run_time_min

            direct_mask = served_mask[od_orig] & served_mask[od_dest]
            direct_trips = float(od_trips[direct_mask].sum())

            o_lbl_raw, o_street = terminal_label_cache[node_u]
            d_lbl_raw, d_street = terminal_label_cache[node_v]
            o_lbl, d_lbl = format_route_termini_names(o_lbl_raw, o_street, d_lbl_raw, d_street)

            corridor_streets = ", ".join(street_names[:5]) if street_names else "Major Arterial"
            raw.append(
                CandidateRoute(
                    cand_id=cand_counter,
                    origin_zone=str(zone_ids[zi]),
                    dest_zone=str(zone_ids[zj]),
                    origin_label=o_lbl,
                    dest_label=d_lbl,
                    node_path=path,
                    edge_keys=set(edge_lengths.keys()),
                    edge_lengths=edge_lengths,
                    geometry_metric=line_metric,
                    geometry_wgs84=line_wgs84,
                    length_km=length_km,
                    run_time_min=run_time_min,
                    commercial_speed_kph=commercial_speed_kph,
                    corridor_streets=corridor_streets,
                    traversed_zone_indices=traversed_indices,
                    served_zone_indices=served_indices,
                    served_anchor_mask=served_anchor_mask,
                    zone_time_from_start=zone_time_from_start,
                    direct_daily_trips=direct_trips,
                )
            )
            cand_counter += 1
        return raw

    raw_candidates = _collect_raw_candidates(min_length_km, max_length_km)
    if len(raw_candidates) < max(config.NUM_TRUNK_LINES, 6):
        print(
            f"[Candidates] Only {len(raw_candidates)} corridors within "
            f"[{min_length_km:.1f}, {max_length_km:.1f}] km; relaxing length filter..."
        )
        raw_candidates = _collect_raw_candidates(0.5, 40.0)

    if not raw_candidates:
        raise RuntimeError("No valid candidate trunk corridors could be generated.")

    # Deduplicate candidate pool while guaranteeing diverse corridors serving each mandatory anchor
    raw_candidates.sort(key=lambda c: c.direct_daily_trips, reverse=True)
    deduped: list[CandidateRoute] = []
    kept_ids: set[int] = set()

    def _try_keep(cand: CandidateRoute, ov_limit: float) -> bool:
        if cand.cand_id in kept_ids:
            return False
        if any(
            compute_edge_overlap_ratio(cand.edge_lengths, kept.edge_lengths) >= ov_limit
            for kept in deduped
        ):
            return False
        deduped.append(cand)
        kept_ids.add(cand.cand_id)
        return True

    # Pass 1: Reserve up to 12 diverse corridors per mandatory anchor (so all anchors have rich options)
    for a_i in range(n_anchors):
        anchor_cands = [c for c in raw_candidates if c.served_anchor_mask[a_i]]
        added = 0
        for cand in anchor_cands:
            if added >= 12 or len(deduped) >= max_candidates:
                break
            if _try_keep(cand, overlap_threshold):
                added += 1

    # Pass 2: Fill remaining slots greedily by highest direct demand
    for cand in raw_candidates:
        if len(deduped) >= max_candidates:
            break
        _try_keep(cand, overlap_threshold)

    # Pass 3: Safety check — if any anchor still has < 4 candidates, top up with looser overlap
    for a_i in range(n_anchors):
        cur_count = sum(1 for c in deduped if c.served_anchor_mask[a_i])
        if cur_count < 4:
            for cand in raw_candidates:
                if cand.served_anchor_mask[a_i] and cand.cand_id not in kept_ids:
                    deduped.append(cand)
                    kept_ids.add(cand.cand_id)
                    cur_count += 1
                if cur_count >= 4:
                    break

    for idx, cand in enumerate(deduped):
        cand.cand_id = idx

    anchor_pool_summary = ", ".join(
        f"{a.short_name}: {sum(1 for c in deduped if c.served_anchor_mask[i])}"
        for i, a in enumerate(anchors)
    )
    print(
        f"[Candidates] Generated {len(raw_candidates)} corridors in [{min_length_km:.1f}, "
        f"{max_length_km:.1f}] km; retained {len(deduped)} distinct candidates "
        f"(anchor coverage in pool -> {anchor_pool_summary})."
    )
    return deduped


class AnchorOverlapCardinalityRepair(Repair):
    """Repair binary chromosomes to select `k` routes respecting <= 25% overlap & mandatory anchors."""

    def __init__(
        self,
        k: int,
        overlap_matrix: np.ndarray,
        serves_anchor: np.ndarray,
        anchor_min_lines: np.ndarray,
        max_overlap_limit: float = config.MAX_PAIRWISE_OVERLAP,
        seed: int = config.NSGA2_SEED,
    ) -> None:
        super().__init__()
        self.k = k
        self.overlap_matrix = overlap_matrix
        self.serves_anchor = serves_anchor
        self.anchor_min_lines = anchor_min_lines
        self.max_overlap_limit = max_overlap_limit
        self.rng = np.random.default_rng(seed)

    def _do(self, problem: Any, X: np.ndarray, **kwargs: Any) -> np.ndarray:
        X_repaired = X.astype(bool).copy()
        n_anchors = self.serves_anchor.shape[1]

        for i in range(X_repaired.shape[0]):
            row = X_repaired[i]
            active = list(np.flatnonzero(row))

            # 1. Trim excess active routes (dropping worst-overlapping routes first)
            while len(active) > self.k:
                sub = self.overlap_matrix[np.ix_(active, active)]
                if float(sub.max()) > self.max_overlap_limit:
                    over_counts = (sub > self.max_overlap_limit).sum(axis=1)
                    worst_pos = int(np.argmax(over_counts + sub.max(axis=1)))
                    drop_idx = active.pop(worst_pos)
                else:
                    drop_pos = int(self.rng.integers(0, len(active)))
                    drop_idx = active.pop(drop_pos)
                row[drop_idx] = False

            # 2. Fill missing slots preferring non-overlapping routes that cover under-served anchors
            while len(active) < self.k:
                inactive = np.flatnonzero(~row)
                if len(inactive) == 0:
                    break
                cur_anchor_counts = (
                    self.serves_anchor[active].sum(axis=0)
                    if active
                    else np.zeros(n_anchors, dtype=int)
                )
                needed_anchors = cur_anchor_counts < self.anchor_min_lines

                if not active:
                    valid = inactive
                else:
                    max_ovs = self.overlap_matrix[np.ix_(inactive, active)].max(axis=1)
                    valid = inactive[max_ovs <= self.max_overlap_limit]
                    if len(valid) == 0:
                        valid = inactive[np.argsort(max_ovs)[: min(5, len(inactive))]]

                if np.any(needed_anchors):
                    helps = self.serves_anchor[valid][:, needed_anchors].sum(axis=1)
                    best_help = int(helps.max())
                    if best_help > 0:
                        valid = valid[helps == best_help]

                pick = int(self.rng.choice(valid))
                row[pick] = True
                active.append(pick)

            # 3. Resolve remaining overlap violations via targeted swaps
            for _ in range(3):
                if len(active) < 2:
                    break
                sub = self.overlap_matrix[np.ix_(active, active)]
                if float(sub.max()) <= self.max_overlap_limit:
                    break
                over_counts = (sub > self.max_overlap_limit).sum(axis=1)
                worst_pos = int(np.argmax(over_counts + sub.max(axis=1)))
                removed = active.pop(worst_pos)
                row[removed] = False

                inactive = np.flatnonzero(~row)
                max_ovs = self.overlap_matrix[np.ix_(inactive, active)].max(axis=1)
                valid = inactive[max_ovs <= self.max_overlap_limit]
                pick = (
                    int(self.rng.choice(valid))
                    if len(valid) > 0
                    else int(inactive[int(np.argmin(max_ovs))])
                )
                row[pick] = True
                active.append(pick)

            # 4. Ensure every mandatory anchor meets its min_lines target without breaking <=25% overlap
            if n_anchors > 0 and len(active) == self.k:
                for _ in range(n_anchors + 2):
                    counts = self.serves_anchor[active].sum(axis=0)
                    shortfalls = np.maximum(0, self.anchor_min_lines - counts)
                    if shortfalls.sum() == 0:
                        break
                    # Prioritize completely uncovered anchors first, then multi-line hubs
                    uncovered = np.flatnonzero(counts == 0)
                    target_a = (
                        int(uncovered[0])
                        if len(uncovered) > 0
                        else int(np.argmax(shortfalls))
                    )

                    # Find replaceable active route that doesn't increase shortfall elsewhere
                    replaceable_positions: list[int] = []
                    for pos, r_idx in enumerate(active):
                        after_counts = counts - self.serves_anchor[r_idx]
                        # Safe to remove if it doesn't drop another satisfied anchor below min_lines
                        safe = True
                        for a_j in range(n_anchors):
                            if counts[a_j] >= self.anchor_min_lines[a_j] and after_counts[a_j] < self.anchor_min_lines[a_j]:
                                safe = False
                                break
                        if safe:
                            replaceable_positions.append(pos)

                    if not replaceable_positions:
                        break

                    # Pick an inactive candidate covering target_a that stays <= max_overlap_limit
                    swapped = False
                    self.rng.shuffle(replaceable_positions)
                    for pos in replaceable_positions:
                        remaining = [r for idx_p, r in enumerate(active) if idx_p != pos]
                        inactive = np.flatnonzero(~row)
                        covering = inactive[self.serves_anchor[inactive, target_a]]
                        if len(covering) == 0:
                            continue
                        max_ovs = self.overlap_matrix[np.ix_(covering, remaining)].max(axis=1)
                        feasible_cov = covering[max_ovs <= self.max_overlap_limit]
                        if len(feasible_cov) > 0:
                            pick = int(self.rng.choice(feasible_cov))
                            old_r = active[pos]
                            row[old_r] = False
                            row[pick] = True
                            active[pos] = pick
                            swapped = True
                            break
                    if not swapped:
                        break

        return X_repaired


class TransitNetworkEvaluator:
    """Precomputed vectorized evaluator for deduplicated union coverage, anchors, BRT times, & overlap."""

    def __init__(
        self,
        candidates: list[CandidateRoute],
        anchors: list[MandatoryAnchor],
        n_zones: int,
        od_orig: np.ndarray,
        od_dest: np.ndarray,
        od_trips: np.ndarray,
        access_penalty_min: float = config.ACCESS_PENALTY_MIN,
        transfer_penalty_min: float = config.TRANSFER_PENALTY_MIN,
        uncovered_penalty_min: float = config.UNCOVERED_TRIP_PENALTY_MIN,
    ) -> None:
        self.n_candidates = len(candidates)
        self.anchors = anchors
        self.n_zones = n_zones
        self.od_orig = od_orig
        self.od_dest = od_dest
        self.od_trips = od_trips
        self.total_trips = float(od_trips.sum())
        self.access_penalty_min = access_penalty_min
        self.transfer_penalty_min = transfer_penalty_min
        self.uncovered_penalty_min = uncovered_penalty_min

        self.route_lengths = np.array([c.length_km for c in candidates], dtype=np.float64)
        self.serves_anchor = (
            np.vstack([c.served_anchor_mask for c in candidates])
            if anchors
            else np.zeros((self.n_candidates, 0), dtype=bool)
        )
        self.anchor_min_lines = np.array([a.min_lines for a in anchors], dtype=int)

        # Pairwise overlap matrices (diagonal = 0.0)
        self.edge_overlap_matrix = np.zeros((self.n_candidates, self.n_candidates), dtype=np.float64)
        self.zone_overlap_matrix = np.zeros((self.n_candidates, self.n_candidates), dtype=np.float64)
        for r1 in range(self.n_candidates):
            for r2 in range(r1 + 1, self.n_candidates):
                e_ov = compute_edge_overlap_ratio(
                    candidates[r1].edge_lengths, candidates[r2].edge_lengths
                )
                z_ov = compute_zone_overlap_ratio(
                    candidates[r1].traversed_zone_indices, candidates[r2].traversed_zone_indices
                )
                self.edge_overlap_matrix[r1, r2] = self.edge_overlap_matrix[r2, r1] = e_ov
                self.zone_overlap_matrix[r1, r2] = self.zone_overlap_matrix[r2, r1] = z_ov

        self.combined_overlap_matrix = np.maximum(
            self.edge_overlap_matrix, self.zone_overlap_matrix
        )

        # (M, Z) arrays of zone service & realistic BRT time-from-start
        self.time_from_start = np.vstack([c.zone_time_from_start for c in candidates])
        self.serves_zone = ~np.isnan(self.time_from_start)

        # (M, P) precomputed direct BRT travel times
        n_pairs = len(od_trips)
        self.direct_time = np.full((self.n_candidates, n_pairs), np.inf, dtype=np.float32)
        self.serves_orig = np.zeros((self.n_candidates, n_pairs), dtype=bool)
        self.serves_dest = np.zeros((self.n_candidates, n_pairs), dtype=bool)

        for r in range(self.n_candidates):
            s_o = self.serves_zone[r, od_orig]
            s_d = self.serves_zone[r, od_dest]
            self.serves_orig[r] = s_o
            self.serves_dest[r] = s_d
            both = s_o & s_d
            if np.any(both):
                t_o = self.time_from_start[r, od_orig[both]]
                t_d = self.time_from_start[r, od_dest[both]]
                self.direct_time[r, both] = (
                    np.abs(t_o - t_d) + self.access_penalty_min
                ).astype(np.float32)

        # Precompute representative transfer hubs for each intersecting route pair
        zone_activity = np.zeros(n_zones, dtype=np.float64)
        np.add.at(zone_activity, od_orig, od_trips)
        np.add.at(zone_activity, od_dest, od_trips)

        self.pair_transfer_hubs: dict[tuple[int, int], list[int]] = {}
        for r1 in range(self.n_candidates):
            for r2 in range(r1 + 1, self.n_candidates):
                shared = np.flatnonzero(self.serves_zone[r1] & self.serves_zone[r2])
                if len(shared) == 0:
                    continue
                if len(shared) <= 3:
                    hubs = shared.tolist()
                else:
                    best_hub = int(shared[np.argmax(zone_activity[shared])])
                    order_r1 = shared[np.argsort(self.time_from_start[r1, shared])]
                    hubs = list(dict.fromkeys([best_hub, int(order_r1[0]), int(order_r1[-1])]))
                self.pair_transfer_hubs[(r1, r2)] = hubs

    def evaluate(self, selected_indices: np.ndarray) -> dict[str, Any]:
        """Compute deduplicated union coverage, anchor service, realistic BRT times, & overlap."""
        n_anchors = len(self.anchors)
        if len(selected_indices) == 0:
            return {
                "covered_ratio": 0.0,
                "direct_ratio": 0.0,
                "transfer_ratio": 0.0,
                "covered_trips": 0.0,
                "direct_trips": 0.0,
                "transfer_trips": 0.0,
                "avg_travel_time_all": self.uncovered_penalty_min,
                "avg_travel_time_served": self.uncovered_penalty_min,
                "total_length_km": 0.0,
                "max_edge_overlap": 0.0,
                "max_zone_overlap": 0.0,
                "max_combined_overlap": 0.0,
                "anchor_line_counts": np.zeros(n_anchors, dtype=int),
                "missing_anchors_count": n_anchors,
                "anchor_hub_shortfall": int(self.anchor_min_lines.sum()),
            }

        sel = np.sort(selected_indices)

        # 1. Pairwise overlap metrics
        if len(sel) >= 2:
            max_edge_ov = float(self.edge_overlap_matrix[np.ix_(sel, sel)].max())
            max_zone_ov = float(self.zone_overlap_matrix[np.ix_(sel, sel)].max())
            max_comb_ov = max(max_edge_ov, max_zone_ov)
        else:
            max_edge_ov = max_zone_ov = max_comb_ov = 0.0

        # 2. Mandatory anchor coverage counts
        if n_anchors > 0:
            anchor_counts = self.serves_anchor[sel].sum(axis=0).astype(int)
            missing_any = int((anchor_counts < 1).sum())
            hub_shortfall = int(np.maximum(0, self.anchor_min_lines - anchor_counts).sum())
        else:
            anchor_counts = np.zeros(0, dtype=int)
            missing_any = 0
            hub_shortfall = 0

        # 3. Deduplicated union of direct OD pairs
        direct_best = self.direct_time[sel].min(axis=0)
        best_time = direct_best.copy()
        direct_mask = np.isfinite(direct_best)

        # 4. Deduplicated 1-transfer OD pairs across intersecting route pairs
        n_sel = len(sel)
        for i in range(n_sel):
            r1 = int(sel[i])
            for j in range(i + 1, n_sel):
                r2 = int(sel[j])
                hubs = self.pair_transfer_hubs.get((r1, r2))
                if not hubs:
                    continue

                mask_12 = self.serves_orig[r1] & self.serves_dest[r2]
                if np.any(mask_12):
                    o_t = self.time_from_start[r1, self.od_orig[mask_12]]
                    d_t = self.time_from_start[r2, self.od_dest[mask_12]]
                    cur = best_time[mask_12]
                    for h in hubs:
                        cand_t = (
                            np.abs(o_t - self.time_from_start[r1, h])
                            + np.abs(d_t - self.time_from_start[r2, h])
                            + self.access_penalty_min
                            + self.transfer_penalty_min
                        ).astype(np.float32)
                        cur = np.minimum(cur, cand_t)
                    best_time[mask_12] = cur

                mask_21 = self.serves_orig[r2] & self.serves_dest[r1]
                if np.any(mask_21):
                    o_t = self.time_from_start[r2, self.od_orig[mask_21]]
                    d_t = self.time_from_start[r1, self.od_dest[mask_21]]
                    cur = best_time[mask_21]
                    for h in hubs:
                        cand_t = (
                            np.abs(o_t - self.time_from_start[r2, h])
                            + np.abs(d_t - self.time_from_start[r1, h])
                            + self.access_penalty_min
                            + self.transfer_penalty_min
                        ).astype(np.float32)
                        cur = np.minimum(cur, cand_t)
                    best_time[mask_21] = cur

        covered_mask = np.isfinite(best_time)
        transfer_only_mask = covered_mask & (~direct_mask)

        total_trips = max(self.total_trips, 1e-6)
        covered_trips = float(self.od_trips[covered_mask].sum())
        direct_trips = float(self.od_trips[direct_mask].sum())
        transfer_trips = float(self.od_trips[transfer_only_mask].sum())

        effective_time = np.where(covered_mask, best_time, self.uncovered_penalty_min)
        avg_time_all = float(np.dot(self.od_trips, effective_time) / total_trips)
        avg_time_served = (
            float(np.dot(self.od_trips[covered_mask], best_time[covered_mask]) / covered_trips)
            if covered_trips > 0
            else self.uncovered_penalty_min
        )
        total_len = float(self.route_lengths[sel].sum())

        return {
            "covered_ratio": covered_trips / total_trips,
            "direct_ratio": direct_trips / total_trips,
            "transfer_ratio": transfer_trips / total_trips,
            "covered_trips": covered_trips,
            "direct_trips": direct_trips,
            "transfer_trips": transfer_trips,
            "avg_travel_time_all": avg_time_all,
            "avg_travel_time_served": avg_time_served,
            "total_length_km": total_len,
            "max_edge_overlap": max_edge_ov,
            "max_zone_overlap": max_zone_ov,
            "max_combined_overlap": max_comb_ov,
            "anchor_line_counts": anchor_counts,
            "missing_anchors_count": missing_any,
            "anchor_hub_shortfall": hub_shortfall,
        }


class TransitTrunkOptimizationProblem(ElementwiseProblem):
    """Constrained multi-objective NSGA-II problem selecting K non-overlapping trunk corridors.

    Objectives (all minimized):
        f1: -deduplicated_covered_demand_ratio (+ soft violation penalties)
        f2: demand-weighted avg BRT travel time (+ soft violation penalties)
        f3: total trunk route length in km
    Hard Inequality Constraints (G <= 0):
        g1: max_pairwise_overlap - max_overlap_limit <= 0  (<= 25% shared edges/zones)
        g2: missing_anchors_count <= 0                     (all 3 mandatory anchors served >= 1)
        g3: anchor_hub_shortfall <= 0                      (Bab al-Yemen served >= 2 as hub)
    """

    def __init__(
        self,
        evaluator: TransitNetworkEvaluator,
        max_overlap_limit: float = config.MAX_PAIRWISE_OVERLAP,
    ) -> None:
        super().__init__(
            n_var=evaluator.n_candidates,
            n_obj=3,
            n_ieq_constr=3,
            xl=0,
            xu=1,
            vtype=bool,
        )
        self.evaluator = evaluator
        self.max_overlap_limit = max_overlap_limit

    def _evaluate(self, x: np.ndarray, out: dict[str, Any], *args: Any, **kwargs: Any) -> None:
        selected = np.flatnonzero(x.astype(bool))
        metrics = self.evaluator.evaluate(selected)
        excess_ov = max(0.0, metrics["max_combined_overlap"] - self.max_overlap_limit)
        miss = float(metrics["missing_anchors_count"])
        hub_short = float(metrics["anchor_hub_shortfall"])

        out["F"] = [
            -metrics["covered_ratio"] + 2.0 * excess_ov + 1.0 * miss + 0.25 * hub_short,
            metrics["avg_travel_time_all"] + 50.0 * excess_ov + 30.0 * miss + 10.0 * hub_short,
            metrics["total_length_km"],
        ]
        out["G"] = [
            metrics["max_combined_overlap"] - self.max_overlap_limit,
            miss,
            hub_short,
        ]


def select_knee_solution(
    F: np.ndarray,
    X: np.ndarray,
    G: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Select the balanced Pareto knee point prioritizing full feasibility across all 3 constraints."""
    F = np.atleast_2d(F)
    X = np.atleast_2d(X)

    if G is not None:
        G_arr = np.atleast_2d(G)
        all_feasible = np.all(G_arr <= 1e-9, axis=1)
        if np.any(all_feasible):
            F = F[all_feasible]
            X = X[all_feasible]
        else:
            # Fallback hierarchy: satisfy overlap + all-anchors-covered (g1 & g2) first
            core_feasible = (G_arr[:, 0] <= 1e-9) & (G_arr[:, 1] <= 1e-9)
            if np.any(core_feasible):
                F = F[core_feasible]
                X = X[core_feasible]
            else:
                cv = np.maximum(0.0, G_arr).sum(axis=1)
                best_idx = int(np.argmin(cv))
                return F[best_idx], X[best_idx], 0

    feasible_count = len(F)
    if feasible_count == 1:
        return F[0], X[0], 1

    f_min = F.min(axis=0)
    f_max = F.max(axis=0)
    span = np.where((f_max - f_min) > 1e-9, f_max - f_min, 1.0)
    F_norm = (F - f_min) / span

    weights = np.array([0.48, 0.37, 0.15], dtype=np.float64)
    distances = np.sqrt(((F_norm**2) * weights).sum(axis=1))
    best_idx = int(np.argmin(distances))
    return F[best_idx], X[best_idx], feasible_count


def run_nsga2_optimization(
    evaluator: TransitNetworkEvaluator,
    num_routes: int,
    max_overlap_limit: float = config.MAX_PAIRWISE_OVERLAP,
    pop_size: int = config.NSGA2_POP_SIZE,
    n_gen: int = config.NSGA2_N_GEN,
    seed: int = config.NSGA2_SEED,
) -> tuple[np.ndarray, int]:
    """Run constrained NSGA-II to select `num_routes` distinct, anchor-serving trunk corridors."""
    k = min(num_routes, evaluator.n_candidates)
    if k == evaluator.n_candidates:
        return np.arange(k, dtype=int), 1

    problem = TransitTrunkOptimizationProblem(
        evaluator=evaluator,
        max_overlap_limit=max_overlap_limit,
    )
    algorithm = NSGA2(
        pop_size=pop_size,
        sampling=BinaryRandomSampling(),
        crossover=TwoPointCrossover(),
        mutation=BitflipMutation(),
        repair=AnchorOverlapCardinalityRepair(
            k=k,
            overlap_matrix=evaluator.combined_overlap_matrix,
            serves_anchor=evaluator.serves_anchor,
            anchor_min_lines=evaluator.anchor_min_lines,
            max_overlap_limit=max_overlap_limit,
            seed=seed,
        ),
        eliminate_duplicates=True,
    )

    print(
        f"[NSGA-II] Optimizing {k} non-overlapping (<= {max_overlap_limit*100:.0f}%) trunk lines "
        f"with mandatory anchor constraints from {evaluator.n_candidates} candidates "
        f"(pop={pop_size}, gen={n_gen})..."
    )
    res = minimize(
        problem,
        algorithm,
        ("n_gen", n_gen),
        seed=seed,
        verbose=False,
    )

    if res.F is not None and len(np.atleast_2d(res.F)) > 0:
        F = np.atleast_2d(res.F)
        X = np.atleast_2d(res.X)
        G = np.atleast_2d(res.G) if res.G is not None else None
    else:
        F = res.pop.get("F")
        X = res.pop.get("X")
        G = res.pop.get("G")

    _, best_x, feasible_count = select_knee_solution(F, X, G)
    winning_indices = np.flatnonzero(best_x.astype(bool))
    return winning_indices, feasible_count


def build_routes_geodataframe(
    selected_candidates: list[CandidateRoute],
    anchors: list[MandatoryAnchor],
) -> tuple[gpd.GeoDataFrame, list[CandidateRoute], dict[str, list[str]]]:
    """Package winning trunk corridors into a clean WGS84 GeoDataFrame + anchor-to-lines map."""
    ordered = sorted(selected_candidates, key=lambda c: c.direct_daily_trips, reverse=True)
    records: list[dict[str, Any]] = []
    geoms: list[LineString] = []
    anchor_to_lines: dict[str, list[str]] = {a.anchor_id: [] for a in anchors}

    for idx, cand in enumerate(ordered, start=1):
        rid = f"BRT-{idx}"
        color = ROUTE_PALETTE[(idx - 1) % len(ROUTE_PALETTE)]
        served_anchor_names: list[str] = []
        for a_i, anchor in enumerate(anchors):
            if cand.served_anchor_mask[a_i]:
                anchor_to_lines[anchor.anchor_id].append(rid)
                served_anchor_names.append(anchor.short_name)

        records.append(
            {
                "route_id": rid,
                "route_name": f"{cand.origin_label} ↔ {cand.dest_label}",
                "origin_label": cand.origin_label,
                "dest_label": cand.dest_label,
                "origin_zone": cand.origin_zone,
                "dest_zone": cand.dest_zone,
                "length_km": round(cand.length_km, 2),
                "est_run_time_min": round(cand.run_time_min, 1),
                "commercial_speed_kph": round(cand.commercial_speed_kph, 1),
                "direct_daily_trips": round(cand.direct_daily_trips, 1),
                "served_zones_count": int(len(cand.served_zone_indices)),
                "stops_traversed": int(len(cand.traversed_zone_indices)),
                "anchors_served": ", ".join(served_anchor_names) if served_anchor_names else "None",
                "corridor_streets": cand.corridor_streets,
                "color": color,
            }
        )
        geoms.append(cand.geometry_wgs84)

    return gpd.GeoDataFrame(records, geometry=geoms, crs=config.CRS_WGS84), ordered, anchor_to_lines


def create_proposed_routes_map(
    zones_gdf: gpd.GeoDataFrame,
    od_df: pd.DataFrame,
    routes_gdf: gpd.GeoDataFrame,
    ordered_candidates: list[CandidateRoute],
    anchors: list[MandatoryAnchor],
    anchor_to_lines: dict[str, list[str]],
    metrics: dict[str, Any],
) -> folium.Map:
    """Create an interactive dark-mode Folium map of proposed trunk routes, anchors, & transfer hubs."""
    zones = zones_gdf.to_crs(config.CRS_WGS84).copy()
    if "centroid_lat" not in zones.columns or "centroid_lon" not in zones.columns:
        centroids = zones.to_crs(config.CRS_METRIC).geometry.centroid.to_crs(config.CRS_WGS84)
        zones["centroid_lon"] = centroids.x
        zones["centroid_lat"] = centroids.y

    center_lat = float(zones["centroid_lat"].mean())
    center_lon = float(zones["centroid_lon"].mean())

    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=12,
        tiles=None,
        control_scale=True,
    )
    # Optional secondary dark basemap
    folium.TileLayer(
        tiles="https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
        attr="&copy; OpenStreetMap contributors &copy; CARTO",
        name="Dark Matter (CARTO)",
        subdomains="abcd",
        max_zoom=20,
        show=False,
    ).add_to(m)
    # Default active basemap: OpenStreetMap (Light)
    folium.TileLayer(
        tiles="https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        attr="&copy; <a href='https://www.openstreetmap.org/copyright'>OpenStreetMap</a> contributors",
        name="OpenStreetMap (Light)",
        max_zoom=19,
        show=True,
    ).add_to(m)

    # 1. Population Density Backdrop
    density_vals = zones["pop_density_km2"].fillna(0.0).astype(float)
    vmax_density = max(float(np.percentile(density_vals, 95)) if len(density_vals) else 1000.0, 1.0)
    vmin_density = min(float(density_vals.min()) if len(density_vals) else 0.0, vmax_density - 1e-3)
    density_cmap = cm.LinearColormap(
        colors=["#fef3c7", "#fdba74", "#f97316", "#dc2626", "#7f1d1d"],
        vmin=vmin_density,
        vmax=vmax_density,
        caption="Population Density (residents / km²)",
    )
    density_cmap.add_to(m)

    pop_layer = folium.FeatureGroup(name="Population Density Backdrop", show=True)
    folium.GeoJson(
        zones[["zone_id", "top_poi", "population", "pop_density_km2", "geometry"]],
        style_function=lambda feat: {
            "fillColor": density_cmap(
                min(max(float(feat["properties"]["pop_density_km2"]), vmin_density), vmax_density)
            ),
            "color": "#64748b",
            "weight": 0.4,
            "fillOpacity": 0.34,
        },
        tooltip=folium.GeoJsonTooltip(
            fields=["zone_id", "top_poi", "population"],
            aliases=["Zone:", "Top Hub:", "Population:"],
        ),
    ).add_to(pop_layer)
    pop_layer.add_to(m)

    # 2. Top 30 OD Desire Lines Backdrop (off by default)
    od_layer = folium.FeatureGroup(name="Top 30 OD Desire Lines (Reference)", show=False)
    for _, row in od_df.nlargest(30, "daily_trips").iterrows():
        folium.PolyLine(
            locations=[
                (float(row["origin_lat"]), float(row["origin_lon"])),
                (float(row["dest_lat"]), float(row["dest_lon"])),
            ],
            color="#94a3b8",
            weight=1.5,
            opacity=0.45,
            dash_array="5, 6",
            tooltip=f"{row['origin_id']} → {row['dest_id']}: {float(row['daily_trips']):,.0f} trips/day",
        ).add_to(od_layer)
    od_layer.add_to(m)

    # 3. Proposed Trunk BRT/Bus Corridors
    routes_layer = folium.FeatureGroup(name="Proposed Trunk BRT Corridors", show=True)
    for _, r in routes_gdf.iterrows():
        coords_latlon = [(lat, lon) for lon, lat in r.geometry.coords]
        color = str(r["color"])
        r_name = html.escape(str(r["route_name"]))
        streets = html.escape(str(r["corridor_streets"]))
        anchors_txt = html.escape(str(r["anchors_served"]))

        popup_html = (
            f"<div style='font-family:sans-serif;min-width:255px;'>"
            f"<div style='font-weight:700;color:{color};font-size:14px;'>"
            f"{r['route_id']}: {r_name}</div>"
            f"<hr style='margin:4px 0;border-color:#cbd5e1;'>"
            f"<b>Corridor Length:</b> {r['length_km']:.2f} km<br>"
            f"<b>Realistic BRT Run Time:</b> {r['est_run_time_min']:.1f} min "
            f"({r['commercial_speed_kph']:.1f} km/h avg)<br>"
            f"<b>Individual Catchment Demand:</b> {r['direct_daily_trips']:,.0f} trips/day<br>"
            f"<b>Zones Served (Catchment / Stops):</b> {int(r['served_zones_count'])} / {int(r['stops_traversed'])}<br>"
            f"<b>Civic Anchors Served:</b> {anchors_txt}<br>"
            f"<b>Key Arterials:</b> {streets}"
            f"</div>"
        )
        folium.PolyLine(
            locations=coords_latlon,
            color="#0f172a",
            weight=8.5,
            opacity=0.75,
        ).add_to(routes_layer)
        folium.PolyLine(
            locations=coords_latlon,
            color=color,
            weight=5.0,
            opacity=0.95,
            tooltip=(
                f"{r['route_id']}: {r['route_name']} ({r['length_km']:.1f} km | "
                f"{r['est_run_time_min']:.1f} min)"
            ),
            popup=folium.Popup(popup_html, max_width=360),
        ).add_to(routes_layer)

        for endpoint_name, pt in ((r["origin_label"], coords_latlon[0]), (r["dest_label"], coords_latlon[-1])):
            folium.CircleMarker(
                location=pt,
                radius=5.5,
                color="#ffffff",
                weight=1.5,
                fill=True,
                fill_color=color,
                fill_opacity=1.0,
                tooltip=f"{r['route_id']} Terminus: {endpoint_name}",
            ).add_to(routes_layer)

    routes_layer.add_to(m)

    # 4. Transfer Hubs (zones served by >= 2 trunk corridors)
    zone_to_routes: dict[int, list[str]] = {}
    for idx, cand in enumerate(ordered_candidates, start=1):
        rid = f"BRT-{idx}"
        for z_idx in cand.served_zone_indices:
            zone_to_routes.setdefault(int(z_idx), []).append(rid)

    transfer_layer = folium.FeatureGroup(name="Multi-Line Transfer Hubs", show=True)
    transfer_hub_items = [
        (z_idx, rids) for z_idx, rids in zone_to_routes.items() if len(rids) >= 2
    ]
    transfer_hub_items.sort(
        key=lambda item: (len(item[1]), float(zones.iloc[item[0]]["poi_weight"])),
        reverse=True,
    )
    for z_idx, rids in transfer_hub_items[:25]:
        z_row = zones.iloc[z_idx]
        hub_name = html.escape(str(z_row["top_poi"]))
        lines_str = ", ".join(rids)
        popup_html = (
            f"<div style='font-family:sans-serif;min-width:210px;'>"
            f"<b>Transfer Hub: {hub_name}</b><br>"
            f"<b>Zone:</b> {z_row['zone_id']}<br>"
            f"<b>Connecting Lines ({len(rids)}):</b> {lines_str}<br>"
            f"<b>POI Weight:</b> {float(z_row['poi_weight']):,.1f}"
            f"</div>"
        )
        folium.CircleMarker(
            location=[float(z_row["centroid_lat"]), float(z_row["centroid_lon"])],
            radius=5.0 + 1.5 * min(len(rids), 5),
            color="#f8fafc",
            weight=2.0,
            fill=True,
            fill_color="#0f172a",
            fill_opacity=0.9,
            tooltip=f"Transfer Hub: {z_row['top_poi']} ({lines_str})",
            popup=folium.Popup(popup_html, max_width=280),
        ).add_to(transfer_layer)

    transfer_layer.add_to(m)

    # 5. Mandatory Civic Anchors (distinct gold star markers + permanent labels)
    anchors_layer = folium.FeatureGroup(name="Mandatory Civic Anchors", show=True)
    for anchor in anchors:
        serving_lines = anchor_to_lines.get(anchor.anchor_id, [])
        lines_badge = ", ".join(serving_lines) if serving_lines else "Unserved"
        a_name_esc = html.escape(anchor.name)
        a_short_esc = html.escape(anchor.short_name)

        star_svg = (
            "<div style='display:flex;align-items:center;justify-content:center;"
            "width:30px;height:30px;border-radius:50%;background:rgba(15,23,42,0.92);"
            "border:2px solid #facc15;box-shadow:0 0 12px rgba(250,204,21,0.85);'>"
            "<svg width='18' height='18' viewBox='0 0 24 24' fill='#facc15' "
            "stroke='#0f172a' stroke-width='1.2'>"
            "<polygon points='12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 "
            "12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2'/>"
            "</svg></div>"
        )
        popup_html = (
            f"<div style='font-family:sans-serif;min-width:230px;'>"
            f"<div style='font-weight:700;color:#d97706;font-size:13px;'>★ {a_name_esc}</div>"
            f"<hr style='margin:4px 0;border-color:#cbd5e1;'>"
            f"<b>Zone:</b> {anchor.zone_id}<br>"
            f"<b>Anchor Weight:</b> {anchor.weight:.1f}<br>"
            f"<b>Served by BRT Lines ({len(serving_lines)}):</b> <b>{html.escape(lines_badge)}</b>"
            f"</div>"
        )
        permanent_label_html = (
            f"<span style='font-weight:700;color:#fef08a;'>★ {a_short_esc}</span> "
            f"<span style='color:#cbd5e1;'>({html.escape(lines_badge)})</span>"
        )
        folium.Marker(
            location=[anchor.lat, anchor.lon],
            icon=folium.DivIcon(
                html=star_svg,
                icon_size=(30, 30),
                icon_anchor=(15, 15),
            ),
            popup=folium.Popup(popup_html, max_width=320),
            tooltip=folium.Tooltip(
                permanent_label_html,
                permanent=True,
                direction="right",
                offset=(16, 0),
                style=(
                    "background-color: rgba(15, 23, 42, 0.92); color: #f8fafc; "
                    "border: 1px solid #facc15; border-radius: 5px; padding: 3px 7px; "
                    "font-family: -apple-system, BlinkMacSystemFont, sans-serif; "
                    "font-size: 11px; box-shadow: 0 2px 8px rgba(0,0,0,0.6);"
                ),
            ),
        ).add_to(anchors_layer)

    anchors_layer.add_to(m)

    # 6. Summary Overlay Card + Legend
    legend_rows = "".join(
        f"<div style='display:flex;align-items:center;margin-top:4px;'>"
        f"<span style='display:inline-block;width:14px;height:4px;background:{r['color']};"
        f"margin-right:7px;border-radius:2px;flex-shrink:0;'></span>"
        f"<span><b>{r['route_id']}</b> ({r['length_km']:.1f} km, {r['est_run_time_min']:.0f}m) "
        f"— {html.escape(str(r['route_name'])[:36])}</span>"
        f"</div>"
        for _, r in routes_gdf.iterrows()
    )
    anchor_summary_rows = "".join(
        f"<div>★ <b>{html.escape(a.short_name)}</b>: "
        f"{html.escape(', '.join(anchor_to_lines.get(a.anchor_id, [])) or 'None')}</div>"
        for a in anchors
    )
    summary_html = f"""
    <div style="
        position: fixed;
        top: 14px;
        left: 54px;
        z-index: 9999;
        background: rgba(15, 23, 42, 0.92);
        color: #f8fafc;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 10px 14px;
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.5);
        max-width: 440px;
        font-size: 11px;
    ">
      <div style="font-size: 14px; font-weight: 700;">
        Sana'a Tier-1 Trunk BRT Network (NSGA-II)
      </div>
      <div style="color: #cbd5e1; margin-top: 4px; line-height: 1.5;">
        Deduplicated Demand: <b style="color:#34d399;">{metrics['covered_trips']:,.0f}/day ({metrics['covered_ratio']*100:.1f}%)</b><br>
        Direct Union: <b>{metrics['direct_ratio']*100:.1f}%</b> &nbsp;|&nbsp;
        1-Transfer Union: <b>{metrics['transfer_ratio']*100:.1f}%</b><br>
        Total Length: <b>{metrics['total_length_km']:.1f} km</b> &nbsp;|&nbsp;
        Max Edge Overlap: <b>{metrics['max_edge_overlap']*100:.1f}%</b> &nbsp;|&nbsp;
        Avg Time: <b>{metrics['avg_travel_time_served']:.1f} min</b>
      </div>
      <div style="margin-top: 7px; border-top: 1px solid #334155; padding-top: 6px;">
        {legend_rows}
      </div>
      <div style="margin-top: 7px; border-top: 1px solid #334155; padding-top: 6px; color: #fef08a;">
        {anchor_summary_rows}
      </div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(summary_html))
    folium.LayerControl(collapsed=False).add_to(m)

    minx, miny, maxx, maxy = zones.total_bounds
    m.fit_bounds([[miny, minx], [maxy, maxx]])
    return m


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 3: Optimize Sana'a cross-city trunk BRT corridors using NSGA-II (pymoo)."
    )
    parser.add_argument(
        "--zones",
        type=Path,
        default=config.ZONES_OUTPUT_PATH,
        help="Path to sanaa_zones.geojson",
    )
    parser.add_argument(
        "--od-matrix",
        type=Path,
        default=config.OD_MATRIX_OUTPUT_PATH,
        help="Path to sanaa_od_matrix.csv",
    )
    parser.add_argument(
        "--anchors",
        type=Path,
        default=config.MANDATORY_ANCHORS_OUTPUT_PATH,
        help="Path to mandatory_anchors.json (default: outputs/mandatory_anchors.json)",
    )
    parser.add_argument(
        "--anchors-cache",
        type=Path,
        default=config.CIVIC_ANCHORS_CACHE_PATH,
        help="Fallback path to cached civic_anchors.geojson (default: data/civic_anchors.geojson)",
    )
    parser.add_argument(
        "--graph",
        type=Path,
        default=config.ROAD_GRAPH_CACHE_PATH,
        help="Path to cached OSM road graph (data/sanaa_drive.graphml)",
    )
    parser.add_argument(
        "--places-cache",
        type=Path,
        default=config.OSM_PLACES_CACHE_PATH,
        help="Path to cached OSM place labels (data/sanaa_places.geojson)",
    )
    parser.add_argument(
        "--boundary",
        type=Path,
        default=config.BOUNDARY_CACHE_PATH,
        help="Path to cached Sana'a boundary (data/sanaa_boundary.geojson)",
    )
    parser.add_argument(
        "--output-geojson",
        type=Path,
        default=config.PROPOSED_ROUTES_OUTPUT_PATH,
        help="Output GeoJSON for optimized trunk routes",
    )
    parser.add_argument(
        "--output-map",
        type=Path,
        default=config.PROPOSED_ROUTES_MAP_OUTPUT_PATH,
        help="Output interactive Folium HTML map",
    )
    parser.add_argument(
        "--num-routes",
        type=int,
        default=config.NUM_TRUNK_LINES,
        help=f"Number of trunk corridors to select (5-8 recommended, default: {config.NUM_TRUNK_LINES})",
    )
    parser.add_argument(
        "--min-length-km",
        type=float,
        default=config.MIN_CORRIDOR_LENGTH_KM,
        help=f"Minimum candidate trunk length in km (default: {config.MIN_CORRIDOR_LENGTH_KM})",
    )
    parser.add_argument(
        "--max-length-km",
        type=float,
        default=config.MAX_CORRIDOR_LENGTH_KM,
        help=f"Maximum candidate trunk length in km (default: {config.MAX_CORRIDOR_LENGTH_KM})",
    )
    parser.add_argument(
        "--max-overlap",
        type=float,
        default=config.MAX_PAIRWISE_OVERLAP,
        help=f"Maximum allowed pairwise edge/zone overlap fraction (default: {config.MAX_PAIRWISE_OVERLAP})",
    )
    parser.add_argument(
        "--brt-speed-cap",
        type=float,
        default=config.BRT_MAX_SPEED_KPH,
        help=f"Maximum BRT running speed cap in km/h (default: {config.BRT_MAX_SPEED_KPH})",
    )
    parser.add_argument(
        "--dwell-sec",
        type=float,
        default=config.BRT_DWELL_SEC_PER_STOP,
        help=f"Dwell penalty in seconds per traversed zone/stop (default: {config.BRT_DWELL_SEC_PER_STOP})",
    )
    parser.add_argument(
        "--pop-size",
        type=int,
        default=config.NSGA2_POP_SIZE,
        help=f"NSGA-II population size (default: {config.NSGA2_POP_SIZE})",
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=config.NSGA2_N_GEN,
        help=f"NSGA-II number of generations (default: {config.NSGA2_N_GEN})",
    )
    parser.add_argument(
        "--catchment-m",
        type=float,
        default=config.CORRIDOR_CATCHMENT_M,
        help=f"Trunk corridor catchment radius in meters (default: {config.CORRIDOR_CATCHMENT_M})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.NSGA2_SEED,
        help=f"Random seed for reproducibility (default: {config.NSGA2_SEED})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    missing = [p for p in (args.zones, args.od_matrix, args.graph) if not p.exists()]
    if missing:
        print("Error: Required input files for Stage 3 are missing:")
        for p in missing:
            print(f"  - {p}")
        print("Run `python src/01_build_od_matrix.py` first.")
        return 1

    if args.num_routes < 1:
        print("Error: --num-routes must be at least 1.")
        return 1

    zones_wgs84 = gpd.read_file(args.zones)
    if zones_wgs84.crs is None:
        zones_wgs84 = zones_wgs84.set_crs(config.CRS_WGS84)
    zones_metric = zones_wgs84.to_crs(config.CRS_METRIC).reset_index(drop=True)

    od_df = pd.read_csv(args.od_matrix)
    if od_df.empty:
        print("Error: OD matrix CSV is empty; cannot optimize routes.")
        return 1

    zone_to_idx = {str(zid): idx for idx, zid in enumerate(zones_metric["zone_id"])}
    valid_od = od_df[
        od_df["origin_id"].astype(str).isin(zone_to_idx)
        & od_df["dest_id"].astype(str).isin(zone_to_idx)
    ].copy()
    od_orig = valid_od["origin_id"].astype(str).map(zone_to_idx).to_numpy(dtype=np.int32)
    od_dest = valid_od["dest_id"].astype(str).map(zone_to_idx).to_numpy(dtype=np.int32)
    od_trips = valid_od["daily_trips"].to_numpy(dtype=np.float64)

    # 1. Load mandatory civic anchors & OSM geographic place labels
    anchors = load_mandatory_anchors(args.anchors, args.anchors_cache, zones_metric, zone_to_idx)
    places_metric = load_or_fetch_osm_places(
        boundary_path=args.boundary,
        places_cache_path=args.places_cache,
        zones_wgs84=zones_wgs84,
    )

    # 2. Load cached OSM graph & extract major arterial network with BRT speed cap
    print(f"[Cache] Loading road graph from {args.graph}")
    G_full = ox.load_graphml(args.graph)
    G_major = extract_major_road_graph(G_full, brt_max_speed_kph=args.brt_speed_cap)

    # 3. Generate deduplicated cross-city candidate trunk corridors (8-15 km) with clean termini
    candidates = generate_candidate_corridors(
        G_major=G_major,
        zones_metric=zones_metric,
        od_orig=od_orig,
        od_dest=od_dest,
        od_trips=od_trips,
        anchors=anchors,
        places_metric=places_metric,
        min_length_km=args.min_length_km,
        max_length_km=args.max_length_km,
        catchment_m=args.catchment_m,
        dwell_sec_per_stop=args.dwell_sec,
    )

    # 4. Run constrained NSGA-II multi-objective optimization
    evaluator = TransitNetworkEvaluator(
        candidates=candidates,
        anchors=anchors,
        n_zones=len(zones_metric),
        od_orig=od_orig,
        od_dest=od_dest,
        od_trips=od_trips,
    )
    winning_indices, feasible_pareto_size = run_nsga2_optimization(
        evaluator=evaluator,
        num_routes=args.num_routes,
        max_overlap_limit=args.max_overlap,
        pop_size=args.pop_size,
        n_gen=args.generations,
        seed=args.seed,
    )
    winning_metrics = evaluator.evaluate(winning_indices)
    selected_candidates = [candidates[int(i)] for i in winning_indices]

    # 5. Export GeoJSON & interactive Folium map
    routes_gdf, ordered_candidates, anchor_to_lines = build_routes_geodataframe(
        selected_candidates=selected_candidates,
        anchors=anchors,
    )
    args.output_geojson.parent.mkdir(parents=True, exist_ok=True)
    args.output_map.parent.mkdir(parents=True, exist_ok=True)

    routes_gdf.to_file(args.output_geojson, driver="GeoJSON")
    routes_map = create_proposed_routes_map(
        zones_gdf=zones_wgs84,
        od_df=valid_od,
        routes_gdf=routes_gdf,
        ordered_candidates=ordered_candidates,
        anchors=anchors,
        anchor_to_lines=anchor_to_lines,
        metrics=winning_metrics,
    )
    routes_map.save(str(args.output_map))

    # 6. Print summary metrics
    total_daily_trips = float(od_trips.sum())
    citywide_modeled_trips = (
        float(zones_wgs84["productions"].sum())
        if "productions" in zones_wgs84.columns
        else total_daily_trips
    )

    print("\n" + "=" * 96)
    print("STAGE 3 SUMMARY: NSGA-II OPTIMIZED TIER-1 TRUNK BRT NETWORK")
    print("=" * 96)
    print(f"Candidate corridors pool        : {len(candidates)} ({args.min_length_km:.1f}-{args.max_length_km:.1f} km)")
    print(f"Feasible Pareto front size      : {feasible_pareto_size}")
    print(f"Selected trunk corridors        : {len(routes_gdf)}")
    print(f"Total network length            : {winning_metrics['total_length_km']:.2f} km")
    print(f"Avg served BRT travel time      : {winning_metrics['avg_travel_time_served']:.1f} min")
    print(f"Max pairwise edge overlap       : {winning_metrics['max_edge_overlap'] * 100:.1f}%")
    print(f"Max pairwise zone overlap       : {winning_metrics['max_zone_overlap'] * 100:.1f}%")
    print(
        f"Deduplicated direct trips       : {winning_metrics['direct_trips']:,.0f} "
        f"({winning_metrics['direct_ratio'] * 100:.1f}% of OD matrix)"
    )
    print(
        f"Deduplicated 1-transfer trips   : {winning_metrics['transfer_trips']:,.0f} "
        f"({winning_metrics['transfer_ratio'] * 100:.1f}% of OD matrix)"
    )
    print(
        f"Total deduplicated daily trips  : {winning_metrics['covered_trips']:,.0f} / "
        f"{total_daily_trips:,.0f} ({winning_metrics['covered_ratio'] * 100:.1f}% of OD matrix, "
        f"{100.0 * winning_metrics['covered_trips'] / max(citywide_modeled_trips, 1.0):.1f}% of citywide modeled demand)"
    )
    print(f"Saved routes GeoJSON            : {args.output_geojson}")
    print(f"Saved interactive map           : {args.output_map}")

    print("\nMandatory Civic Anchor Service Verification:")
    for anchor in anchors:
        lines = anchor_to_lines.get(anchor.anchor_id, [])
        status = "PASS" if len(lines) >= anchor.min_lines else ("PARTIAL" if len(lines) >= 1 else "MISS")
        lines_str = ", ".join(lines) if lines else "None"
        print(
            f"  [{status}] {anchor.name:<40} ({anchor.zone_id}) -> {lines_str} "
            f"({len(lines)} line(s), target >= {anchor.min_lines})"
        )

    print("\nProposed Trunk Corridors:")
    print(
        f"{'Line':<7} {'Length':>8} {'RunTime':>9} {'Zones':>6} {'Indiv. Trips':>14}  {'Termini'}"
    )
    print("-" * 96)
    for _, r in routes_gdf.iterrows():
        print(
            f"{r['route_id']:<7} {r['length_km']:>6.2f}km {r['est_run_time_min']:>7.1f}m "
            f"{int(r['served_zones_count']):>6} {r['direct_daily_trips']:>14,.0f}  {str(r['route_name'])}"
        )
    print("=" * 96 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
