#!/usr/bin/env python3
"""Stage 4: Data-driven BRT station placement, 500 m walk-catchment analysis, and masterplan map.

Inputs:
    - outputs/proposed_routes.geojson
    - outputs/sanaa_zones.geojson
    - outputs/sanaa_od_matrix.csv
    - outputs/mandatory_anchors.json
    - data/sanaa_drive.graphml
    - data/sanaa_places.geojson
    - data/yem_ppp_2020_UNadj.tif
Outputs:
    - outputs/proposed_stations.geojson
    - outputs/station_catchment_500m.geojson
    - outputs/proposed_routes_map.html (updated with BRT Stations & 500 m Walk Catchment layers)
    - outputs/sanaa_brt_masterplan.html (masterplan alias copy)
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import sys
from dataclasses import dataclass, field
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
import rasterio
from rasterstats import zonal_stats
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiLineString, MultiPoint, Point
from shapely.ops import nearest_points

from src import config

STATION_TYPE_PRIORITY = {
    "civic_anchor": 4,
    "transfer_hub": 3,
    "terminus": 2,
    "standard": 1,
}


@dataclass
class PhysicalStation:
    """Represents a unique physical BRT station serving one or more lines."""

    point_metric: Point
    station_type: str  # civic_anchor | transfer_hub | terminus | standard
    serving_lines: set[str] = field(default_factory=set)
    fixed_name: str = ""  # Set for mandatory civic anchors
    anchor_id: str = ""
    node_id: int | None = None
    station_name: str = ""
    corridor_street: str = ""
    nearest_place: str = ""


def _clean_text(val: Any) -> str:
    """Normalize OSM name strings by removing tatweels, backticks, and extra whitespace."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    text = str(val).strip()
    if text.lower() in {"nan", "none", ""}:
        return ""
    text = text.replace("\u0640", "").replace("`", "'").lstrip("'")
    return re.sub(r"\s+", " ", text).strip()


def _normalize_highway_values(hw_val: Any) -> set[str]:
    if hw_val is None:
        return set()
    if isinstance(hw_val, (list, tuple, set)):
        return {str(v).strip().lower() for v in hw_val if v is not None}
    text = str(hw_val).strip()
    if text.startswith("[") and text.endswith("]"):
        cleaned = text.strip("[]").replace("'", "").replace('"', "")
        return {part.strip().lower() for part in cleaned.split(",") if part.strip()}
    return {text.lower()} if text else set()


def _extract_street_names(name_val: Any) -> list[str]:
    if name_val is None:
        return []
    if isinstance(name_val, (list, tuple)):
        return [s for s in (_clean_text(v) for v in name_val) if s]
    text = str(name_val).strip()
    if text.lower() in {"nan", "none", ""}:
        return []
    if text.startswith("[") and text.endswith("]"):
        cleaned = text.strip("[]").replace("'", "").replace('"', "")
        return [s for s in (_clean_text(p) for p in cleaned.split(",")) if s]
    cleaned = _clean_text(text)
    return [cleaned] if cleaned else []


def build_scored_road_nodes(
    G: nx.MultiDiGraph,
    zones_metric: gpd.GeoDataFrame,
) -> tuple[gpd.GeoDataFrame, cKDTree]:
    """Project OSM road nodes to EPSG:32638 and score them by junction rank + local demand."""
    print("[Network] Projecting OSM road graph and scoring candidate station nodes...")
    G_proj = ox.project_graph(G, to_crs=config.CRS_METRIC)
    G_undir = G_proj.to_undirected()

    node_records: list[dict[str, Any]] = []
    node_geoms: list[Point] = []

    for node_id, ndata in G_undir.nodes(data=True):
        x = float(ndata["x"])
        y = float(ndata["y"])
        deg = int(G_undir.degree(node_id))

        major_edges = 0
        tertiary_edges = 0
        major_street_names: list[str] = []
        all_street_names: list[str] = []

        for _, _, edata in G_undir.edges(node_id, data=True):
            hw = _normalize_highway_values(edata.get("highway"))
            names = _extract_street_names(edata.get("name"))
            is_major = bool(hw & config.MAJOR_HIGHWAY_TYPES)
            is_tert = bool(hw & {"tertiary", "tertiary_link"})
            if is_major:
                major_edges += 1
            elif is_tert:
                tertiary_edges += 1
            for nm in names:
                if nm not in all_street_names:
                    all_street_names.append(nm)
                if is_major and nm not in major_street_names:
                    major_street_names.append(nm)

        # Prioritize major arterial intersections (trunk/primary/secondary junctions)
        if major_edges >= 3 or len(major_street_names) >= 2:
            junction_score = 55.0 + 4.0 * min(major_edges, 5)
        elif major_edges >= 1 and (tertiary_edges >= 1 or deg >= 3):
            junction_score = 32.0 + 2.0 * min(deg, 5)
        elif deg >= 3:
            junction_score = 14.0
        else:
            junction_score = 0.0

        node_records.append(
            {
                "node_id": int(node_id),
                "x": x,
                "y": y,
                "degree": deg,
                "major_edges": major_edges,
                "junction_score": junction_score,
                "major_streets": major_street_names,
                "all_streets": all_street_names,
            }
        )
        node_geoms.append(Point(x, y))

    nodes_gdf = gpd.GeoDataFrame(node_records, geometry=node_geoms, crs=config.CRS_METRIC)

    # Spatial join with TAZ zones to incorporate local population density & POI attraction
    z_sub = zones_metric[["zone_id", "pop_density_km2", "poi_weight", "geometry"]].copy()
    max_dens = max(float(z_sub["pop_density_km2"].max()), 1.0)
    max_poi = max(float(z_sub["poi_weight"].max()), 1.0)
    z_sub["norm_dens"] = z_sub["pop_density_km2"].fillna(0.0) / max_dens
    z_sub["norm_poi"] = z_sub["poi_weight"].fillna(0.0) / max_poi

    joined = gpd.sjoin(
        nodes_gdf[["node_id", "geometry"]],
        z_sub[["norm_dens", "norm_poi", "geometry"]],
        how="left",
        predicate="within",
    )
    joined = joined.drop_duplicates(subset=["node_id"]).set_index("node_id")

    nodes_gdf["norm_dens"] = nodes_gdf["node_id"].map(joined["norm_dens"]).fillna(0.0)
    nodes_gdf["norm_poi"] = nodes_gdf["node_id"].map(joined["norm_poi"]).fillna(0.0)
    nodes_gdf["node_score"] = (
        nodes_gdf["junction_score"]
        + 30.0 * nodes_gdf["norm_dens"]
        + 20.0 * nodes_gdf["norm_poi"]
    )

    coords = np.column_stack([nodes_gdf["x"].to_numpy(), nodes_gdf["y"].to_numpy()])
    kdtree = cKDTree(coords)
    print(f"[Network] Scored {len(nodes_gdf):,} OSM road nodes for station snapping.")
    return nodes_gdf, kdtree


def _snap_to_best_node(
    pt: Point,
    nodes_gdf: gpd.GeoDataFrame,
    kdtree: cKDTree,
    radius_m: float = 55.0,
) -> tuple[Point, int | None]:
    """Snap a point to the highest-scoring road node within radius_m (if any)."""
    idxs = kdtree.query_ball_point([pt.x, pt.y], r=radius_m)
    if not idxs:
        return pt, None
    sub = nodes_gdf.iloc[idxs]
    best_row = sub.loc[sub["node_score"].idxmax()]
    return Point(float(best_row["x"]), float(best_row["y"])), int(best_row["node_id"])


def detect_transfer_hub_points(
    routes_metric: gpd.GeoDataFrame,
    merge_radius_m: float = config.TRANSFER_HUB_MERGE_RADIUS_M,
) -> list[tuple[Point, set[str]]]:
    """Identify multi-line intersections or <= 150 m proximities and merge into shared hubs."""
    raw_hub_points: list[Point] = []
    route_items = list(routes_metric[["route_id", "geometry"]].itertuples(index=False))

    for (rid_a, geom_a), (rid_b, geom_b) in combinations(route_items, 2):
        dist = float(geom_a.distance(geom_b))
        if dist > merge_radius_m:
            continue

        inter = geom_a.intersection(geom_b)
        if not inter.is_empty:
            if isinstance(inter, Point):
                raw_hub_points.append(inter)
            elif isinstance(inter, MultiPoint):
                raw_hub_points.extend(list(inter.geoms))
            elif isinstance(inter, LineString):
                raw_hub_points.append(inter.interpolate(0.5, normalized=True))
            elif isinstance(inter, MultiLineString):
                for seg in inter.geoms:
                    if seg.length > 0:
                        raw_hub_points.append(seg.interpolate(0.5, normalized=True))
            else:
                for geom_part in getattr(inter, "geoms", []):
                    if not geom_part.is_empty:
                        raw_hub_points.append(geom_part.centroid)
        else:
            p_a, p_b = nearest_points(geom_a, geom_b)
            raw_hub_points.append(Point(0.5 * (p_a.x + p_b.x), 0.5 * (p_a.y + p_b.y)))

    # Cluster nearby transfer candidates within 250 m into single shared transfer hubs
    clusters: list[list[Point]] = []
    cluster_radius = max(merge_radius_m, 250.0)
    for pt in raw_hub_points:
        placed = False
        for cl in clusters:
            cx = float(np.mean([p.x for p in cl]))
            cy = float(np.mean([p.y for p in cl]))
            if math.hypot(pt.x - cx, pt.y - cy) <= cluster_radius:
                cl.append(pt)
                placed = True
                break
        if not placed:
            clusters.append([pt])

    merged_hubs: list[tuple[Point, set[str]]] = []
    for cl in clusters:
        center = Point(float(np.mean([p.x for p in cl])), float(np.mean([p.y for p in cl])))
        serving = {
            rid for rid, geom in route_items if float(geom.distance(center)) <= merge_radius_m + 35.0
        }
        if len(serving) >= 2:
            merged_hubs.append((center, serving))

    return merged_hubs


def merge_station_into_list(
    stations: list[PhysicalStation],
    candidate: PhysicalStation,
    merge_dist_m: float,
) -> PhysicalStation:
    """Merge candidate into an existing nearby station if within merge_dist_m, else append."""
    best_idx: int | None = None
    best_dist = merge_dist_m
    for idx, existing in enumerate(stations):
        d = float(existing.point_metric.distance(candidate.point_metric))
        if d <= best_dist:
            best_dist = d
            best_idx = idx

    if best_idx is None:
        stations.append(candidate)
        return candidate

    target = stations[best_idx]
    target.serving_lines |= candidate.serving_lines
    if STATION_TYPE_PRIORITY[candidate.station_type] > STATION_TYPE_PRIORITY[target.station_type]:
        target.station_type = candidate.station_type
        if candidate.station_type == "civic_anchor":
            target.point_metric = candidate.point_metric
            target.fixed_name = candidate.fixed_name
            target.anchor_id = candidate.anchor_id
            if candidate.node_id is not None:
                target.node_id = candidate.node_id
    elif len(target.serving_lines) >= 2 and target.station_type == "standard":
        target.station_type = "transfer_hub"

    if not target.fixed_name and candidate.fixed_name:
        target.fixed_name = candidate.fixed_name
        target.anchor_id = candidate.anchor_id
    return target


def place_all_stations(
    routes_metric: gpd.GeoDataFrame,
    anchors_list: list[dict[str, Any]],
    nodes_gdf: gpd.GeoDataFrame,
    kdtree: cKDTree,
    min_spacing_m: float = config.STATION_SPACING_MIN_M,
    target_spacing_m: float = config.STATION_SPACING_TARGET_M,
    max_spacing_m: float = config.STATION_SPACING_MAX_M,
    hard_min_spacing_m: float = config.STATION_HARD_MIN_SPACING_M,
    transfer_merge_m: float = config.TRANSFER_HUB_MERGE_RADIUS_M,
) -> tuple[list[PhysicalStation], dict[str, list[tuple[float, PhysicalStation]]]]:
    """Place Priority 1 (fixed) and Priority 2/3 (intermediate) stations along all BRT routes."""
    route_geoms: dict[str, LineString] = {
        str(r.route_id): r.geometry for r in routes_metric.itertuples(index=False)
    }
    route_order = list(routes_metric["route_id"].astype(str))

    stations: list[PhysicalStation] = []

    # ------------------------------------------------------------------
    # Priority 1A: Multi-line Transfer Hubs
    # ------------------------------------------------------------------
    raw_transfer_hubs = detect_transfer_hub_points(routes_metric, merge_radius_m=transfer_merge_m)
    for hub_pt, serving in raw_transfer_hubs:
        snapped_pt, nid = _snap_to_best_node(hub_pt, nodes_gdf, kdtree, radius_m=60.0)
        # Keep snapped point only if it still sits within transfer radius of all serving lines
        if all(float(route_geoms[rid].distance(snapped_pt)) <= transfer_merge_m + 35.0 for rid in serving):
            pt_use = snapped_pt
        else:
            pt_use, nid = hub_pt, None
        merge_station_into_list(
            stations,
            PhysicalStation(
                point_metric=pt_use,
                station_type="transfer_hub",
                serving_lines=set(serving),
                node_id=nid,
            ),
            merge_dist_m=220.0,
        )

    # ------------------------------------------------------------------
    # Priority 1B: Mandatory Civic Anchors snapped to nearest point on closest serving line(s)
    # ------------------------------------------------------------------
    for anchor in anchors_list:
        a_pt = (
            gpd.GeoSeries([Point(float(anchor["lon"]), float(anchor["lat"]))], crs=config.CRS_WGS84)
            .to_crs(config.CRS_METRIC)
            .iloc[0]
        )
        a_short = str(anchor.get("short_name", anchor["name"]))
        a_id = str(anchor["anchor_id"])

        # Snap to the nearest point on the closest BRT corridor, and attach any other
        # BRT corridor passing within transfer_merge_m (150 m) of that exact anchor station.
        closest_rid = min(route_order, key=lambda r: float(route_geoms[r].distance(a_pt)))
        closest_line = route_geoms[closest_rid]
        anchor_on_line = closest_line.interpolate(closest_line.project(a_pt))

        snapped_pt, nid = _snap_to_best_node(anchor_on_line, nodes_gdf, kdtree, radius_m=50.0)
        if float(closest_line.distance(snapped_pt)) > 55.0:
            snapped_pt, nid = anchor_on_line, None

        serving_at_anchor = {
            rid
            for rid in route_order
            if float(route_geoms[rid].distance(snapped_pt)) <= transfer_merge_m
        }
        serving_at_anchor.add(closest_rid)

        merge_station_into_list(
            stations,
            PhysicalStation(
                point_metric=snapped_pt,
                station_type="civic_anchor",
                serving_lines=serving_at_anchor,
                fixed_name=a_short,
                anchor_id=a_id,
                node_id=nid,
            ),
            merge_dist_m=220.0,
        )

    # ------------------------------------------------------------------
    # Priority 1C: Route Start & End Termini
    # ------------------------------------------------------------------
    for rid in route_order:
        line = route_geoms[rid]
        for end_pt in (Point(line.coords[0]), Point(line.coords[-1])):
            snapped_pt, nid = _snap_to_best_node(end_pt, nodes_gdf, kdtree, radius_m=35.0)
            if float(line.distance(snapped_pt)) > 35.0:
                snapped_pt = end_pt
            # Check if any other route is right at this terminus
            nearby_rids = {
                r_other
                for r_other in route_order
                if float(route_geoms[r_other].distance(snapped_pt)) <= transfer_merge_m
            }
            nearby_rids.add(rid)
            merge_station_into_list(
                stations,
                PhysicalStation(
                    point_metric=snapped_pt,
                    station_type="terminus",
                    serving_lines=nearby_rids,
                    node_id=nid,
                ),
                merge_dist_m=220.0,
            )

    # ------------------------------------------------------------------
    # Priority 2 & 3: Intermediate Stops (500 m - 800 m spacing, target ~650 m)
    # ------------------------------------------------------------------
    for rid in route_order:
        line = route_geoms[rid]
        line_len = float(line.length)

        # Collect existing mandatory stops on this route ordered by chainage s
        fixed_on_line: list[tuple[float, PhysicalStation]] = [
            (float(line.project(st.point_metric)), st)
            for st in stations
            if rid in st.serving_lines
        ]
        fixed_on_line.sort(key=lambda item: item[0])

        # Enforce >= 400 m spacing between mandatory stops on the same line (keep higher priority)
        cleaned_fixed: list[tuple[float, PhysicalStation]] = []
        for s_val, st in fixed_on_line:
            if not cleaned_fixed:
                cleaned_fixed.append((s_val, st))
                continue
            prev_s, prev_st = cleaned_fixed[-1]
            if s_val - prev_s < hard_min_spacing_m:
                # Keep higher-priority stop; merge serving lines if very close
                if STATION_TYPE_PRIORITY[st.station_type] > STATION_TYPE_PRIORITY[prev_st.station_type]:
                    cleaned_fixed[-1] = (s_val, st)
            else:
                cleaned_fixed.append((s_val, st))

        # Pre-select OSM road nodes within 35 m of this route centerline
        route_buf = line.buffer(35.0)
        cand_mask = nodes_gdf.geometry.within(route_buf).to_numpy()
        route_nodes = nodes_gdf[cand_mask].copy()
        if not route_nodes.empty:
            route_nodes["s"] = [float(line.project(pt)) for pt in route_nodes.geometry]

        # Fill each gap between consecutive mandatory stops
        for (s_start, _), (s_end, _) in zip(cleaned_fixed[:-1], cleaned_fixed[1:]):
            seg_len = s_end - s_start
            if seg_len <= max_spacing_m:
                continue

            # Determine ideal number of intervals to stay within [500, 800] m (target ~650 m)
            n_intervals = max(2, int(round(seg_len / target_spacing_m)))
            while seg_len / n_intervals > max_spacing_m:
                n_intervals += 1
            while n_intervals > 2 and (seg_len / n_intervals) < min_spacing_m:
                n_intervals -= 1
            if seg_len / n_intervals < hard_min_spacing_m:
                continue

            step_m = seg_len / n_intervals
            prev_placed_s = s_start

            for k in range(1, n_intervals):
                s_target = s_start + k * step_m
                rem_intervals = n_intervals - k
                win_lo = max(prev_placed_s + hard_min_spacing_m + 20.0, s_target - 125.0)
                win_hi = min(s_end - rem_intervals * (hard_min_spacing_m + 20.0), s_target + 125.0)
                if win_lo > win_hi:
                    win_lo = win_hi = s_target

                chosen_pt: Point | None = None
                chosen_nid: int | None = None

                if not route_nodes.empty:
                    in_win = route_nodes[
                        (route_nodes["s"] >= win_lo) & (route_nodes["s"] <= win_hi)
                    ]
                    if not in_win.empty:
                        # Score = junction + local density/POI score, gently centered on target spacing
                        effective_scores = (
                            in_win["node_score"].to_numpy(dtype=np.float64)
                            - 0.08 * np.abs(in_win["s"].to_numpy(dtype=np.float64) - s_target)
                        )
                        best_pos = int(np.argmax(effective_scores))
                        best_row = in_win.iloc[best_pos]
                        chosen_pt = line.interpolate(float(best_row["s"]))
                        chosen_nid = int(best_row["node_id"])

                if chosen_pt is None:
                    chosen_pt = line.interpolate(s_target)

                # Check if an existing station on another line is within 150 m -> share it!
                st_placed = merge_station_into_list(
                    stations,
                    PhysicalStation(
                        point_metric=chosen_pt,
                        station_type="standard",
                        serving_lines={rid},
                        node_id=chosen_nid,
                    ),
                    merge_dist_m=transfer_merge_m,
                )
                prev_placed_s = float(line.project(st_placed.point_metric))

    # ------------------------------------------------------------------
    # Final per-line spacing audit (>= 400 m) & ordered stop sequences
    # ------------------------------------------------------------------
    line_station_sequences: dict[str, list[tuple[float, PhysicalStation]]] = {}
    referenced_ids: set[int] = set()

    for rid in route_order:
        line = route_geoms[rid]
        on_line = [
            (float(line.project(st.point_metric)), st)
            for st in stations
            if rid in st.serving_lines
        ]
        on_line.sort(key=lambda item: item[0])

        audited: list[tuple[float, PhysicalStation]] = []
        for s_val, st in on_line:
            if not audited:
                audited.append((s_val, st))
                continue
            prev_s, prev_st = audited[-1]
            if s_val - prev_s < hard_min_spacing_m:
                # Keep the higher-priority station on this line; drop the redundant one from this line
                if STATION_TYPE_PRIORITY[st.station_type] > STATION_TYPE_PRIORITY[prev_st.station_type]:
                    prev_st.serving_lines.discard(rid)
                    audited[-1] = (s_val, st)
                else:
                    st.serving_lines.discard(rid)
            else:
                audited.append((s_val, st))

        line_station_sequences[rid] = audited
        for _, st in audited:
            referenced_ids.add(id(st))

    # Keep only stations still serving at least one line & sync transfer_hub tags
    final_stations = [st for st in stations if len(st.serving_lines) > 0 and id(st) in referenced_ids]
    for st in final_stations:
        if len(st.serving_lines) >= 2 and st.station_type == "standard":
            st.station_type = "transfer_hub"

    return final_stations, line_station_sequences


def assign_clean_station_names(
    stations: list[PhysicalStation],
    nodes_gdf: gpd.GeoDataFrame,
    kdtree: cKDTree,
    places_metric: gpd.GeoDataFrame,
) -> None:
    """Assign clean, non-shop names to every station using anchors, cross-streets, or OSM places."""
    for st in stations:
        # Collect nearby street names from road nodes within 55 m
        near_idxs = kdtree.query_ball_point([st.point_metric.x, st.point_metric.y], r=55.0)
        major_streets: list[str] = []
        other_streets: list[str] = []
        if near_idxs:
            sub = nodes_gdf.iloc[near_idxs]
            for _, row in sub.iterrows():
                for nm in row["major_streets"]:
                    if nm not in major_streets:
                        major_streets.append(nm)
                for nm in row["all_streets"]:
                    if nm not in major_streets and nm not in other_streets:
                        other_streets.append(nm)

        combined_streets = major_streets + other_streets
        st.corridor_street = combined_streets[0] if combined_streets else ""

        # Nearest named OSM place (suburb / neighbourhood / quarter) within 2,000 m
        nearest_place = ""
        if not places_metric.empty:
            dists = places_metric.geometry.distance(st.point_metric).to_numpy(dtype=np.float64)
            within = np.flatnonzero(dists <= config.PLACE_LABEL_RADIUS_M)
            if len(within) > 0:
                best_score = float("inf")
                for idx in within:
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
                        nearest_place = str(row["clean_name"])
        st.nearest_place = nearest_place

        # Priority 1: Civic anchor name
        if st.station_type == "civic_anchor" and st.fixed_name:
            st.station_name = st.fixed_name
            continue

        # Priority 2: Clean cross-street intersection (2 distinct major/named streets)
        if len(major_streets) >= 2:
            st.station_name = f"{major_streets[0]} / {major_streets[1]}"
        elif len(combined_streets) >= 2:
            st.station_name = f"{combined_streets[0]} / {combined_streets[1]}"
        elif nearest_place and st.corridor_street:
            if nearest_place.lower() == st.corridor_street.lower():
                st.station_name = nearest_place
            else:
                st.station_name = f"{nearest_place} ({st.corridor_street})"
        elif nearest_place:
            st.station_name = (
                f"{nearest_place} Terminal" if st.station_type == "terminus" else nearest_place
            )
        elif st.corridor_street:
            st.station_name = st.corridor_street
        else:
            st.station_name = "Sana'a Trunk Station"

    # Disambiguate any duplicate station names cleanly by compass direction / index
    name_groups: dict[str, list[PhysicalStation]] = {}
    for st in stations:
        name_groups.setdefault(st.station_name, []).append(st)

    for base_name, group in name_groups.items():
        if len(group) == 1:
            continue
        # Order north-to-south (or west-to-east if mostly horizontal)
        xs = [s.point_metric.x for s in group]
        ys = [s.point_metric.y for s in group]
        if (max(ys) - min(ys)) >= (max(xs) - min(xs)):
            ordered = sorted(group, key=lambda s: s.point_metric.y, reverse=True)
            if len(ordered) == 2:
                ordered[0].station_name = f"{base_name} North"
                ordered[1].station_name = f"{base_name} South"
            elif len(ordered) == 3:
                ordered[0].station_name = f"{base_name} North"
                ordered[1].station_name = f"{base_name} Central"
                ordered[2].station_name = f"{base_name} South"
            else:
                for i, s in enumerate(ordered, start=1):
                    s.station_name = f"{base_name} #{i}"
        else:
            ordered = sorted(group, key=lambda s: s.point_metric.x)
            if len(ordered) == 2:
                ordered[0].station_name = f"{base_name} West"
                ordered[1].station_name = f"{base_name} East"
            elif len(ordered) == 3:
                ordered[0].station_name = f"{base_name} West"
                ordered[1].station_name = f"{base_name} Central"
                ordered[2].station_name = f"{base_name} East"
            else:
                for i, s in enumerate(ordered, start=1):
                    s.station_name = f"{base_name} #{i}"


def compute_walk_catchment(
    stations_gdf_metric: gpd.GeoDataFrame,
    raster_path: Path,
    zones_gdf: gpd.GeoDataFrame,
    radius_m: float = config.STATION_CATCHMENT_RADIUS_M,
) -> tuple[gpd.GeoDataFrame, dict[str, float]]:
    """Create dissolved 500 m walk catchment polygon and compute WorldPop population covered."""
    buffered = stations_gdf_metric.geometry.buffer(radius_m)
    dissolved_metric = buffered.union_all()
    area_km2 = float(dissolved_metric.area / 1e6)

    catchment_metric = gpd.GeoDataFrame(
        [{"catchment_radius_m": radius_m, "area_km2": round(area_km2, 2)}],
        geometry=[dissolved_metric],
        crs=config.CRS_METRIC,
    )

    with rasterio.open(raster_path) as src:
        raster_crs = src.crs or config.CRS_WGS84
        nodata = src.nodata

    catchment_for_raster = catchment_metric.to_crs(raster_crs)
    zs = zonal_stats(
        catchment_for_raster,
        str(raster_path),
        stats=["sum"],
        nodata=nodata,
        all_touched=False,
    )
    pop_covered = float(zs[0]["sum"]) if zs and zs[0].get("sum") is not None else 0.0
    city_pop = float(zones_gdf["population"].sum())
    pct_covered = 100.0 * pop_covered / max(city_pop, 1.0)

    catchment_wgs84 = catchment_metric.to_crs(config.CRS_WGS84)
    catchment_wgs84["population_covered"] = round(pop_covered, 0)
    catchment_wgs84["city_population"] = round(city_pop, 0)
    catchment_wgs84["pop_coverage_pct"] = round(pct_covered, 2)
    catchment_wgs84["unique_stations"] = len(stations_gdf_metric)

    stats = {
        "area_km2": area_km2,
        "population_covered": pop_covered,
        "city_population": city_pop,
        "pop_coverage_pct": pct_covered,
    }
    return catchment_wgs84, stats


def build_masterplan_map(
    zones_wgs84: gpd.GeoDataFrame,
    od_df: pd.DataFrame,
    routes_wgs84: gpd.GeoDataFrame,
    stations_wgs84: gpd.GeoDataFrame,
    catchment_wgs84: gpd.GeoDataFrame,
    anchors_list: list[dict[str, Any]],
    catchment_stats: dict[str, float],
) -> folium.Map:
    """Build complete dark-mode interactive BRT Masterplan map with routes, stations, & 500 m catchment."""
    zones = zones_wgs84.to_crs(config.CRS_WGS84).copy()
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
    folium.TileLayer(
        tiles="https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
        attr="&copy; OpenStreetMap contributors &copy; CARTO",
        name="Dark Matter (CARTO)",
        subdomains="abcd",
        max_zoom=20,
        show=True,
    ).add_to(m)
    folium.TileLayer(
        tiles="OpenStreetMap",
        name="OpenStreetMap (Light)",
        show=False,
    ).add_to(m)

    # 1. Population Density Backdrop
    density_vals = zones["pop_density_km2"].fillna(0.0).astype(float)
    vmax_density = max(float(np.percentile(density_vals, 95)) if len(density_vals) else 1000.0, 1.0)
    vmin_density = min(float(density_vals.min()) if len(density_vals) else 0.0, vmax_density - 1e-3)
    density_cmap = cm.LinearColormap(
        colors=["#0f172a", "#312e81", "#6d28d9", "#c2410c", "#facc15"],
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
            "color": "#1e293b",
            "weight": 0.4,
            "fillOpacity": 0.38,
        },
        tooltip=folium.GeoJsonTooltip(
            fields=["zone_id", "top_poi", "population"],
            aliases=["Zone:", "Top Hub:", "Population:"],
        ),
    ).add_to(pop_layer)
    pop_layer.add_to(m)

    # 2. 500 m Walk Catchment Layer (OFF by default to keep map clean)
    catchment_layer = folium.FeatureGroup(name="500 m Walk Catchment", show=False)
    folium.GeoJson(
        catchment_wgs84,
        style_function=lambda _: {
            "fillColor": "#14b8a6",
            "color": "#5eead4",
            "weight": 1.6,
            "fillOpacity": 0.28,
        },
        tooltip=(
            f"500 m Pedestrian Catchment (~6 min walk): "
            f"{catchment_stats['population_covered']:,.0f} residents "
            f"({catchment_stats['pop_coverage_pct']:.1f}% of Sana'a, "
            f"{catchment_stats['area_km2']:.1f} km²)"
        ),
    ).add_to(catchment_layer)
    catchment_layer.add_to(m)

    # 3. Top 30 OD Desire Lines Reference (OFF by default)
    if not od_df.empty:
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

    # 4. Proposed Trunk BRT Corridors
    routes_layer = folium.FeatureGroup(name="Proposed Trunk BRT Corridors", show=True)
    for _, r in routes_wgs84.iterrows():
        coords_latlon = [(lat, lon) for lon, lat in r.geometry.coords]
        color = str(r.get("color", "#00e5ff"))
        r_name = html.escape(str(r["route_name"]))
        streets = html.escape(str(r.get("corridor_streets", "")))
        n_st = int(r["station_count"])
        avg_sp = float(r["avg_spacing_m"])
        rt_min = float(r["station_run_time_min"])

        popup_html = (
            f"<div style='font-family:sans-serif;min-width:260px;'>"
            f"<div style='font-weight:700;color:{color};font-size:14px;'>"
            f"{r['route_id']}: {r_name}</div>"
            f"<hr style='margin:4px 0;border-color:#cbd5e1;'>"
            f"<b>Corridor Length:</b> {float(r['length_km']):.2f} km<br>"
            f"<b>Stations:</b> {n_st} (avg spacing: {avg_sp:.0f} m)<br>"
            f"<b>Updated BRT Run Time:</b> {rt_min:.1f} min "
            f"(25 km/h cruise + 40s/stop)<br>"
            f"<b>Individual Catchment Demand:</b> {float(r['direct_daily_trips']):,.0f} trips/day<br>"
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
            opacity=0.92,
            tooltip=(
                f"{r['route_id']}: {r['route_name']} ({float(r['length_km']):.1f} km | "
                f"{n_st} stops | {rt_min:.1f} min)"
            ),
            popup=folium.Popup(popup_html, max_width=360),
        ).add_to(routes_layer)
    routes_layer.add_to(m)

    # 5. BRT Stations Layer (standard white-bordered circles; larger gold-ringed transfer hubs)
    stations_layer = folium.FeatureGroup(name="BRT Stations", show=True)
    route_color_map = dict(zip(routes_wgs84["route_id"], routes_wgs84["color"]))

    # Draw standard & terminus stations first, then transfer hubs & civic anchors on top
    ordered_stations = stations_wgs84.sort_values(
        by=["is_transfer_hub", "serving_lines_count"], ascending=[True, True]
    )
    for _, st in ordered_stations.iterrows():
        s_name = html.escape(str(st["station_name"]))
        s_type = str(st["station_type"])
        lines_list = json.loads(str(st["serving_lines"]))
        lines_str = ", ".join(lines_list)
        is_hub = bool(st["is_transfer_hub"]) or len(lines_list) >= 2
        street_txt = html.escape(str(st["corridor_street"]) or "Major Arterial")

        type_badge = s_type.replace("_", " ").title()
        if is_hub and s_type != "transfer_hub":
            type_badge = f"{type_badge} / Transfer Hub"

        popup_html = (
            f"<div style='font-family:sans-serif;min-width:225px;'>"
            f"<div style='font-weight:700;font-size:13px;color:#0f172a;'>"
            f"{st['station_id']}: {s_name}</div>"
            f"<hr style='margin:4px 0;border-color:#cbd5e1;'>"
            f"<b>Type:</b> {html.escape(type_badge)}<br>"
            f"<b>Serving Lines ({len(lines_list)}):</b> <b>{html.escape(lines_str)}</b><br>"
            f"<b>Corridor / Street:</b> {street_txt}"
            f"</div>"
        )

        if is_hub:
            # Outer gold halo ring + dark core for multi-line transfer hubs
            folium.CircleMarker(
                location=[float(st["lat"]), float(st["lon"])],
                radius=9.5,
                color="#facc15",
                weight=3.0,
                fill=True,
                fill_color="#0f172a",
                fill_opacity=0.95,
                tooltip=f"Transfer Hub: {st['station_name']} ({lines_str})",
                popup=folium.Popup(popup_html, max_width=320),
            ).add_to(stations_layer)
        elif s_type == "terminus":
            line_col = str(route_color_map.get(lines_list[0], "#38bdf8"))
            folium.CircleMarker(
                location=[float(st["lat"]), float(st["lon"])],
                radius=6.8,
                color="#ffffff",
                weight=2.2,
                fill=True,
                fill_color=line_col,
                fill_opacity=1.0,
                tooltip=f"Terminus: {st['station_name']} ({lines_str})",
                popup=folium.Popup(popup_html, max_width=320),
            ).add_to(stations_layer)
        else:
            line_col = str(route_color_map.get(lines_list[0], "#e2e8f0"))
            folium.CircleMarker(
                location=[float(st["lat"]), float(st["lon"])],
                radius=4.6,
                color="#ffffff",
                weight=1.6,
                fill=True,
                fill_color=line_col,
                fill_opacity=0.95,
                tooltip=f"{st['station_name']} ({lines_str})",
                popup=folium.Popup(popup_html, max_width=320),
            ).add_to(stations_layer)

    stations_layer.add_to(m)

    # 6. Mandatory Civic Anchors (distinct gold star markers + permanent labels)
    anchors_layer = folium.FeatureGroup(name="Mandatory Civic Anchors", show=True)
    for anchor in anchors_list:
        a_short = str(anchor.get("short_name", anchor["name"]))
        a_name = str(anchor["name"])
        # Look up serving lines from anchor station(s)
        matching_st = stations_wgs84[stations_wgs84["anchor_id"] == str(anchor["anchor_id"])]
        serving_set: set[str] = set()
        for _, mrow in matching_st.iterrows():
            serving_set.update(json.loads(str(mrow["serving_lines"])))
        lines_badge = ", ".join(sorted(serving_set)) if serving_set else "Served"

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
            f"<div style='font-weight:700;color:#d97706;font-size:13px;'>★ {html.escape(a_name)}</div>"
            f"<hr style='margin:4px 0;border-color:#cbd5e1;'>"
            f"<b>Zone:</b> {html.escape(str(anchor.get('zone_id', '')))}<br>"
            f"<b>Served by BRT Lines:</b> <b>{html.escape(lines_badge)}</b>"
            f"</div>"
        )
        permanent_label_html = (
            f"<span style='font-weight:700;color:#fef08a;'>★ {html.escape(a_short)}</span> "
            f"<span style='color:#cbd5e1;'>({html.escape(lines_badge)})</span>"
        )
        folium.Marker(
            location=[float(anchor["lat"]), float(anchor["lon"])],
            icon=folium.DivIcon(html=star_svg, icon_size=(30, 30), icon_anchor=(15, 15)),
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

    # 7. Masterplan Summary Overlay Card
    n_transfer_hubs = int(stations_wgs84["is_transfer_hub"].sum())
    total_len_km = float(routes_wgs84["length_km"].sum())
    legend_rows = "".join(
        f"<div style='display:flex;align-items:center;margin-top:3px;'>"
        f"<span style='display:inline-block;width:14px;height:4px;background:{r['color']};"
        f"margin-right:7px;border-radius:2px;flex-shrink:0;'></span>"
        f"<span><b>{r['route_id']}</b> ({float(r['length_km']):.1f} km, {int(r['station_count'])} stops, "
        f"{float(r['station_run_time_min']):.0f}m) — {html.escape(str(r['route_name'])[:32])}</span>"
        f"</div>"
        for _, r in routes_wgs84.iterrows()
    )
    summary_html = f"""
    <div style="
        position: fixed;
        top: 14px;
        left: 54px;
        z-index: 9999;
        background: rgba(15, 23, 42, 0.93);
        color: #f8fafc;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 10px 14px;
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.55);
        max-width: 465px;
        font-size: 11px;
    ">
      <div style="font-size: 14px; font-weight: 700;">
        Sana'a Tier-1 BRT Masterplan &amp; Station Network
      </div>
      <div style="color: #cbd5e1; margin-top: 4px; line-height: 1.5;">
        Unique Stations: <b style="color:#38bdf8;">{len(stations_wgs84)}</b>
        (Transfer Hubs: <b style="color:#facc15;">{n_transfer_hubs}</b>) &nbsp;|&nbsp;
        Network: <b>{total_len_km:.1f} km</b><br>
        500 m Walk Catchment: <b style="color:#2dd4bf;">{catchment_stats['population_covered']:,.0f} residents
        ({catchment_stats['pop_coverage_pct']:.1f}% of Sana'a)</b>
      </div>
      <div style="margin-top: 7px; border-top: 1px solid #334155; padding-top: 6px;">
        {legend_rows}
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
        description="Stage 4: Place BRT stations, run 500 m walk-catchment analysis, and update map."
    )
    parser.add_argument(
        "--routes",
        type=Path,
        default=config.PROPOSED_ROUTES_OUTPUT_PATH,
        help="Path to proposed_routes.geojson",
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
        help="Path to mandatory_anchors.json",
    )
    parser.add_argument(
        "--graph",
        type=Path,
        default=config.ROAD_GRAPH_CACHE_PATH,
        help="Path to cached OSM road graph (data/sanaa_drive.graphml)",
    )
    parser.add_argument(
        "--places",
        type=Path,
        default=config.OSM_PLACES_CACHE_PATH,
        help="Path to cached OSM place labels (data/sanaa_places.geojson)",
    )
    parser.add_argument(
        "--raster",
        type=Path,
        default=config.WORLDPOP_RASTER_PATH,
        help="Path to WorldPop Yemen GeoTIFF (data/yem_ppp_2020_UNadj.tif)",
    )
    parser.add_argument(
        "--output-stations",
        type=Path,
        default=config.PROPOSED_STATIONS_OUTPUT_PATH,
        help="Output GeoJSON for placed BRT stations",
    )
    parser.add_argument(
        "--output-catchment",
        type=Path,
        default=config.STATION_CATCHMENT_OUTPUT_PATH,
        help="Output GeoJSON for dissolved 500 m walk catchment",
    )
    parser.add_argument(
        "--output-map",
        type=Path,
        default=config.PROPOSED_ROUTES_MAP_OUTPUT_PATH,
        help="Updated interactive Folium map (default: outputs/proposed_routes_map.html)",
    )
    parser.add_argument(
        "--masterplan-map",
        type=Path,
        default=config.MASTERPLAN_MAP_OUTPUT_PATH,
        help="Additional masterplan map copy (default: outputs/sanaa_brt_masterplan.html)",
    )
    parser.add_argument(
        "--catchment-radius-m",
        type=float,
        default=config.STATION_CATCHMENT_RADIUS_M,
        help=f"Pedestrian catchment buffer radius in meters (default: {config.STATION_CATCHMENT_RADIUS_M})",
    )
    parser.add_argument(
        "--cruise-speed-kph",
        type=float,
        default=config.BRT_STATION_CRUISE_SPEED_KPH,
        help=f"Base BRT cruising speed in km/h (default: {config.BRT_STATION_CRUISE_SPEED_KPH})",
    )
    parser.add_argument(
        "--dwell-sec",
        type=float,
        default=config.BRT_STATION_DWELL_SEC,
        help=f"Dwell + acceleration penalty in seconds per station (default: {config.BRT_STATION_DWELL_SEC})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    required = [args.routes, args.zones, args.graph, args.raster]
    missing = [p for p in required if not p.exists()]
    if missing:
        print("Error: Required input files for Stage 4 are missing:")
        for p in missing:
            print(f"  - {p}")
        return 1

    routes_wgs84 = gpd.read_file(args.routes).to_crs(config.CRS_WGS84)
    routes_metric = routes_wgs84.to_crs(config.CRS_METRIC)
    zones_wgs84 = gpd.read_file(args.zones).to_crs(config.CRS_WGS84)
    zones_metric = zones_wgs84.to_crs(config.CRS_METRIC)
    od_df = pd.read_csv(args.od_matrix) if args.od_matrix.exists() else pd.DataFrame()

    if args.anchors.exists():
        anchors_list = json.loads(args.anchors.read_text(encoding="utf-8"))
    elif config.CIVIC_ANCHORS_CACHE_PATH.exists():
        anc_gdf = gpd.read_file(config.CIVIC_ANCHORS_CACHE_PATH).to_crs(config.CRS_WGS84)
        anchors_list = [
            {
                "anchor_id": str(r["anchor_id"]),
                "name": str(r["name"]),
                "short_name": str(r.get("short_name", r["name"])),
                "lat": float(r["lat"]),
                "lon": float(r["lon"]),
                "zone_id": "",
            }
            for _, r in anc_gdf.iterrows()
        ]
    else:
        anchors_list = []

    if args.places.exists():
        places_metric = gpd.read_file(args.places).to_crs(config.CRS_METRIC)
    else:
        places_metric = gpd.GeoDataFrame(
            columns=["place_type", "clean_name", "has_en", "geometry"],
            geometry="geometry",
            crs=config.CRS_METRIC,
        )

    # 1. Load road graph and score nodes by major intersections + local pop/POI density
    print(f"[Cache] Loading road graph from {args.graph}")
    G = ox.load_graphml(args.graph)
    nodes_gdf, kdtree = build_scored_road_nodes(G, zones_metric)

    # 2. Place fixed (Priority 1) + intermediate (Priority 2/3) BRT stations
    stations, line_sequences = place_all_stations(
        routes_metric=routes_metric,
        anchors_list=anchors_list,
        nodes_gdf=nodes_gdf,
        kdtree=kdtree,
    )

    # 3. Assign clean geographic / cross-street / anchor station names
    assign_clean_station_names(
        stations=stations,
        nodes_gdf=nodes_gdf,
        kdtree=kdtree,
        places_metric=places_metric,
    )

    # Sort deterministically (civic anchors & transfer hubs first, then north-to-south)
    stations.sort(
        key=lambda s: (
            -STATION_TYPE_PRIORITY[s.station_type],
            -len(s.serving_lines),
            -s.point_metric.y,
            s.point_metric.x,
        )
    )

    # Build stations GeoDataFrame
    st_records: list[dict[str, Any]] = []
    st_geoms_metric: list[Point] = []
    for idx, st in enumerate(stations, start=1):
        lines_sorted = sorted(st.serving_lines)
        is_hub = len(lines_sorted) >= 2
        st_records.append(
            {
                "station_id": f"STN-{idx:03d}",
                "station_name": st.station_name,
                "station_type": st.station_type,
                "serving_lines": json.dumps(lines_sorted),
                "serving_lines_str": ", ".join(lines_sorted),
                "serving_lines_count": len(lines_sorted),
                "is_transfer_hub": is_hub,
                "anchor_id": st.anchor_id,
                "corridor_street": st.corridor_street,
                "nearest_place": st.nearest_place,
            }
        )
        st_geoms_metric.append(st.point_metric)

    stations_metric = gpd.GeoDataFrame(st_records, geometry=st_geoms_metric, crs=config.CRS_METRIC)
    stations_wgs84 = stations_metric.to_crs(config.CRS_WGS84)
    stations_wgs84["lon"] = np.round(stations_wgs84.geometry.x.to_numpy(), 6)
    stations_wgs84["lat"] = np.round(stations_wgs84.geometry.y.to_numpy(), 6)

    # 4. Compute exact 500 m walk catchment via WorldPop zonal_stats
    print(
        f"[Catchment] Computing dissolved {args.catchment_radius_m:.0f} m walk catchment "
        f"against {args.raster}..."
    )
    catchment_wgs84, catchment_stats = compute_walk_catchment(
        stations_gdf_metric=stations_metric,
        raster_path=args.raster,
        zones_gdf=zones_wgs84,
        radius_m=args.catchment_radius_m,
    )

    # 5. Recalculate per-line station counts, average stop spacing, & realistic BRT runtimes
    line_metrics: list[dict[str, Any]] = []
    station_counts_col: list[int] = []
    avg_spacings_col: list[float] = []
    min_spacings_col: list[float] = []
    updated_runtimes_col: list[float] = []

    for _, r in routes_wgs84.iterrows():
        rid = str(r["route_id"])
        length_km = float(r["length_km"])
        seq = line_sequences.get(rid, [])
        n_st = len(seq)
        spacings = [seq[i + 1][0] - seq[i][0] for i in range(len(seq) - 1)] if len(seq) >= 2 else [0.0]
        avg_spacing_m = (length_km * 1000.0) / max(n_st - 1, 1)
        min_spacing_m = min(spacings) if spacings else 0.0

        # Base 25 km/h cruising speed + 40 s dwell/acceleration penalty per station
        cruise_min = (length_km / args.cruise_speed_kph) * 60.0
        dwell_min = (n_st * args.dwell_sec) / 60.0
        updated_rt_min = cruise_min + dwell_min
        eff_speed_kph = length_km / max(updated_rt_min / 60.0, 1e-6)

        station_counts_col.append(n_st)
        avg_spacings_col.append(round(avg_spacing_m, 1))
        min_spacings_col.append(round(min_spacing_m, 1))
        updated_runtimes_col.append(round(updated_rt_min, 1))
        line_metrics.append(
            {
                "route_id": rid,
                "route_name": str(r["route_name"]),
                "length_km": length_km,
                "station_count": n_st,
                "avg_spacing_m": avg_spacing_m,
                "min_spacing_m": min_spacing_m,
                "updated_rt_min": updated_rt_min,
                "eff_speed_kph": eff_speed_kph,
            }
        )

    routes_updated = routes_wgs84.copy()
    routes_updated["station_count"] = station_counts_col
    routes_updated["avg_spacing_m"] = avg_spacings_col
    routes_updated["station_run_time_min"] = updated_runtimes_col

    # 6. Export GeoJSONs & updated interactive maps
    args.output_stations.parent.mkdir(parents=True, exist_ok=True)
    args.output_catchment.parent.mkdir(parents=True, exist_ok=True)
    args.output_map.parent.mkdir(parents=True, exist_ok=True)

    stations_wgs84.to_file(args.output_stations, driver="GeoJSON")
    catchment_wgs84.to_file(args.output_catchment, driver="GeoJSON")

    masterplan_map = build_masterplan_map(
        zones_wgs84=zones_wgs84,
        od_df=od_df,
        routes_wgs84=routes_updated,
        stations_wgs84=stations_wgs84,
        catchment_wgs84=catchment_wgs84,
        anchors_list=anchors_list,
        catchment_stats=catchment_stats,
    )
    masterplan_map.save(str(args.output_map))
    if args.masterplan_map and args.masterplan_map != args.output_map:
        args.masterplan_map.parent.mkdir(parents=True, exist_ok=True)
        masterplan_map.save(str(args.masterplan_map))

    # 7. Print terminal verification summary
    n_unique = len(stations_wgs84)
    n_transfer_hubs = int(stations_wgs84["is_transfer_hub"].sum())
    n_anchors = int((stations_wgs84["station_type"] == "civic_anchor").sum())
    n_termini = int((stations_wgs84["station_type"] == "terminus").sum())

    print("\n" + "=" * 96)
    print("STAGE 4 SUMMARY: DATA-DRIVEN BRT STATIONS & 500 m WALK-CATCHMENT ANALYSIS")
    print("=" * 96)
    print(
        f"Total unique stations           : {n_unique} "
        f"(Transfer hubs: {n_transfer_hubs}, Civic anchors: {n_anchors}, Termini: {n_termini})"
    )
    print(f"Dissolved 500 m catchment area  : {catchment_stats['area_km2']:.2f} km²")
    print(
        f"Population within 500 m walk    : {catchment_stats['population_covered']:,.0f} / "
        f"{catchment_stats['city_population']:,.0f} residents "
        f"({catchment_stats['pop_coverage_pct']:.1f}% of Sana'a)"
    )
    print(f"Saved stations GeoJSON          : {args.output_stations}")
    print(f"Saved 500 m catchment GeoJSON   : {args.output_catchment}")
    print(f"Updated interactive map         : {args.output_map}")
    if args.masterplan_map and args.masterplan_map != args.output_map:
        print(f"Saved masterplan map copy       : {args.masterplan_map}")

    print("\nPer-Line Station Spacing & Updated BRT Run Times (25 km/h cruise + 40 s/station):")
    print(
        f"{'Line':<7} {'Length':>8} {'Stops':>6} {'AvgSpacing':>11} {'MinSpacing':>11} "
        f"{'RunTime':>9} {'CommSpd':>9}  {'Termini'}"
    )
    print("-" * 96)
    for lm in line_metrics:
        print(
            f"{lm['route_id']:<7} {lm['length_km']:>6.2f}km {lm['station_count']:>6} "
            f"{lm['avg_spacing_m']:>9.0f}m {lm['min_spacing_m']:>9.0f}m "
            f"{lm['updated_rt_min']:>7.1f}m {lm['eff_speed_kph']:>7.1f}kph  {lm['route_name']}"
        )

    print("\nMulti-Line Transfer Hubs & Civic Anchor Stations:")
    hubs_df = stations_wgs84[
        stations_wgs84["is_transfer_hub"] | (stations_wgs84["station_type"] == "civic_anchor")
    ]
    for _, h in hubs_df.iterrows():
        print(
            f"  - {h['station_id']} | {h['station_name']:<38} | {h['station_type']:<12} | "
            f"Lines: {h['serving_lines_str']}"
        )
    print("=" * 96 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
