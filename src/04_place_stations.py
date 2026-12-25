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
import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
import rasterio
from rasterstats import zonal_stats
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiLineString, MultiPoint, Point, mapping
from shapely.ops import nearest_points

from src import config

PHASE1_SET = set(config.PHASE1_ROUTES)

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


def _round_coords_geom(geom: Any, decimals: int = 5) -> dict[str, Any]:
    """Convert a Shapely geometry to GeoJSON dict with rounded coordinates for compact HTML."""
    raw = mapping(geom)

    def _r(obj: Any) -> Any:
        if isinstance(obj, (list, tuple)):
            if len(obj) >= 2 and isinstance(obj[0], (int, float)) and isinstance(obj[1], (int, float)):
                return [round(float(obj[0]), decimals), round(float(obj[1]), decimals)]
            return [_r(item) for item in obj]
        return obj

    return {"type": raw["type"], "coordinates": _r(raw["coordinates"])}


def render_masterplan_html(
    zones_wgs84: gpd.GeoDataFrame,
    od_df: pd.DataFrame,
    routes_wgs84: gpd.GeoDataFrame,
    stations_wgs84: gpd.GeoDataFrame,
    catchment_full_wgs84: gpd.GeoDataFrame,
    catchment_p1_wgs84: gpd.GeoDataFrame,
    anchors_list: list[dict[str, Any]],
    full_stats: dict[str, float],
    p1_stats: dict[str, float],
) -> str:
    """Build a crisp, self-contained Leaflet masterplan map with OSM default & Phase 1/Full toggle."""
    zones = zones_wgs84.to_crs(config.CRS_WGS84).copy()
    density_vals = zones["pop_density_km2"].fillna(0.0).astype(float)
    vmax_density = max(float(np.percentile(density_vals, 95)) if len(density_vals) else 1000.0, 1.0)
    vmin_density = min(float(density_vals.min()) if len(density_vals) else 0.0, vmax_density - 1e-3)

    # Compact zones GeoJSON features
    zone_features = [
        {
            "type": "Feature",
            "properties": {
                "id": str(r["zone_id"]),
                "hub": str(r.get("top_poi", r["zone_id"])),
                "pop": int(round(float(r["population"]))),
                "dens": round(float(r["pop_density_km2"]), 1),
            },
            "geometry": _round_coords_geom(r.geometry, 5),
        }
        for _, r in zones.iterrows()
    ]

    # Compact routes payload
    routes_payload = []
    for _, r in routes_wgs84.iterrows():
        coords_latlon = [[round(lat, 5), round(lon, 5)] for lon, lat in r.geometry.coords]
        routes_payload.append(
            {
                "id": str(r["route_id"]),
                "name": str(r["route_name"]),
                "phase": int(r["phase"]),
                "km": round(float(r["length_km"]), 2),
                "stops": int(r["station_count"]),
                "sp": round(float(r["avg_spacing_m"]), 0),
                "rt": round(float(r["station_run_time_min"]), 1),
                "trips": int(round(float(r["direct_daily_trips"]))),
                "streets": str(r.get("corridor_streets", "")),
                "c": str(r.get("color", "#0284c7")),
                "pts": coords_latlon,
            }
        )

    # Compact stations payload
    stations_payload = []
    for _, st in stations_wgs84.iterrows():
        lines_list = json.loads(str(st["serving_lines"]))
        stations_payload.append(
            {
                "id": str(st["station_id"]),
                "name": str(st["station_name"]),
                "type": str(st["station_type"]),
                "phase": int(st["phase"]),
                "lines": lines_list,
                "hub": bool(st["is_transfer_hub"]),
                "p1_hub": len([x for x in lines_list if x in PHASE1_SET]) >= 2,
                "street": str(st.get("corridor_street", "") or "Major Arterial"),
                "lat": round(float(st["lat"]), 5),
                "lon": round(float(st["lon"]), 5),
            }
        )

    # Compact anchors payload
    anchors_payload = []
    for a in anchors_list:
        aid = str(a["anchor_id"])
        matching = stations_wgs84[stations_wgs84["anchor_id"] == aid]
        serving_set: set[str] = set()
        for _, mr in matching.iterrows():
            serving_set.update(json.loads(str(mr["serving_lines"])))
        anchors_payload.append(
            {
                "name": str(a["name"]),
                "short": str(a.get("short_name", a["name"])),
                "zone": str(a.get("zone_id", "")),
                "lines": sorted(serving_set),
                "lat": round(float(a["lat"]), 5),
                "lon": round(float(a["lon"]), 5),
            }
        )

    # Top 30 OD desire lines reference
    od_payload = []
    if not od_df.empty:
        for _, row in od_df.nlargest(30, "daily_trips").iterrows():
            od_payload.append(
                {
                    "o": str(row["origin_id"]),
                    "d": str(row["dest_id"]),
                    "t": int(round(float(row["daily_trips"]))),
                    "p": [
                        [round(float(row["origin_lat"]), 5), round(float(row["origin_lon"]), 5)],
                        [round(float(row["dest_lat"]), 5), round(float(row["dest_lon"]), 5)],
                    ],
                }
            )

    # Simplified dissolved 500 m catchments (tolerance ~12 m in degrees ≈ 0.00011 keeps polygons crisp & light)
    catch_full_geom = _round_coords_geom(
        catchment_full_wgs84.geometry.iloc[0].simplify(0.00010, preserve_topology=True), 5
    )
    catch_p1_geom = _round_coords_geom(
        catchment_p1_wgs84.geometry.iloc[0].simplify(0.00010, preserve_topology=True), 5
    )

    p1_routes_df = routes_wgs84[routes_wgs84["phase"] == 1]
    p1_stations_df = stations_wgs84[stations_wgs84["phase"] == 1]
    p1_hubs_count = sum(1 for s in stations_payload if s["p1_hub"])

    payload = {
        "bounds": [
            [round(float(zones.total_bounds[1]), 5), round(float(zones.total_bounds[0]), 5)],
            [round(float(zones.total_bounds[3]), 5), round(float(zones.total_bounds[2]), 5)],
        ],
        "densRange": [round(vmin_density, 1), round(vmax_density, 1)],
        "zones": {"type": "FeatureCollection", "features": zone_features},
        "routes": routes_payload,
        "stations": stations_payload,
        "anchors": anchors_payload,
        "od": od_payload,
        "catchFull": {
            "geom": catch_full_geom,
            "pop": int(round(full_stats["population_covered"])),
            "pct": round(full_stats["pop_coverage_pct"], 1),
            "area": round(full_stats["area_km2"], 1),
            "km": round(float(routes_wgs84["length_km"].sum()), 1),
            "stations": int(len(stations_wgs84)),
            "hubs": int(stations_wgs84["is_transfer_hub"].sum()),
            "capex": "$324.5M–$618.3M",
        },
        "catchP1": {
            "geom": catch_p1_geom,
            "pop": int(round(p1_stats["population_covered"])),
            "pct": round(p1_stats["pop_coverage_pct"], 1),
            "area": round(p1_stats["area_km2"], 1),
            "km": round(float(p1_routes_df["length_km"].sum()), 1),
            "stations": int(len(p1_stations_df)),
            "hubs": int(p1_hubs_count),
            "capex": "$149.1M–$272.3M",
        },
    }
    payload_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Sana'a Tier-1 BRT Masterplan &amp; Phased Rollout Map</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body, #map {{ height: 100%; width: 100%; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
  .hud-card {{
    position: fixed; top: 14px; left: 54px; z-index: 1000;
    background: rgba(15, 23, 42, 0.94); color: #f8fafc;
    border: 1px solid rgba(71, 85, 105, 0.75); border-radius: 10px;
    padding: 12px 15px; width: 410px; max-width: calc(100vw - 72px);
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.35);
    font-size: 11.5px;
  }}
  .hud-title {{ font-size: 14.5px; font-weight: 800; letter-spacing: 0.2px; color: #ffffff; }}
  .hud-sub {{ font-size: 11px; color: #94a3b8; margin-top: 2px; }}
  .phase-toggle {{
    display: flex; gap: 6px; margin-top: 10px;
    background: rgba(30, 41, 59, 0.9); padding: 4px; border-radius: 8px;
    border: 1px solid rgba(71, 85, 105, 0.6);
  }}
  .phase-btn {{
    flex: 1; border: none; border-radius: 6px; padding: 7px 8px;
    font-size: 11.5px; font-weight: 700; cursor: pointer;
    background: transparent; color: #cbd5e1; transition: all 0.15s;
  }}
  .phase-btn:hover {{ color: #ffffff; background: rgba(51, 65, 85, 0.7); }}
  .phase-btn.active {{
    background: #0284c7; color: #ffffff;
    box-shadow: 0 2px 8px rgba(2, 132, 199, 0.45);
  }}
  .phase-btn.active-p1 {{
    background: #059669; color: #ffffff;
    box-shadow: 0 2px 8px rgba(5, 150, 105, 0.45);
  }}
  .kpi-strip {{
    display: grid; grid-template-columns: repeat(2, 1fr); gap: 6px;
    margin-top: 10px;
  }}
  .kpi-box {{
    background: rgba(30, 41, 59, 0.72); border: 1px solid rgba(71, 85, 105, 0.5);
    border-radius: 7px; padding: 6px 9px;
  }}
  .kpi-k {{ font-size: 9.5px; text-transform: uppercase; letter-spacing: 0.4px; color: #94a3b8; }}
  .kpi-v {{ font-size: 13.5px; font-weight: 800; margin-top: 1px; color: #f8fafc; }}
  .c-cyan {{ color: #38bdf8; }}
  .c-teal {{ color: #2dd4bf; }}
  .c-gold {{ color: #facc15; }}
  .c-green {{ color: #34d399; }}
  .legend-list {{
    margin-top: 9px; border-top: 1px solid rgba(71, 85, 105, 0.6);
    padding-top: 7px; display: flex; flex-direction: column; gap: 4px;
  }}
  .leg-item {{ display: flex; align-items: center; gap: 7px; font-size: 11px; }}
  .leg-item.dimmed {{ opacity: 0.35; }}
  .leg-bar {{ width: 15px; height: 4px; border-radius: 2px; flex-shrink: 0; }}
  .leg-badge {{
    font-size: 9px; font-weight: 700; padding: 1px 5px; border-radius: 4px;
    background: rgba(16, 185, 129, 0.22); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.45);
  }}
  .leg-badge.p2 {{
    background: rgba(148, 163, 184, 0.15); color: #94a3b8; border-color: rgba(148, 163, 184, 0.3);
  }}
  .anchor-label {{
    background: rgba(15, 23, 42, 0.92) !important; color: #f8fafc !important;
    border: 1px solid #facc15 !important; border-radius: 5px !important;
    padding: 3px 7px !important; font-size: 11px !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.45) !important;
  }}
  .anchor-label::before {{ border-right-color: #facc15 !important; }}
  .leaflet-popup-content-wrapper {{
    background: #ffffff; color: #0f172a; border-radius: 8px;
    box-shadow: 0 6px 20px rgba(15, 23, 42, 0.25);
  }}
  @media (max-width: 600px) {{
    .hud-card {{ left: 10px; top: auto; bottom: 10px; width: calc(100vw - 20px); max-height: 46vh; overflow-y: auto; }}
  }}
</style>
</head>
<body>
<div id="map"></div>

<div class="hud-card">
  <div class="hud-title">Sana'a Tier-1 BRT Masterplan</div>
  <div class="hud-sub" id="phase-subtitle">Full Network (Phase 1 + Phase 2) • 6 Cross-City Corridors</div>

  <div class="phase-toggle">
    <button id="btn-phase1" class="phase-btn">Phase 1 Starter (28.2 km)</button>
    <button id="btn-full" class="phase-btn active">Full Network (Phase 1 + 2)</button>
  </div>

  <div class="kpi-strip">
    <div class="kpi-box">
      <div class="kpi-k">Corridors &amp; Stations</div>
      <div class="kpi-v c-cyan" id="kpi-net">—</div>
    </div>
    <div class="kpi-box">
      <div class="kpi-k">500 m Walk Catchment</div>
      <div class="kpi-v c-teal" id="kpi-catch">—</div>
    </div>
    <div class="kpi-box">
      <div class="kpi-k">CAPEX (Light → Standard)</div>
      <div class="kpi-v c-green" id="kpi-capex">—</div>
    </div>
    <div class="kpi-box">
      <div class="kpi-k">Transfer Hubs</div>
      <div class="kpi-v c-gold" id="kpi-hubs">—</div>
    </div>
  </div>

  <div class="legend-list" id="route-legend"></div>
</div>

<script>
const DATA = {payload_json};

(function() {{
  const map = L.map("map", {{ zoomControl: true }}).fitBounds(DATA.bounds);

  // Default active basemap: OpenStreetMap (Light)
  const osmLight = L.tileLayer("https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png", {{
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    maxZoom: 19
  }}).addTo(map);

  // Optional secondary basemap
  const cartoDark = L.tileLayer("https://{{s}}.basemaps.cartocdn.com/dark_all/{{z}}/{{x}}/{{y}}{{r}}.png", {{
    attribution: "&copy; OpenStreetMap contributors &copy; CARTO",
    subdomains: "abcd",
    maxZoom: 20
  }});

  // Density color ramp (high-contrast on light OSM)
  function densityColor(val) {{
    const [vmin, vmax] = DATA.densRange;
    const t = Math.max(0, Math.min(1, (val - vmin) / Math.max(vmax - vmin, 1)));
    const stops = ["#fef3c7", "#fdba74", "#f97316", "#dc2626", "#7f1d1d"];
    const idx = Math.min(stops.length - 1, Math.floor(t * stops.length));
    return stops[idx];
  }}

  // 1. Population Density Backdrop
  const popGroup = L.layerGroup().addTo(map);
  L.geoJSON(DATA.zones, {{
    style: (feat) => ({{
      fillColor: densityColor(feat.properties.dens),
      color: "#64748b",
      weight: 0.4,
      fillOpacity: 0.28
    }}),
    onEachFeature: (feat, layer) => {{
      const p = feat.properties;
      layer.bindTooltip(
        `<b>${{p.id}}</b> (${{p.hub}})<br>Pop: ${{p.pop.toLocaleString()}} (${{Math.round(p.dens).toLocaleString()}}/km²)`,
        {{ sticky: true }}
      );
    }}
  }}).addTo(popGroup);

  // 2. 500 m Walk Catchment Layer (OFF by default; dynamically swaps between Phase 1 & Full)
  const catchmentGroup = L.layerGroup();
  let catchmentLayer = null;
  function rebuildCatchment(mode) {{
    catchmentGroup.clearLayers();
    const cfg = mode === "phase1" ? DATA.catchP1 : DATA.catchFull;
    const label = mode === "phase1" ? "Phase 1 Starter 500 m Walk Catchment" : "Full Network 500 m Walk Catchment";
    catchmentLayer = L.geoJSON(cfg.geom, {{
      style: {{
        fillColor: mode === "phase1" ? "#059669" : "#0d9488",
        color: "#0f766e",
        weight: 2.0,
        fillOpacity: 0.26
      }}
    }}).bindTooltip(
      `<b>${{label}}</b><br>${{cfg.pop.toLocaleString()}} residents (${{cfg.pct}}% of Sana'a • ${{cfg.area}} km²)`,
      {{ sticky: true }}
    );
    catchmentLayer.addTo(catchmentGroup);
  }}

  // 3. Top 30 OD Reference (OFF by default)
  const odGroup = L.layerGroup();
  DATA.od.forEach((d) => {{
    L.polyline(d.p, {{ color: "#475569", weight: 1.6, opacity: 0.55, dashArray: "5, 6" }})
      .bindTooltip(`${{d.o}} → ${{d.d}}: ${{d.t.toLocaleString()}} trips/day`)
      .addTo(odGroup);
  }});

  // 4. Proposed Trunk BRT Corridors
  const routesGroup = L.layerGroup().addTo(map);
  const routeLayers = DATA.routes.map((r) => {{
    const casing = L.polyline(r.pts, {{ color: "#0f172a", weight: 8.2, opacity: 0.85 }}).addTo(routesGroup);
    const line = L.polyline(r.pts, {{ color: r.c, weight: 4.8, opacity: 0.96 }}).addTo(routesGroup);
    const phaseTag = r.phase === 1 ? "Phase 1 Starter" : "Phase 2 Expansion";
    const popupHtml = `
      <div style="font-family:sans-serif;min-width:250px;">
        <div style="font-weight:800;font-size:14px;color:#0f172a;">${{r.id}}: ${{r.name}}</div>
        <div style="font-size:11px;color:#059669;font-weight:700;margin-top:2px;">${{phaseTag}}</div>
        <hr style="margin:5px 0;border:none;border-top:1px solid #e2e8f0;"/>
        <b>Length:</b> ${{r.km}} km &nbsp;|&nbsp; <b>Stations:</b> ${{r.stops}} (avg ${{r.sp}} m)<br>
        <b>Updated Run Time:</b> ${{r.rt}} min (25 km/h + 40s/stop)<br>
        <b>Individual Catchment Demand:</b> ${{r.trips.toLocaleString()}} trips/day<br>
        <b>Key Arterials:</b> ${{r.streets}}
      </div>
    `;
    line.bindPopup(popupHtml, {{ maxWidth: 340 }});
    line.bindTooltip(`${{r.id}} (${{phaseTag}}): ${{r.name}} — ${{r.km}} km, ${{r.stops}} stops`);
    return {{ meta: r, casing, line }};
  }});

  // 5. BRT Stations
  const stationsGroup = L.layerGroup().addTo(map);
  const routeColorMap = Object.fromEntries(DATA.routes.map(r => [r.id, r.c]));
  const stationMarkers = DATA.stations.map((s) => {{
    const isHub = s.hub;
    const col = routeColorMap[s.lines[0]] || "#0284c7";
    const m = L.circleMarker([s.lat, s.lon], {{
      radius: isHub ? 8.5 : (s.type === "terminus" ? 6.4 : 4.5),
      color: isHub ? "#f59e0b" : "#0f172a",
      weight: isHub ? 3.0 : 1.7,
      fillColor: isHub ? "#0f172a" : col,
      fillOpacity: 0.96
    }});
    const typeLbl = s.type.replace("_", " ");
    const phaseLbl = s.phase === 1 ? "Phase 1 Starter" : "Phase 2 Expansion";
    m.bindPopup(`
      <div style="font-family:sans-serif;min-width:220px;">
        <div style="font-weight:800;font-size:13px;">${{s.id}}: ${{s.name}}</div>
        <hr style="margin:4px 0;border:none;border-top:1px solid #e2e8f0;"/>
        <b>Phase:</b> ${{phaseLbl}}<br>
        <b>Type:</b> ${{typeLbl}}${{isHub ? " / Transfer Hub" : ""}}<br>
        <b>Serving Lines:</b> <b>${{s.lines.join(", ")}}</b><br>
        <b>Corridor / Street:</b> ${{s.street}}
      </div>
    `, {{ maxWidth: 300 }});
    m.bindTooltip(`${{s.name}} (${{s.lines.join(", ")}})`);
    m.addTo(stationsGroup);
    return {{ meta: s, marker: m }};
  }});

  // 6. Mandatory Civic Anchors
  const anchorsGroup = L.layerGroup().addTo(map);
  DATA.anchors.forEach((a) => {{
    const starSvg = `<div style="display:flex;align-items:center;justify-content:center;width:28px;height:28px;border-radius:50%;background:#0f172a;border:2px solid #facc15;box-shadow:0 2px 10px rgba(0,0,0,0.45);"><svg width="16" height="16" viewBox="0 0 24 24" fill="#facc15"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg></div>`;
    const linesTxt = a.lines.join(", ") || "Served";
    L.marker([a.lat, a.lon], {{
      icon: L.divIcon({{ html: starSvg, className: "", iconSize: [28, 28], iconAnchor: [14, 14] }}),
      zIndexOffset: 500
    }})
      .bindPopup(`<b>★ ${{a.name}}</b><br>Zone: ${{a.zone}}<br>Serving Lines: <b>${{linesTxt}}</b>`)
      .bindTooltip(`<span style="color:#fef08a;font-weight:700;">★ ${{a.short}}</span> (${{linesTxt}})`, {{
        permanent: true, direction: "right", offset: [15, 0], className: "anchor-label"
      }})
      .addTo(anchorsGroup);
  }});

  L.control.layers(
    {{ "OpenStreetMap (Light)": osmLight, "Dark Matter (CARTO)": cartoDark }},
    {{
      "Population Density Backdrop": popGroup,
      "500 m Walk Catchment": catchmentGroup,
      "Top 30 OD Desire Lines": odGroup,
      "Proposed Trunk BRT Corridors": routesGroup,
      "BRT Stations": stationsGroup,
      "Mandatory Civic Anchors": anchorsGroup
    }},
    {{ collapsed: false }}
  ).addTo(map);

  // ------------------------------------------------------------------
  // Interactive Phase Filter Controller
  // ------------------------------------------------------------------
  const btnP1 = document.getElementById("btn-phase1");
  const btnFull = document.getElementById("btn-full");
  const subEl = document.getElementById("phase-subtitle");
  const kpiNet = document.getElementById("kpi-net");
  const kpiCatch = document.getElementById("kpi-catch");
  const kpiCapex = document.getElementById("kpi-capex");
  const kpiHubs = document.getElementById("kpi-hubs");
  const legendEl = document.getElementById("route-legend");

  function setPhase(mode) {{
    const isP1 = mode === "phase1";
    btnP1.className = "phase-btn" + (isP1 ? " active-p1" : "");
    btnFull.className = "phase-btn" + (!isP1 ? " active" : "");

    const cfg = isP1 ? DATA.catchP1 : DATA.catchFull;
    subEl.textContent = isP1
      ? "Phase 1 Starter Spine (BRT-1 + BRT-4) • Actionable First Investment"
      : "Full Network (Phase 1 + Phase 2) • 6 Cross-City Corridors";

    kpiNet.textContent = `${{cfg.km}} km • ${{cfg.stations}} stops`;
    kpiCatch.textContent = `${{cfg.pop.toLocaleString()}} (${{cfg.pct}}%)`;
    kpiCapex.textContent = cfg.capex;
    kpiHubs.textContent = isP1 ? `${{cfg.hubs}} Hub (BRT-1 × BRT-4)` : `${{cfg.hubs}} Transfer Hubs`;

    // Swap 500 m walk catchment polygon dynamically
    rebuildCatchment(mode);

    // Style routes: highlight Phase 1, dim Phase 2 as faint dashed reference
    routeLayers.forEach(({{ meta, casing, line }}) => {{
      if (isP1 && meta.phase === 2) {{
        casing.setStyle({{ opacity: 0.0 }});
        line.setStyle({{ color: "#64748b", weight: 2.2, opacity: 0.28, dashArray: "6, 6" }});
      }} else {{
        casing.setStyle({{ opacity: 0.85 }});
        line.setStyle({{ color: meta.c, weight: 4.8, opacity: 0.96, dashArray: null }});
        casing.bringToFront();
        line.bringToFront();
      }}
    }});

    // Show only Phase 1 stations when in Phase 1 mode; show all 107 in Full mode
    stationMarkers.forEach(({{ meta, marker }}) => {{
      if (isP1 && meta.phase === 2) {{
        if (stationsGroup.hasLayer(marker)) stationsGroup.removeLayer(marker);
      }} else {{
        if (!stationsGroup.hasLayer(marker)) stationsGroup.addLayer(marker);
        const showAsHub = isP1 ? meta.p1_hub : meta.hub;
        const col = routeColorMap[meta.lines[0]] || "#0284c7";
        marker.setStyle({{
          radius: showAsHub ? 8.5 : (meta.type === "terminus" ? 6.4 : 4.5),
          color: showAsHub ? "#f59e0b" : "#0f172a",
          weight: showAsHub ? 3.0 : 1.7,
          fillColor: showAsHub ? "#0f172a" : col
        }});
      }}
    }});

    // Render route legend with Phase badges
    legendEl.innerHTML = DATA.routes.map((r) => {{
      const dim = isP1 && r.phase === 2;
      const badge = r.phase === 1
        ? `<span class="leg-badge">P1</span>`
        : `<span class="leg-badge p2">P2</span>`;
      return `
        <div class="leg-item${{dim ? ' dimmed' : ''}}">
          <span class="leg-bar" style="background:${{dim ? '#64748b' : r.c}};"></span>
          ${{badge}}
          <span><b>${{r.id}}</b> (${{r.km}} km, ${{r.stops}} stops, ${{Math.round(r.rt)}}m) — ${{r.name.slice(0, 28)}}</span>
        </div>
      `;
    }}).join("");
  }}

  btnP1.addEventListener("click", () => setPhase("phase1"));
  btnFull.addEventListener("click", () => setPhase("full"));
  setPhase("full");
}})();
</script>
</body>
</html>
"""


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
        help="Output GeoJSON for dissolved full-network 500 m walk catchment",
    )
    parser.add_argument(
        "--output-catchment-phase1",
        type=Path,
        default=config.STATION_CATCHMENT_PHASE1_OUTPUT_PATH,
        help="Output GeoJSON for dissolved Phase 1 (BRT-1 + BRT-4) 500 m walk catchment",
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

    # Build stations GeoDataFrame (tagged with implementation phase 1 or 2)
    st_records: list[dict[str, Any]] = []
    st_geoms_metric: list[Point] = []
    for idx, st in enumerate(stations, start=1):
        lines_sorted = sorted(st.serving_lines)
        is_hub = len(lines_sorted) >= 2
        st_phase = 1 if any(r in PHASE1_SET for r in lines_sorted) else 2
        st_records.append(
            {
                "station_id": f"STN-{idx:03d}",
                "station_name": st.station_name,
                "station_type": st.station_type,
                "phase": st_phase,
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

    # 4. Compute exact 500 m walk catchments (Full Network & Phase 1 Starter) via WorldPop zonal_stats
    print(
        f"[Catchment] Computing dissolved {args.catchment_radius_m:.0f} m walk catchments "
        f"(Full Network & Phase 1 Starter) against {args.raster}..."
    )
    catchment_wgs84, catchment_stats = compute_walk_catchment(
        stations_gdf_metric=stations_metric,
        raster_path=args.raster,
        zones_gdf=zones_wgs84,
        radius_m=args.catchment_radius_m,
    )
    stations_p1_metric = stations_metric[stations_metric["phase"] == 1].copy()
    catchment_p1_wgs84, catchment_p1_stats = compute_walk_catchment(
        stations_gdf_metric=stations_p1_metric,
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
    routes_updated["phase"] = [1 if str(r) in PHASE1_SET else 2 for r in routes_updated["route_id"]]
    routes_updated["station_count"] = station_counts_col
    routes_updated["avg_spacing_m"] = avg_spacings_col
    routes_updated["station_run_time_min"] = updated_runtimes_col

    # 6. Export GeoJSONs & updated interactive maps
    args.output_stations.parent.mkdir(parents=True, exist_ok=True)
    args.output_catchment.parent.mkdir(parents=True, exist_ok=True)
    args.output_catchment_phase1.parent.mkdir(parents=True, exist_ok=True)
    args.output_map.parent.mkdir(parents=True, exist_ok=True)

    stations_wgs84.to_file(args.output_stations, driver="GeoJSON")
    catchment_wgs84.to_file(args.output_catchment, driver="GeoJSON")
    catchment_p1_wgs84.to_file(args.output_catchment_phase1, driver="GeoJSON")
    routes_updated.to_file(args.routes, driver="GeoJSON")

    masterplan_html = render_masterplan_html(
        zones_wgs84=zones_wgs84,
        od_df=od_df,
        routes_wgs84=routes_updated,
        stations_wgs84=stations_wgs84,
        catchment_full_wgs84=catchment_wgs84,
        catchment_p1_wgs84=catchment_p1_wgs84,
        anchors_list=anchors_list,
        full_stats=catchment_stats,
        p1_stats=catchment_p1_stats,
    )
    args.output_map.write_text(masterplan_html, encoding="utf-8")
    if args.masterplan_map and args.masterplan_map != args.output_map:
        args.masterplan_map.parent.mkdir(parents=True, exist_ok=True)
        args.masterplan_map.write_text(masterplan_html, encoding="utf-8")

    # 7. Print terminal verification summary
    n_unique = len(stations_wgs84)
    n_p1_stations = len(stations_p1_metric)
    n_transfer_hubs = int(stations_wgs84["is_transfer_hub"].sum())
    n_anchors = int((stations_wgs84["station_type"] == "civic_anchor").sum())
    n_termini = int((stations_wgs84["station_type"] == "terminus").sum())

    print("\n" + "=" * 96)
    print("STAGE 4 SUMMARY: DATA-DRIVEN BRT STATIONS & PHASED 500 m WALK-CATCHMENT ANALYSIS")
    print("=" * 96)
    print(
        f"Total unique stations           : {n_unique} "
        f"(Phase 1: {n_p1_stations}, Transfer hubs: {n_transfer_hubs}, Civic anchors: {n_anchors}, Termini: {n_termini})"
    )
    print(
        f"Phase 1 (BRT-1+4) 500 m walk    : {catchment_p1_stats['population_covered']:,.0f} / "
        f"{catchment_p1_stats['city_population']:,.0f} residents "
        f"({catchment_p1_stats['pop_coverage_pct']:.1f}% of Sana'a, {catchment_p1_stats['area_km2']:.2f} km²)"
    )
    print(
        f"Full Network 500 m walk         : {catchment_stats['population_covered']:,.0f} / "
        f"{catchment_stats['city_population']:,.0f} residents "
        f"({catchment_stats['pop_coverage_pct']:.1f}% of Sana'a, {catchment_stats['area_km2']:.2f} km²)"
    )
    print(f"Saved stations GeoJSON          : {args.output_stations}")
    print(f"Saved full catchment GeoJSON    : {args.output_catchment}")
    print(f"Saved Phase 1 catchment GeoJSON : {args.output_catchment_phase1}")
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
