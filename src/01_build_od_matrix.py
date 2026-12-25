#!/usr/bin/env python3
"""Stage 1: Build Sana'a TAZ grid, WorldPop population, OSM POI weights, and gravity OD matrix.

Outputs:
    - outputs/sanaa_zones.geojson
    - outputs/sanaa_od_matrix.csv
Caches (in data/):
    - data/sanaa_boundary.geojson
    - data/sanaa_drive.graphml
    - data/sanaa_pois.geojson
    - data/civic_anchors.geojson
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Iterable

# Ensure project root is importable whether invoked as `python src/01_build_od_matrix.py`
# or `python -m src.01_build_od_matrix`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
import rasterio
from rasterstats import zonal_stats
from shapely.geometry import Point, Polygon, box

from src import config


def print_missing_raster_instructions(raster_path: Path) -> None:
    """Print clear download instructions for the WorldPop raster and exit cleanly."""
    border = "=" * 78
    print(f"\n{border}")
    print("MISSING REQUIRED INPUT: WorldPop Yemen Population Raster")
    print(border)
    print(f"Expected file: {raster_path}\n")
    print("Please download the WorldPop Yemen 2020 100m UN-adjusted GeoTIFF:")
    print(f"  1. Dataset page : {config.WORLDPOP_DOWNLOAD_URL}")
    print(f"  2. Direct link  : {config.WORLDPOP_DIRECT_URL}\n")
    print("Quick download command:")
    print(f"  mkdir -p {raster_path.parent}")
    print(f"  curl -L -o \"{raster_path}\" \\")
    print(f"    \"{config.WORLDPOP_DIRECT_URL}\"\n")
    print("Once the file is saved at the path above, re-run:")
    print("  python src/01_build_od_matrix.py")
    print(f"{border}\n")


def load_or_fetch_boundary(
    cache_path: Path,
    place_queries: Iterable[str],
    force_refresh: bool = False,
) -> gpd.GeoDataFrame:
    """Load cached Sana'a boundary polygon or geocode it via OSMnx."""
    if cache_path.exists() and not force_refresh:
        print(f"[Cache] Loading boundary from {cache_path}")
        boundary_gdf = gpd.read_file(cache_path)
        if boundary_gdf.crs is None:
            boundary_gdf = boundary_gdf.set_crs(config.CRS_WGS84)
        return boundary_gdf.to_crs(config.CRS_WGS84)

    print("[OSM] Fetching Sana'a administrative boundary...")
    boundary_gdf: gpd.GeoDataFrame | None = None
    for query in place_queries:
        try:
            gdf = ox.geocode_to_gdf(query)
            geom = gdf.geometry.iloc[0]
            if geom.geom_type in {"Polygon", "MultiPolygon"} and not geom.is_empty:
                boundary_gdf = gdf[["geometry"]].copy()
                boundary_gdf["place_name"] = query
                print(f"[OSM] Geocoded polygon boundary using query: '{query}'")
                break
        except Exception as exc:
            print(f"[OSM] Query '{query}' did not return a polygon ({exc}); trying next...")

    if boundary_gdf is None:
        print(
            "[OSM] Falling back to Sana'a metropolitan bounding box "
            f"{config.SANAA_FALLBACK_BBOX}."
        )
        boundary_gdf = gpd.GeoDataFrame(
            {"place_name": ["Sana'a Metropolitan Fallback BBox"]},
            geometry=[box(*config.SANAA_FALLBACK_BBOX)],
            crs=config.CRS_WGS84,
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    boundary_gdf.to_crs(config.CRS_WGS84).to_file(cache_path, driver="GeoJSON")
    print(f"[Cache] Saved boundary to {cache_path}")
    return boundary_gdf.to_crs(config.CRS_WGS84)


def build_taz_grid(
    boundary_wgs84: gpd.GeoDataFrame,
    grid_size_m: float,
) -> gpd.GeoDataFrame:
    """Create a metric square grid (EPSG:32638) clipped to Sana'a's boundary."""
    boundary_metric = boundary_wgs84.to_crs(config.CRS_METRIC)
    boundary_union = boundary_metric.geometry.union_all()
    minx, miny, maxx, maxy = boundary_union.bounds

    # Align grid origins cleanly to multiples of grid_size_m
    start_x = math.floor(minx / grid_size_m) * grid_size_m
    start_y = math.floor(miny / grid_size_m) * grid_size_m

    xs = np.arange(start_x, maxx + grid_size_m, grid_size_m)
    ys = np.arange(start_y, maxy + grid_size_m, grid_size_m)

    cells: list[Polygon] = []
    for x in xs[:-1]:
        for y in ys[:-1]:
            cells.append(box(x, y, x + grid_size_m, y + grid_size_m))

    grid_gdf = gpd.GeoDataFrame(geometry=cells, crs=config.CRS_METRIC)
    clipped = gpd.clip(grid_gdf, boundary_metric)
    clipped = clipped[~clipped.geometry.is_empty & clipped.geometry.notna()].copy()
    clipped["area_km2"] = clipped.geometry.area / 1e6
    clipped = clipped[clipped["area_km2"] > 1e-4].reset_index(drop=True)
    return clipped


def compute_population_zonal_stats(
    grid_metric: gpd.GeoDataFrame,
    raster_path: Path,
    min_population: float,
) -> gpd.GeoDataFrame:
    """Sum WorldPop population per TAZ cell and drop cells below min_population."""
    with rasterio.open(raster_path) as src:
        raster_crs = src.crs
        nodata = src.nodata

    if raster_crs is None:
        raster_crs = config.CRS_WGS84

    grid_for_raster = grid_metric.to_crs(raster_crs)
    print(f"[WorldPop] Running zonal_stats on {len(grid_for_raster)} grid cells...")
    stats = zonal_stats(
        grid_for_raster,
        str(raster_path),
        stats=["sum"],
        nodata=nodata,
        all_touched=False,
    )

    zones = grid_metric.copy()
    zones["population"] = [
        float(s["sum"]) if s and s.get("sum") is not None and not np.isnan(s["sum"]) else 0.0
        for s in stats
    ]

    before_count = len(zones)
    zones = zones[zones["population"] >= min_population].copy()
    print(
        f"[WorldPop] Retained {len(zones)} / {before_count} TAZ cells "
        f"(>= {min_population:.0f} residents)."
    )

    if zones.empty:
        raise RuntimeError(
            "No TAZ cells met the minimum population threshold. "
            "Verify that the raster covers Sana'a, Yemen and check --min-pop."
        )

    # Sort deterministically north-to-south, west-to-east for stable TAZ IDs
    centroids = zones.geometry.centroid
    zones["_cx"] = centroids.x
    zones["_cy"] = centroids.y
    zones = zones.sort_values(by=["_cy", "_cx"], ascending=[False, True]).reset_index(drop=True)
    zones["zone_id"] = [f"TAZ_{i + 1:04d}" for i in range(len(zones))]
    zones["pop_density_km2"] = zones["population"] / zones["area_km2"]
    zones = zones.drop(columns=["_cx", "_cy"])
    return zones


def classify_poi_row(row: pd.Series) -> tuple[str, str, float]:
    """Return (poi_category, poi_type, attraction_weight) for a single POI record."""
    candidates: list[tuple[float, str, str]] = []

    def _clean_val(val: object) -> str | None:
        if val is None:
            return None
        if isinstance(val, float) and np.isnan(val):
            return None
        text = str(val).strip().lower()
        return text if text and text not in {"nan", "none", "no", "false"} else None

    amenity = _clean_val(row.get("amenity"))
    if amenity:
        w = config.POI_VALUE_WEIGHTS.get(amenity, config.DEFAULT_POI_WEIGHT)
        candidates.append((w, "amenity", amenity))

    landuse = _clean_val(row.get("landuse"))
    if landuse in {"commercial", "retail"}:
        w = config.POI_VALUE_WEIGHTS.get(landuse, 10.0)
        candidates.append((w, "landuse", landuse))

    tourism = _clean_val(row.get("tourism"))
    if tourism:
        w = config.POI_VALUE_WEIGHTS.get(tourism, config.DEFAULT_POI_WEIGHT)
        candidates.append((w, "tourism", tourism))

    office = _clean_val(row.get("office"))
    if office:
        w = config.POI_VALUE_WEIGHTS.get("office", 5.0)
        candidates.append((w, "office", office))

    shop = _clean_val(row.get("shop"))
    if shop:
        w = config.POI_VALUE_WEIGHTS.get("shop", config.DEFAULT_POI_WEIGHT)
        candidates.append((w, "shop", shop))

    # Support custom/Trufi POI category fields if present
    for fallback_col in ("poi_type", "category", "type"):
        val = _clean_val(row.get(fallback_col))
        if val:
            w = config.POI_VALUE_WEIGHTS.get(val, config.DEFAULT_POI_WEIGHT)
            candidates.append((w, fallback_col, val))

    # Respect an explicit numeric `weight` column if already present and valid (e.g., Trufi POIs)
    explicit_weight = row.get("weight")
    if explicit_weight is not None and _clean_val(row.get("source")) != "osm":
        try:
            w_val = float(explicit_weight)
            if not np.isnan(w_val) and w_val > 0:
                if candidates:
                    _, cat, ptype = max(candidates, key=lambda item: item[0])
                else:
                    cat, ptype = "custom", "custom"
                return cat, ptype, w_val
        except (TypeError, ValueError):
            pass

    if candidates:
        best_w, best_cat, best_type = max(candidates, key=lambda item: item[0])
        return best_cat, best_type, best_w

    return "other", "other", config.DEFAULT_POI_WEIGHT


def _extract_poi_name(row: pd.Series) -> str:
    """Extract the most readable name field from an OSM or Trufi POI row."""
    for col in ("name:en", "name", "name:ar", "title", "label"):
        val = row.get(col)
        if val is not None and not (isinstance(val, float) and np.isnan(val)):
            text = str(val).strip()
            if text and text.lower() not in {"nan", "none"}:
                return text
    return ""


def normalize_pois_gdf(raw_gdf: gpd.GeoDataFrame, source: str) -> gpd.GeoDataFrame:
    """Normalize POI geometries to WGS84 centroids and standardize attributes."""
    if raw_gdf.empty:
        return gpd.GeoDataFrame(
            columns=["name", "poi_category", "poi_type", "weight", "source", "geometry"],
            geometry="geometry",
            crs=config.CRS_WGS84,
        )

    gdf = raw_gdf.copy()
    if gdf.crs is None:
        gdf = gdf.set_crs(config.CRS_WGS84)

    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    if gdf.empty:
        return gpd.GeoDataFrame(
            columns=["name", "poi_category", "poi_type", "weight", "source", "geometry"],
            geometry="geometry",
            crs=config.CRS_WGS84,
        )

    # Convert polygons/lines to accurate centroids in metric CRS, then back to WGS84
    metric_geom = gdf.to_crs(config.CRS_METRIC).geometry
    centroids_metric = metric_geom.where(metric_geom.geom_type == "Point", metric_geom.centroid)
    points_wgs84 = gpd.GeoSeries(centroids_metric, crs=config.CRS_METRIC).to_crs(config.CRS_WGS84)

    categories: list[str] = []
    types: list[str] = []
    weights: list[float] = []
    names: list[str] = []

    for _, row in gdf.iterrows():
        cat, ptype, w = classify_poi_row(row)
        categories.append(cat)
        types.append(ptype)
        weights.append(w)
        names.append(_extract_poi_name(row))

    normalized = gpd.GeoDataFrame(
        {
            "name": names,
            "poi_category": categories,
            "poi_type": types,
            "weight": weights,
            "source": source,
        },
        geometry=points_wgs84.values,
        crs=config.CRS_WGS84,
    )
    return normalized.reset_index(drop=True)


def reweight_osm_pois(osm_pois: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Re-apply current config.POI_VALUE_WEIGHTS to cached OSM POIs."""
    if osm_pois.empty:
        return osm_pois
    updated = osm_pois.copy()
    new_weights: list[float] = []
    for _, row in updated.iterrows():
        cat = str(row.get("poi_category", "")).strip().lower()
        ptype = str(row.get("poi_type", "")).strip().lower()
        if cat == "office":
            w = config.POI_VALUE_WEIGHTS.get("office", 5.0)
        elif cat == "shop":
            w = config.POI_VALUE_WEIGHTS.get("shop", config.DEFAULT_POI_WEIGHT)
        elif cat == "landuse":
            w = config.POI_VALUE_WEIGHTS.get(ptype, 10.0)
        else:
            w = config.POI_VALUE_WEIGHTS.get(ptype, config.DEFAULT_POI_WEIGHT)
        new_weights.append(float(w))
    updated["weight"] = new_weights
    return updated


def load_or_fetch_pois(
    boundary_wgs84: gpd.GeoDataFrame,
    cache_path: Path,
    trufi_path: Path,
    force_refresh: bool = False,
    refresh_pois: bool = False,
) -> gpd.GeoDataFrame:
    """Load cached OSM POIs or download from Overpass, then merge optional trufi_pois.geojson."""
    must_fetch = force_refresh or refresh_pois or not cache_path.exists()
    osm_pois: gpd.GeoDataFrame | None = None

    if not must_fetch:
        print(f"[Cache] Loading OSM POIs from {cache_path}")
        cached = gpd.read_file(cache_path)
        if cached.crs is None:
            cached = cached.set_crs(config.CRS_WGS84)
        required_cols = {"name", "poi_category", "poi_type", "weight", "source"}
        if not required_cols.issubset(set(cached.columns)):
            osm_pois = normalize_pois_gdf(cached, source="osm")
        else:
            # Always re-apply current configured weights so config changes take effect on cached POIs
            osm_pois = reweight_osm_pois(cached)

        # Auto-augment cache if landuse commercial/retail polygons were not yet fetched
        has_landuse = (
            not osm_pois.empty
            and "poi_category" in osm_pois.columns
            and (osm_pois["poi_category"].astype(str).str.lower() == "landuse").any()
        )
        if not has_landuse:
            print("[OSM] Fetching landuse=['commercial', 'retail'] centroids to update POI cache...")
            polygon = boundary_wgs84.geometry.union_all()
            try:
                raw_lu = ox.features_from_polygon(
                    polygon, tags={"landuse": ["commercial", "retail"]}
                )
                lu_pois = normalize_pois_gdf(raw_lu, source="osm")
                if not lu_pois.empty:
                    osm_pois = gpd.GeoDataFrame(
                        pd.concat([osm_pois, lu_pois], ignore_index=True),
                        crs=config.CRS_WGS84,
                    )
                    print(f"[OSM] Added {len(lu_pois)} commercial/retail landuse centroids.")
            except Exception as exc:
                print(f"[OSM] Warning: landuse fetch returned no features or failed ({exc}).")
            # Persist updated weights + landuse centroids to cache
            osm_pois.to_file(cache_path, driver="GeoJSON")
            print(f"[Cache] Updated OSM POI cache at {cache_path} ({len(osm_pois)} POIs).")
    else:
        print("[OSM] Downloading POIs & commercial/retail landuse from OpenStreetMap (Overpass API)...")
        polygon = boundary_wgs84.geometry.union_all()
        try:
            raw_pois = ox.features_from_polygon(polygon, tags=config.OSM_POI_TAGS)
        except Exception as exc:
            print(f"[OSM] Warning: POI download returned no features or failed ({exc}).")
            raw_pois = gpd.GeoDataFrame(geometry=[], crs=config.CRS_WGS84)

        osm_pois = normalize_pois_gdf(raw_pois, source="osm")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        osm_pois.to_file(cache_path, driver="GeoJSON")
        print(f"[Cache] Saved {len(osm_pois)} OSM POIs to {cache_path}")

    pois = osm_pois.to_crs(config.CRS_WGS84)

    if trufi_path.exists():
        print(f"[POI] Optional Trufi POI file detected at {trufi_path}; merging...")
        raw_trufi = gpd.read_file(trufi_path)
        trufi_pois = normalize_pois_gdf(raw_trufi, source="trufi")
        if not trufi_pois.empty:
            pois = gpd.GeoDataFrame(
                pd.concat([pois, trufi_pois], ignore_index=True),
                crs=config.CRS_WGS84,
            )
            print(f"[POI] Merged {len(trufi_pois)} Trufi POIs (total POIs: {len(pois)}).")
    else:
        print(f"[POI] Optional Trufi POI file not found ({trufi_path}); using OSM POIs only.")

    return pois


def _geocode_single_anchor(
    anchor_spec: dict[str, object],
    boundary_wgs84: gpd.GeoDataFrame,
) -> dict[str, object]:
    """Dynamically resolve a civic anchor via OSMnx Nominatim polygon or Overpass name query.

    Projects the resolved geometry to EPSG:32638 and extracts the exact centroid.
    """
    boundary_metric_geom = boundary_wgs84.to_crs(config.CRS_METRIC).geometry.union_all()
    boundary_wgs_geom = boundary_wgs84.to_crs(config.CRS_WGS84).geometry.union_all()

    queries = [str(q) for q in anchor_spec.get("queries", [])]
    overpass_tags = dict(anchor_spec.get("overpass_tags", {}))
    overpass_names = [str(n).strip().lower() for n in anchor_spec.get("overpass_names", [])]

    resolved_metric_geom = None
    resolution_method = ""
    matched_query = ""
    source_geom_type = ""

    # Pass 1: Nominatim polygon lookup via osmnx.geocode_to_gdf()
    for query in queries:
        try:
            gdf = ox.geocode_to_gdf(query)
            if gdf.empty:
                continue
            geom_metric = gdf.to_crs(config.CRS_METRIC).geometry.iloc[0]
            if geom_metric.is_empty:
                continue
            area_km2 = geom_metric.area / 1e6
            # Reject overly coarse administrative polygons (> 5 km^2) or out-of-city matches
            if area_km2 <= 5.0 and geom_metric.intersects(boundary_metric_geom):
                resolved_metric_geom = geom_metric
                resolution_method = "nominatim_polygon"
                matched_query = query
                source_geom_type = geom_metric.geom_type
                break
        except Exception:
            continue

    # Pass 2: Overpass query by tag + name inside Sana'a boundary (preferred over coarse points)
    if resolved_metric_geom is None and overpass_tags and overpass_names:
        try:
            raw = ox.features_from_polygon(boundary_wgs_geom, tags=overpass_tags)
            if not raw.empty:
                name_cols = [c for c in ("name", "name:en", "name:ar") if c in raw.columns]
                matches: list[tuple[int, float, object, str]] = []
                for _, row in raw.iterrows():
                    geom = row.geometry
                    if geom is None or geom.is_empty:
                        continue
                    vals = [
                        str(row[c]).strip().lower()
                        for c in name_cols
                        if row.get(c) is not None and not (isinstance(row.get(c), float) and np.isnan(row.get(c)))
                    ]
                    if not vals:
                        continue
                    exact = any(v in overpass_names for v in vals)
                    partial = any(any(target in v for target in overpass_names) for v in vals)
                    if not (exact or partial):
                        continue
                    is_poly = geom.geom_type in {"Polygon", "MultiPolygon"}
                    # Rank: exact polygon (3) > exact point (2) > partial polygon (1) > partial point (0)
                    rank = (2 if exact else 0) + (1 if is_poly else 0)
                    geom_m = gpd.GeoSeries([geom], crs=config.CRS_WGS84).to_crs(config.CRS_METRIC).iloc[0]
                    matches.append((rank, geom_m.area, geom_m, vals[0]))

                if matches:
                    best_rank = max(m[0] for m in matches)
                    top_matches = [m for m in matches if m[0] == best_rank]
                    if any(m[2].geom_type in {"Polygon", "MultiPolygon"} for m in top_matches):
                        best = max(top_matches, key=lambda m: m[1])
                        resolved_metric_geom = best[2]
                        matched_query = best[3]
                        source_geom_type = best[2].geom_type
                    else:
                        # Combine co-located matching landmark nodes via metric centroid
                        pts_series = gpd.GeoSeries([m[2] for m in top_matches], crs=config.CRS_METRIC)
                        resolved_metric_geom = pts_series.union_all()
                        matched_query = top_matches[0][3]
                        source_geom_type = resolved_metric_geom.geom_type
                    resolution_method = "overpass_name"
        except Exception as exc:
            print(f"[Anchors] Overpass lookup for '{anchor_spec['short_name']}' failed ({exc}).")

    # Pass 3: Nominatim point fallback via osmnx.geocode()
    if resolved_metric_geom is None:
        for query in queries:
            try:
                lat, lon = ox.geocode(query)
                pt_m = (
                    gpd.GeoSeries([Point(lon, lat)], crs=config.CRS_WGS84)
                    .to_crs(config.CRS_METRIC)
                    .iloc[0]
                )
                if boundary_metric_geom.contains(pt_m):
                    resolved_metric_geom = pt_m
                    resolution_method = "nominatim_point"
                    matched_query = query
                    source_geom_type = "Point"
                    break
            except Exception:
                continue

    if resolved_metric_geom is None:
        raise RuntimeError(
            f"Could not dynamically geocode mandatory civic anchor '{anchor_spec['name']}' "
            f"using queries {queries}."
        )

    centroid_metric = resolved_metric_geom.centroid
    centroid_wgs84 = (
        gpd.GeoSeries([centroid_metric], crs=config.CRS_METRIC)
        .to_crs(config.CRS_WGS84)
        .iloc[0]
    )

    return {
        "anchor_id": str(anchor_spec["anchor_id"]),
        "name": str(anchor_spec["name"]),
        "short_name": str(anchor_spec["short_name"]),
        "poi_category": "civic_anchor",
        "poi_type": "civic_anchor",
        "weight": float(anchor_spec["weight"]),
        "min_lines": int(anchor_spec.get("min_lines", 1)),
        "resolution_method": resolution_method,
        "matched_query": matched_query,
        "source_geom_type": source_geom_type,
        "lat": round(float(centroid_wgs84.y), 6),
        "lon": round(float(centroid_wgs84.x), 6),
        "source": "mandatory_anchor",
        "geometry": centroid_wgs84,
    }


def load_or_geocode_civic_anchors(
    boundary_wgs84: gpd.GeoDataFrame,
    cache_path: Path,
    force_refresh: bool = False,
) -> gpd.GeoDataFrame:
    """Load cached civic anchors from data/civic_anchors.geojson or geocode them dynamically."""
    spec_by_id = {str(a["anchor_id"]): a for a in config.MANDATORY_ANCHORS}

    if cache_path.exists() and not force_refresh:
        print(f"[Cache] Loading civic anchors from {cache_path}")
        cached = gpd.read_file(cache_path)
        if cached.crs is None:
            cached = cached.set_crs(config.CRS_WGS84)
        cached_ids = set(cached.get("anchor_id", pd.Series(dtype=str)).astype(str))
        if set(spec_by_id.keys()).issubset(cached_ids):
            # Project to EPSG:32638 and ensure exact centroids + synced config weights/min_lines
            cached_metric = cached.to_crs(config.CRS_METRIC).copy()
            cached_metric["geometry"] = cached_metric.geometry.centroid
            centroids_wgs = cached_metric.to_crs(config.CRS_WGS84).geometry
            cached_metric["lat"] = np.round(centroids_wgs.y.to_numpy(), 6)
            cached_metric["lon"] = np.round(centroids_wgs.x.to_numpy(), 6)
            cached_metric["weight"] = cached_metric["anchor_id"].map(
                lambda aid: float(spec_by_id[str(aid)]["weight"])
            )
            cached_metric["min_lines"] = cached_metric["anchor_id"].map(
                lambda aid: int(spec_by_id[str(aid)].get("min_lines", 1))
            )
            return cached_metric

    print("[OSM] Dynamically geocoding mandatory civic anchors via OSMnx/Overpass...")
    records = [
        _geocode_single_anchor(spec, boundary_wgs84) for spec in config.MANDATORY_ANCHORS
    ]
    anchors_wgs84 = gpd.GeoDataFrame(records, geometry="geometry", crs=config.CRS_WGS84)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    anchors_wgs84.to_file(cache_path, driver="GeoJSON")
    print(f"[Cache] Saved {len(anchors_wgs84)} resolved civic anchors to {cache_path}")
    return anchors_wgs84.to_crs(config.CRS_METRIC)


def resolve_mandatory_anchor_zones(
    zones_metric: gpd.GeoDataFrame,
    anchors_metric: gpd.GeoDataFrame,
) -> list[dict[str, object]]:
    """Map each mandatory anchor (EPSG:32638) to its containing (or nearest) TAZ zone."""
    resolved: list[dict[str, object]] = []
    for _, anchor in anchors_metric.iterrows():
        pt = anchor.geometry
        hits = zones_metric[zones_metric.geometry.contains(pt)]
        if not hits.empty:
            z_row = hits.iloc[0]
            dist_m = 0.0
        else:
            dists = zones_metric.geometry.distance(pt)
            nearest_idx = int(dists.idxmin())
            z_row = zones_metric.loc[nearest_idx]
            dist_m = float(dists.loc[nearest_idx])

        resolved.append(
            {
                "anchor_id": str(anchor["anchor_id"]),
                "name": str(anchor["name"]),
                "short_name": str(anchor["short_name"]),
                "lat": float(anchor["lat"]),
                "lon": float(anchor["lon"]),
                "weight": float(anchor["weight"]),
                "min_lines": int(anchor["min_lines"]),
                "resolution_method": str(anchor.get("resolution_method", "cached")),
                "matched_query": str(anchor.get("matched_query", "")),
                "source_geom_type": str(anchor.get("source_geom_type", "Point")),
                "zone_id": str(z_row["zone_id"]),
                "match_distance_m": round(dist_m, 1),
                "zone_population": round(float(z_row["population"]), 1),
                "zone_poi_weight": round(float(z_row["poi_weight"]), 1),
            }
        )
    return resolved


def aggregate_pois_to_zones(
    zones_metric: gpd.GeoDataFrame,
    pois_wgs84: gpd.GeoDataFrame,
    anchors_metric: gpd.GeoDataFrame | None = None,
) -> gpd.GeoDataFrame:
    """Spatially join POIs + mandatory civic anchors (EPSG:32638) to TAZ zones."""
    zones = zones_metric.copy()

    poi_parts: list[gpd.GeoDataFrame] = []
    if not pois_wgs84.empty:
        poi_parts.append(
            pois_wgs84.to_crs(config.CRS_METRIC)[["name", "poi_type", "weight", "geometry"]]
        )
    if anchors_metric is not None and not anchors_metric.empty:
        poi_parts.append(anchors_metric[["name", "poi_type", "weight", "geometry"]])

    if not poi_parts:
        zones["poi_count"] = 0
        zones["poi_weight"] = 0.0
        zones["top_poi"] = zones["zone_id"]
        return zones

    pois_metric = gpd.GeoDataFrame(
        pd.concat(poi_parts, ignore_index=True),
        crs=config.CRS_METRIC,
    )
    joined = gpd.sjoin(
        pois_metric,
        zones[["zone_id", "geometry"]],
        how="inner",
        predicate="within",
    )

    # Guarantee every mandatory anchor contributes its weight even if sitting on a zone edge
    if anchors_metric is not None and not anchors_metric.empty:
        anchor_names = set(anchors_metric["name"].astype(str))
        matched_anchor_names = set(joined["name"].astype(str)) & anchor_names
        missing_anchors = anchors_metric[~anchors_metric["name"].astype(str).isin(matched_anchor_names)]
        if not missing_anchors.empty:
            fallback_rows = []
            for _, a_row in missing_anchors.iterrows():
                nearest_idx = int(zones.geometry.distance(a_row.geometry).idxmin())
                fallback_rows.append(
                    {
                        "name": a_row["name"],
                        "poi_type": a_row["poi_type"],
                        "weight": a_row["weight"],
                        "geometry": a_row.geometry,
                        "zone_id": zones.loc[nearest_idx, "zone_id"],
                    }
                )
            joined = pd.concat([joined, gpd.GeoDataFrame(fallback_rows, crs=config.CRS_METRIC)], ignore_index=True)

    if joined.empty:
        zones["poi_count"] = 0
        zones["poi_weight"] = 0.0
        zones["top_poi"] = zones["zone_id"]
        return zones

    agg = (
        joined.groupby("zone_id")
        .agg(poi_count=("weight", "size"), poi_weight=("weight", "sum"))
        .reset_index()
    )

    # Identify top named POI per zone (highest weight, preferring non-empty names)
    joined = joined.copy()
    joined["_has_name"] = joined["name"].fillna("").str.strip().ne("")
    top_poi_rows = (
        joined.sort_values(by=["weight", "_has_name"], ascending=[False, False])
        .drop_duplicates(subset=["zone_id"])
    )
    top_poi_map: dict[str, str] = {}
    for _, row in top_poi_rows.iterrows():
        label = str(row["name"]).strip()
        if not label:
            label = f"{str(row['poi_type']).replace('_', ' ').title()} ({row['zone_id']})"
        top_poi_map[row["zone_id"]] = label

    zones = zones.merge(agg, on="zone_id", how="left")
    zones["poi_count"] = zones["poi_count"].fillna(0).astype(int)
    zones["poi_weight"] = zones["poi_weight"].fillna(0.0).astype(float)
    zones["top_poi"] = zones["zone_id"].map(top_poi_map).fillna(zones["zone_id"])
    return zones


def ensure_edge_travel_times(G: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """Ensure every edge in the graph has numeric speed_kph and travel_time (seconds)."""
    sample_edge = next(iter(G.edges(data=True)), None)
    has_tt = sample_edge is not None and "travel_time" in sample_edge[2]
    if not has_tt:
        G = ox.routing.add_edge_speeds(
            G,
            hwy_speeds=config.DEFAULT_HIGHWAY_SPEEDS_KPH,
            fallback=config.FALLBACK_ROAD_SPEED_KPH,
        )
        G = ox.routing.add_edge_travel_times(G)
    else:
        # Coerce cached string attributes back to floats if needed
        for _, _, data in G.edges(data=True):
            if "travel_time" in data:
                data["travel_time"] = float(data["travel_time"])
            if "length" in data:
                data["length"] = float(data["length"])
    return G


def load_or_fetch_road_graph(
    boundary_wgs84: gpd.GeoDataFrame,
    cache_path: Path,
    force_refresh: bool = False,
) -> nx.MultiDiGraph:
    """Load cached OSM drive graph or download it from OpenStreetMap."""
    if cache_path.exists() and not force_refresh:
        print(f"[Cache] Loading road graph from {cache_path}")
        G = ox.load_graphml(cache_path)
        return ensure_edge_travel_times(G)

    print("[OSM] Downloading Sana'a drivable road network (this may take 1-2 minutes)...")
    # Slight 500 m buffer in metric CRS avoids artificial boundary dead-ends
    buffered_poly = (
        boundary_wgs84.to_crs(config.CRS_METRIC)
        .geometry.buffer(500.0)
        .to_crs(config.CRS_WGS84)
        .union_all()
    )
    G = ox.graph_from_polygon(buffered_poly, network_type="drive", simplify=True)
    G = ensure_edge_travel_times(G)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    ox.save_graphml(G, cache_path)
    print(
        f"[Cache] Saved road graph ({G.number_of_nodes()} nodes, "
        f"{G.number_of_edges()} edges) to {cache_path}"
    )
    return G


def compute_travel_time_matrix(
    zones_metric: gpd.GeoDataFrame,
    G: nx.MultiDiGraph,
    access_penalty_min: float,
) -> tuple[np.ndarray, list[int]]:
    """Compute shortest-path travel time matrix (minutes) between zone centroid nearest nodes."""
    # Restrict to largest strongly connected component so all zone pairs are mutually reachable
    scc_nodes = max(nx.strongly_connected_components(G), key=len)
    G_scc = G.subgraph(scc_nodes).copy()
    print(
        f"[Network] Using largest strongly connected component: "
        f"{G_scc.number_of_nodes()} nodes, {G_scc.number_of_edges()} edges."
    )

    # Project graph to EPSG:32638 for accurate metric nearest-node lookup
    G_proj = ox.project_graph(G_scc, to_crs=config.CRS_METRIC)
    centroids = zones_metric.geometry.centroid
    nearest_nodes = ox.distance.nearest_nodes(
        G_proj,
        X=centroids.x.to_numpy(),
        Y=centroids.y.to_numpy(),
    )
    nearest_nodes_list = [int(n) for n in nearest_nodes]

    # Precompute shortest-path travel times from each unique snapped origin node
    unique_nodes = sorted(set(nearest_nodes_list))
    print(
        f"[Network] Computing shortest-path travel times across "
        f"{len(unique_nodes)} unique zone nodes..."
    )
    node_to_lengths: dict[int, dict[int, float]] = {}
    for src_node in unique_nodes:
        node_to_lengths[src_node] = nx.single_source_dijkstra_path_length(
            G_scc,
            source=src_node,
            weight="travel_time",
        )

    n_zones = len(nearest_nodes_list)
    tt_matrix_min = np.full((n_zones, n_zones), np.inf, dtype=np.float64)
    for i, u in enumerate(nearest_nodes_list):
        lengths_u = node_to_lengths[u]
        for j, v in enumerate(nearest_nodes_list):
            if i == j:
                tt_matrix_min[i, j] = 0.0
            else:
                sec = lengths_u.get(v)
                if sec is not None:
                    tt_matrix_min[i, j] = (sec / 60.0) + access_penalty_min

    return tt_matrix_min, nearest_nodes_list


def compute_blended_attraction_score(zones_metric: gpd.GeoDataFrame) -> np.ndarray:
    """Blend normalized POI weight (70%) and normalized population (30%) for mixed-use attraction.

    Ensures dense neighborhoods attract trips even where OSM POI mapping is sparse,
    while preserving strong pull from universities, marketplaces, and commercial/retail zones.
    """
    poi_vals = zones_metric["poi_weight"].to_numpy(dtype=np.float64)
    pop_vals = zones_metric["population"].to_numpy(dtype=np.float64)

    max_poi = float(poi_vals.max()) if len(poi_vals) else 0.0
    max_pop = float(pop_vals.max()) if len(pop_vals) else 0.0

    norm_poi = poi_vals / max_poi if max_poi > 0 else np.zeros_like(poi_vals)
    norm_pop = pop_vals / max_pop if max_pop > 0 else np.zeros_like(pop_vals)

    return (
        config.ATTRACTION_POI_BLEND * norm_poi
        + config.ATTRACTION_POP_BLEND * norm_pop
    )


def run_production_constrained_gravity(
    zones_metric: gpd.GeoDataFrame,
    tt_matrix_min: np.ndarray,
    trips_per_person: float,
    beta: float,
    min_daily_trips: float,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Run production-constrained gravity model and return filtered OD DataFrame + zone totals.

    Formula (interzonal pairs i != j):
        P_i  = population_i * trips_per_person
        A_j  = 0.7 * norm(poi_weight_j) + 0.3 * norm(population_j)
        W_ij = A_j * exp(-beta * t_ij)
        T_ij = P_i * W_ij / sum_{k != i} W_ik
    """
    populations = zones_metric["population"].to_numpy(dtype=np.float64)
    productions = populations * trips_per_person
    attraction_score = compute_blended_attraction_score(zones_metric)

    if attraction_score.sum() <= 0:
        print(
            "[Gravity] Warning: Total blended attraction is 0 across all zones; "
            "falling back to uniform attraction."
        )
        attraction_score = np.ones_like(populations)

    # Impedance matrix exp(-beta * t_ij), zeroing diagonal (interzonal corridors) and infinities
    with np.errstate(over="ignore", under="ignore"):
        impedance = np.where(np.isfinite(tt_matrix_min), np.exp(-beta * tt_matrix_min), 0.0)
    np.fill_diagonal(impedance, 0.0)

    weighted = impedance * attraction_score[np.newaxis, :]
    row_sums = weighted.sum(axis=1, keepdims=True)

    # Guard against rows where denominator could be zero (e.g., only 1 active zone)
    probabilities = np.divide(
        weighted,
        row_sums,
        out=np.zeros_like(weighted),
        where=row_sums > 0,
    )
    od_matrix = productions[:, np.newaxis] * probabilities
    total_attracted = od_matrix.sum(axis=0)

    # Compute Euclidean distances and WGS84 centroids for output metadata
    centroids_metric = zones_metric.geometry.centroid
    cx = centroids_metric.x.to_numpy(dtype=np.float64)
    cy = centroids_metric.y.to_numpy(dtype=np.float64)
    dist_km_matrix = np.hypot(cx[:, None] - cx[None, :], cy[:, None] - cy[None, :]) / 1000.0

    centroids_wgs84 = gpd.GeoSeries(centroids_metric, crs=config.CRS_METRIC).to_crs(config.CRS_WGS84)
    lons = centroids_wgs84.x.to_numpy(dtype=np.float64)
    lats = centroids_wgs84.y.to_numpy(dtype=np.float64)
    zone_ids = zones_metric["zone_id"].to_numpy()

    # Filter pairs meeting minimum daily trips threshold
    origin_idx, dest_idx = np.where(od_matrix >= min_daily_trips)
    od_df = pd.DataFrame(
        {
            "origin_id": zone_ids[origin_idx],
            "dest_id": zone_ids[dest_idx],
            "daily_trips": np.round(od_matrix[origin_idx, dest_idx], 2),
            "travel_time_min": np.round(tt_matrix_min[origin_idx, dest_idx], 2),
            "distance_km": np.round(dist_km_matrix[origin_idx, dest_idx], 3),
            "origin_lon": np.round(lons[origin_idx], 6),
            "origin_lat": np.round(lats[origin_idx], 6),
            "dest_lon": np.round(lons[dest_idx], 6),
            "dest_lat": np.round(lats[dest_idx], 6),
        }
    )
    od_df = od_df.sort_values(by="daily_trips", ascending=False).reset_index(drop=True)
    return od_df, productions, total_attracted, attraction_score


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 1: Build Sana'a TAZ zones and synthetic gravity OD matrix."
    )
    parser.add_argument(
        "--raster",
        type=Path,
        default=config.WORLDPOP_RASTER_PATH,
        help="Path to WorldPop Yemen GeoTIFF (default: data/yem_ppp_2020_UNadj.tif)",
    )
    parser.add_argument(
        "--trips-per-person",
        type=float,
        default=config.TRIPS_PER_PERSON,
        help=f"Daily trip generation rate per person (default: {config.TRIPS_PER_PERSON})",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=config.BETA,
        help=f"Gravity model decay parameter beta per minute (default: {config.BETA})",
    )
    parser.add_argument(
        "--grid-size",
        type=float,
        default=config.GRID_SIZE_M,
        help=f"TAZ square grid cell size in meters (default: {config.GRID_SIZE_M})",
    )
    parser.add_argument(
        "--min-pop",
        type=float,
        default=config.MIN_POPULATION,
        help=f"Minimum residents per TAZ cell (default: {config.MIN_POPULATION})",
    )
    parser.add_argument(
        "--access-penalty",
        type=float,
        default=config.ACCESS_PENALTY_MIN,
        help=f"Access/egress penalty in minutes (default: {config.ACCESS_PENALTY_MIN})",
    )
    parser.add_argument(
        "--min-trips",
        type=float,
        default=config.MIN_DAILY_TRIPS,
        help=f"Minimum daily trips to retain an OD pair (default: {config.MIN_DAILY_TRIPS})",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=config.DATA_DIR,
        help="Directory for cached OSM data and optional trufi_pois.geojson",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.OUTPUTS_DIR,
        help="Directory for exported GeoJSON and CSV outputs",
    )
    parser.add_argument(
        "--refresh-pois",
        action="store_true",
        help="Re-download OSM POIs & commercial/retail landuse without refreshing road graph",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Re-download OSM boundary, road graph, and POIs even if cached",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if not args.raster.exists():
        print_missing_raster_instructions(args.raster)
        return 1

    args.data_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    boundary_cache = args.data_dir / config.BOUNDARY_CACHE_PATH.name
    graph_cache = args.data_dir / config.ROAD_GRAPH_CACHE_PATH.name
    pois_cache = args.data_dir / config.OSM_POIS_CACHE_PATH.name
    anchors_cache = args.data_dir / config.CIVIC_ANCHORS_CACHE_PATH.name
    trufi_path = args.data_dir / config.OPTIONAL_TRUFI_POIS_PATH.name

    zones_out = args.output_dir / config.ZONES_OUTPUT_PATH.name
    od_out = args.output_dir / config.OD_MATRIX_OUTPUT_PATH.name
    anchors_out = args.output_dir / config.MANDATORY_ANCHORS_OUTPUT_PATH.name

    # 1. Administrative boundary & 1 km TAZ grid
    boundary_wgs84 = load_or_fetch_boundary(
        cache_path=boundary_cache,
        place_queries=config.PLACE_QUERIES,
        force_refresh=args.force_refresh,
    )
    grid_metric = build_taz_grid(boundary_wgs84, grid_size_m=args.grid_size)

    # 2. WorldPop population zonal statistics
    zones_metric = compute_population_zonal_stats(
        grid_metric=grid_metric,
        raster_path=args.raster,
        min_population=args.min_pop,
    )

    # 3. OSM (+ optional Trufi) POIs + mandatory civic anchors (projected to EPSG:32638)
    pois_wgs84 = load_or_fetch_pois(
        boundary_wgs84=boundary_wgs84,
        cache_path=pois_cache,
        trufi_path=trufi_path,
        force_refresh=args.force_refresh,
        refresh_pois=args.refresh_pois,
    )
    anchors_metric = load_or_geocode_civic_anchors(
        boundary_wgs84=boundary_wgs84,
        cache_path=anchors_cache,
        force_refresh=args.force_refresh,
    )
    zones_metric = aggregate_pois_to_zones(zones_metric, pois_wgs84, anchors_metric=anchors_metric)
    anchor_records = resolve_mandatory_anchor_zones(zones_metric, anchors_metric)
    print(f"[Anchors] Injected {len(anchor_records)} dynamically geocoded civic anchors (weight=50.0 each):")
    for rec in anchor_records:
        print(
            f"  - {rec['name']} -> {rec['zone_id']} "
            f"@ ({rec['lat']:.5f}, {rec['lon']:.5f}) "
            f"[{rec['resolution_method']}: {rec['source_geom_type']}] "
            f"(pop={rec['zone_population']:,.0f}, poi_weight={rec['zone_poi_weight']:,.1f})"
        )

    # 4. Road network & shortest-path travel time matrix
    G = load_or_fetch_road_graph(
        boundary_wgs84=boundary_wgs84,
        cache_path=graph_cache,
        force_refresh=args.force_refresh,
    )
    tt_matrix_min, nearest_nodes = compute_travel_time_matrix(
        zones_metric=zones_metric,
        G=G,
        access_penalty_min=args.access_penalty,
    )

    # 5. Production-constrained gravity model (with 70/30 POI-population blended attraction)
    od_df, productions, attractions, attraction_score = run_production_constrained_gravity(
        zones_metric=zones_metric,
        tt_matrix_min=tt_matrix_min,
        trips_per_person=args.trips_per_person,
        beta=args.beta,
        min_daily_trips=args.min_trips,
    )

    # Attach summary attributes and WGS84 centroids to zones GeoDataFrame
    centroids_wgs84 = gpd.GeoSeries(
        zones_metric.geometry.centroid, crs=config.CRS_METRIC
    ).to_crs(config.CRS_WGS84)
    zones_metric["attraction_score"] = np.round(attraction_score, 4)
    zones_metric["productions"] = np.round(productions, 2)
    zones_metric["attractions"] = np.round(attractions, 2)
    zones_metric["centroid_lon"] = np.round(centroids_wgs84.x.to_numpy(), 6)
    zones_metric["centroid_lat"] = np.round(centroids_wgs84.y.to_numpy(), 6)
    zones_metric["nearest_node"] = nearest_nodes

    zones_wgs84 = zones_metric.to_crs(config.CRS_WGS84)
    zones_wgs84.to_file(zones_out, driver="GeoJSON")
    od_df.to_csv(od_out, index=False)
    anchors_out.write_text(json.dumps(anchor_records, indent=2, ensure_ascii=False), encoding="utf-8")

    # 6. Terminal Summary Metrics
    zone_label_map = dict(zip(zones_wgs84["zone_id"], zones_wgs84["top_poi"]))
    total_pop = float(zones_wgs84["population"].sum())
    total_trips_generated = float(productions.sum())
    total_trips_retained = float(od_df["daily_trips"].sum())

    print("\n" + "=" * 78)
    print("STAGE 1 SUMMARY: SANA'A OD DEMAND MATRIX")
    print("=" * 78)
    print(f"Total TAZ zones retained   : {len(zones_wgs84):,}")
    print(f"Total population captured  : {total_pop:,.0f}")
    print(
        f"Total POIs mapped          : {len(pois_wgs84) + len(anchor_records):,} "
        f"(incl. {len(anchor_records)} civic anchors; sum weight: {zones_wgs84['poi_weight'].sum():,.1f})"
    )
    print(f"Total daily trips modeled  : {total_trips_generated:,.0f} (rate={args.trips_per_person}, beta={args.beta})")
    print(
        f"OD pairs exported (>= {args.min_trips:g})  : {len(od_df):,} "
        f"({total_trips_retained:,.0f} daily trips, "
        f"{100.0 * total_trips_retained / max(total_trips_generated, 1.0):.1f}% of modeled trips)"
    )
    print(f"Saved zones GeoJSON        : {zones_out}")
    print(f"Saved OD matrix CSV        : {od_out}")
    print(f"Saved mandatory anchors    : {anchors_out}")

    print("\nTop 10 OD Demand Pairs:")
    print(f"{'Rank':<5} {'Origin':<10} {'Dest':<10} {'Trips/Day':>11} {'Time(m)':>8}  {'Origin -> Destination Hub'}")
    print("-" * 78)
    for rank, (_, row) in enumerate(od_df.head(10).iterrows(), start=1):
        o_lbl = str(zone_label_map.get(row["origin_id"], row["origin_id"]))[:22]
        d_lbl = str(zone_label_map.get(row["dest_id"], row["dest_id"]))[:22]
        print(
            f"{rank:<5} {row['origin_id']:<10} {row['dest_id']:<10} "
            f"{row['daily_trips']:>11,.1f} {row['travel_time_min']:>8.1f}  {o_lbl} -> {d_lbl}"
        )
    print("=" * 78 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
