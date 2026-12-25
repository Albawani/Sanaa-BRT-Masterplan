#!/usr/bin/env python3
"""Stage 2: Visualize Sana'a population density, POI hubs, and top OD demand corridors.

Inputs:
    - outputs/sanaa_zones.geojson
    - outputs/sanaa_od_matrix.csv
Output:
    - outputs/sanaa_demand_map.html
"""

from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import branca.colormap as cm
import folium
import geopandas as gpd
import numpy as np
import pandas as pd

from src import config


def build_curved_arc(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    curvature: float = 0.14,
    n_points: int = 16,
) -> list[tuple[float, float]]:
    """Return a smooth quadratic Bezier arc in (lat, lon) so bidirectional pairs stay legible."""
    mid_lat = 0.5 * (lat1 + lat2)
    mid_lon = 0.5 * (lon1 + lon2)
    d_lat = lat2 - lat1
    d_lon = lon2 - lon1

    # Perpendicular offset (consistent handedness separates A->B from B->A)
    ctrl_lat = mid_lat - d_lon * curvature
    ctrl_lon = mid_lon + d_lat * curvature

    t = np.linspace(0.0, 1.0, n_points)
    lats = ((1.0 - t) ** 2) * lat1 + 2.0 * (1.0 - t) * t * ctrl_lat + (t**2) * lat2
    lons = ((1.0 - t) ** 2) * lon1 + 2.0 * (1.0 - t) * t * ctrl_lon + (t**2) * lon2
    return list(zip(lats.tolist(), lons.tolist()))


def create_demand_map(
    zones_gdf: gpd.GeoDataFrame,
    od_df: pd.DataFrame,
    top_corridors: int = config.TOP_OD_CORRIDORS,
    top_hubs: int = config.TOP_ATTRACTION_HUBS,
) -> folium.Map:
    """Create a dark-mode interactive Folium map with toggleable demand layers."""
    zones = zones_gdf.to_crs(config.CRS_WGS84).copy()

    # Determine map center
    if "centroid_lat" in zones.columns and "centroid_lon" in zones.columns:
        center_lat = float(zones["centroid_lat"].mean())
        center_lon = float(zones["centroid_lon"].mean())
    else:
        centroids = zones.to_crs(config.CRS_METRIC).geometry.centroid.to_crs(config.CRS_WGS84)
        zones["centroid_lon"] = centroids.x
        zones["centroid_lat"] = centroids.y
        center_lat = float(centroids.y.mean())
        center_lon = float(centroids.x.mean())

    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=12,
        tiles=None,
        control_scale=True,
    )
    # Optional secondary dark basemap (added first with show=False)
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

    # ------------------------------------------------------------------
    # Layer 1: Population Density Choropleth
    # ------------------------------------------------------------------
    density_vals = zones["pop_density_km2"].fillna(0.0).astype(float)
    vmax_density = float(np.percentile(density_vals, 95)) if len(density_vals) else 1000.0
    vmax_density = max(vmax_density, float(density_vals.max()) if len(density_vals) else 1000.0, 1.0)
    vmin_density = float(density_vals.min()) if len(density_vals) else 0.0
    if vmin_density >= vmax_density:
        vmin_density = 0.0

    density_cmap = cm.LinearColormap(
        colors=["#fef3c7", "#fdba74", "#f97316", "#dc2626", "#7f1d1d"],
        vmin=vmin_density,
        vmax=vmax_density,
        caption="Population Density (residents / km²)",
    )
    density_cmap.add_to(m)

    # Prepare clean rounded display fields for GeoJson tooltips
    zones_display = zones.copy()
    zones_display["population_fmt"] = zones_display["population"].map(lambda v: f"{v:,.0f}")
    zones_display["density_fmt"] = zones_display["pop_density_km2"].map(lambda v: f"{v:,.0f} /km²")
    zones_display["poi_weight_fmt"] = zones_display["poi_weight"].map(lambda v: f"{v:,.1f}")
    zones_display["productions_fmt"] = zones_display.get(
        "productions", pd.Series(0.0, index=zones_display.index)
    ).map(lambda v: f"{v:,.0f}")
    zones_display["attractions_fmt"] = zones_display.get(
        "attractions", pd.Series(0.0, index=zones_display.index)
    ).map(lambda v: f"{v:,.0f}")

    pop_layer = folium.FeatureGroup(name="Population Density (TAZ Grid)", show=True)
    folium.GeoJson(
        zones_display[
            [
                "zone_id",
                "top_poi",
                "pop_density_km2",
                "population_fmt",
                "density_fmt",
                "poi_count",
                "poi_weight_fmt",
                "productions_fmt",
                "attractions_fmt",
                "geometry",
            ]
        ],
        style_function=lambda feat: {
            "fillColor": density_cmap(
                min(max(float(feat["properties"]["pop_density_km2"]), vmin_density), vmax_density)
            ),
            "color": "#64748b",
            "weight": 0.5,
            "fillOpacity": 0.45,
        },
        highlight_function=lambda _: {
            "weight": 2.0,
            "color": "#0f172a",
            "fillOpacity": 0.65,
        },
        tooltip=folium.GeoJsonTooltip(
            fields=[
                "zone_id",
                "top_poi",
                "population_fmt",
                "density_fmt",
                "poi_count",
                "poi_weight_fmt",
                "productions_fmt",
                "attractions_fmt",
            ],
            aliases=[
                "Zone ID:",
                "Top Hub:",
                "Population:",
                "Density:",
                "POIs:",
                "POI Weight:",
                "Daily Productions:",
                "Daily Attractions:",
            ],
            sticky=True,
            style=(
                "background-color: rgba(15, 23, 42, 0.92); color: #f8fafc; "
                "border: 1px solid #475569; border-radius: 6px; padding: 8px; "
                "font-family: sans-serif; font-size: 12px;"
            ),
        ),
    ).add_to(pop_layer)
    pop_layer.add_to(m)

    # ------------------------------------------------------------------
    # Layer 2: Top N OD Demand Corridors
    # ------------------------------------------------------------------
    zone_label_map = dict(zip(zones["zone_id"], zones["top_poi"]))
    corridors_layer = folium.FeatureGroup(
        name=f"Top {top_corridors} OD Demand Corridors", show=True
    )

    top_od = od_df.sort_values(by="daily_trips", ascending=False).head(top_corridors).copy()
    if not top_od.empty:
        min_trips = float(top_od["daily_trips"].min())
        max_trips = float(top_od["daily_trips"].max())
        trip_span = max(max_trips - min_trips, 1e-6)

        od_cmap = cm.LinearColormap(
            colors=["#0284c7", "#4f46e5", "#c026d3", "#be123c"],
            vmin=min_trips,
            vmax=max(max_trips, min_trips + 1.0),
            caption="Top OD Corridor Volume (daily trips)",
        )
        od_cmap.add_to(m)

        # Draw lowest first so highest-demand corridors sit on top
        for rank_rev, (_, row) in enumerate(
            top_od.iloc[::-1].iterrows(), start=1
        ):
            rank = len(top_od) - rank_rev + 1
            trips = float(row["daily_trips"])
            norm = (trips - min_trips) / trip_span
            weight = 1.6 + norm * 6.8
            color = od_cmap(trips)

            arc_coords = build_curved_arc(
                float(row["origin_lat"]),
                float(row["origin_lon"]),
                float(row["dest_lat"]),
                float(row["dest_lon"]),
            )
            o_name = html.escape(str(zone_label_map.get(row["origin_id"], row["origin_id"])))
            d_name = html.escape(str(zone_label_map.get(row["dest_id"], row["dest_id"])))

            popup_html = (
                f"<div style='font-family:sans-serif;min-width:220px;'>"
                f"<b>OD Corridor #{rank}</b><br>"
                f"<b>Origin:</b> {o_name} ({row['origin_id']})<br>"
                f"<b>Destination:</b> {d_name} ({row['dest_id']})<br>"
                f"<b>Daily Trips:</b> {trips:,.1f}<br>"
                f"<b>Est. Road Time:</b> {float(row['travel_time_min']):.1f} min<br>"
                f"<b>Straight-Line Distance:</b> {float(row.get('distance_km', 0.0)):.2f} km"
                f"</div>"
            )
            tooltip_txt = (
                f"#{rank}: {row['origin_id']} → {row['dest_id']} | "
                f"{trips:,.0f} trips/day ({float(row['travel_time_min']):.1f} min)"
            )
            folium.PolyLine(
                locations=arc_coords,
                color=color,
                weight=weight,
                opacity=0.82,
                tooltip=tooltip_txt,
                popup=folium.Popup(popup_html, max_width=320),
            ).add_to(corridors_layer)

    corridors_layer.add_to(m)

    # ------------------------------------------------------------------
    # Layer 3: Top N Attraction Hubs
    # ------------------------------------------------------------------
    hubs_layer = folium.FeatureGroup(name=f"Top {top_hubs} Attraction Hubs", show=True)
    hub_candidates = zones[zones["poi_weight"] > 0].sort_values(
        by=["poi_weight", "attractions"] if "attractions" in zones.columns else ["poi_weight"],
        ascending=False,
    ).head(top_hubs)

    if not hub_candidates.empty:
        max_w = float(hub_candidates["poi_weight"].max())
        min_w = float(hub_candidates["poi_weight"].min())
        w_span = max(max_w - min_w, 1e-6)

        for rank, (_, row) in enumerate(hub_candidates.iterrows(), start=1):
            w = float(row["poi_weight"])
            radius = 6.0 + ((w - min_w) / w_span) * 11.0
            hub_name = html.escape(str(row["top_poi"]))
            attracted = float(row.get("attractions", 0.0))

            popup_html = (
                f"<div style='font-family:sans-serif;min-width:210px;'>"
                f"<b>Attraction Hub #{rank}: {hub_name}</b><br>"
                f"<b>Zone:</b> {row['zone_id']}<br>"
                f"<b>POI Count:</b> {int(row['poi_count']):,}<br>"
                f"<b>Attraction Weight:</b> {w:,.1f}<br>"
                f"<b>Daily Attracted Trips:</b> {attracted:,.0f}<br>"
                f"<b>Zone Population:</b> {float(row['population']):,.0f}"
                f"</div>"
            )
            folium.CircleMarker(
                location=[float(row["centroid_lat"]), float(row["centroid_lon"])],
                radius=radius,
                color="#0f172a",
                weight=1.6,
                fill=True,
                fill_color="#0284c7",
                fill_opacity=0.88,
                tooltip=f"Hub #{rank}: {row['top_poi']} (weight {w:,.1f})",
                popup=folium.Popup(popup_html, max_width=300),
            ).add_to(hubs_layer)

    hubs_layer.add_to(m)

    # ------------------------------------------------------------------
    # Floating Header Card & Layer Control
    # ------------------------------------------------------------------
    total_pop = float(zones["population"].sum())
    total_od_trips = float(od_df["daily_trips"].sum()) if not od_df.empty else 0.0
    title_html = f"""
    <div style="
        position: fixed;
        top: 14px;
        left: 54px;
        z-index: 9999;
        background: rgba(15, 23, 42, 0.90);
        color: #f8fafc;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 10px 14px;
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.45);
        max-width: 340px;
    ">
      <div style="font-size: 14px; font-weight: 700; letter-spacing: 0.2px;">
        Sana'a Synthetic Transit Demand Map
      </div>
      <div style="font-size: 11px; color: #cbd5e1; margin-top: 4px; line-height: 1.45;">
        Zones: <b>{len(zones):,}</b> &nbsp;|&nbsp; Pop: <b>{total_pop:,.0f}</b><br>
        OD Pairs Shown: <b>{len(top_od)}</b> &nbsp;|&nbsp; Matrix Trips: <b>{total_od_trips:,.0f}/day</b>
      </div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(title_html))
    folium.LayerControl(collapsed=False).add_to(m)

    # Fit bounds cleanly to Sana'a zones
    minx, miny, maxx, maxy = zones.total_bounds
    m.fit_bounds([[miny, minx], [maxy, maxx]])
    return m


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 2: Render interactive dark-mode Sana'a OD demand map."
    )
    parser.add_argument(
        "--zones",
        type=Path,
        default=config.ZONES_OUTPUT_PATH,
        help="Path to sanaa_zones.geojson (default: outputs/sanaa_zones.geojson)",
    )
    parser.add_argument(
        "--od-matrix",
        type=Path,
        default=config.OD_MATRIX_OUTPUT_PATH,
        help="Path to sanaa_od_matrix.csv (default: outputs/sanaa_od_matrix.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=config.DEMAND_MAP_OUTPUT_PATH,
        help="Output HTML map path (default: outputs/sanaa_demand_map.html)",
    )
    parser.add_argument(
        "--top-corridors",
        type=int,
        default=config.TOP_OD_CORRIDORS,
        help=f"Number of top OD corridors to draw (default: {config.TOP_OD_CORRIDORS})",
    )
    parser.add_argument(
        "--top-hubs",
        type=int,
        default=config.TOP_ATTRACTION_HUBS,
        help=f"Number of top POI attraction hubs to draw (default: {config.TOP_ATTRACTION_HUBS})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    missing = [p for p in (args.zones, args.od_matrix) if not p.exists()]
    if missing:
        print("Error: Required Stage 1 output files are missing:")
        for p in missing:
            print(f"  - {p}")
        print("Run `python src/01_build_od_matrix.py` first.")
        return 1

    zones_gdf = gpd.read_file(args.zones)
    od_df = pd.read_csv(args.od_matrix)

    demand_map = create_demand_map(
        zones_gdf=zones_gdf,
        od_df=od_df,
        top_corridors=args.top_corridors,
        top_hubs=args.top_hubs,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    demand_map.save(str(args.output))

    top_od_count = min(args.top_corridors, len(od_df))
    top_od_trips = float(od_df.nlargest(top_od_count, "daily_trips")["daily_trips"].sum()) if top_od_count else 0.0
    total_od_trips = float(od_df["daily_trips"].sum()) if not od_df.empty else 0.0

    print("\n" + "=" * 78)
    print("STAGE 2 SUMMARY: DEMAND CORRIDOR VISUALIZATION")
    print("=" * 78)
    print(f"TAZ zones rendered         : {len(zones_gdf):,}")
    print(f"Total population displayed : {zones_gdf['population'].sum():,.0f}")
    print(
        f"Top {top_od_count} OD corridors share : {top_od_trips:,.0f} / {total_od_trips:,.0f} daily trips "
        f"({100.0 * top_od_trips / max(total_od_trips, 1.0):.1f}%)"
    )
    print(f"Top attraction hubs shown  : {min(args.top_hubs, int((zones_gdf['poi_weight'] > 0).sum()))}")
    print(f"Interactive map saved      : {args.output}")
    print("=" * 78 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
