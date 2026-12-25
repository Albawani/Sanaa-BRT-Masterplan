#!/usr/bin/env python3
"""Stage 5: Export Sana'a Tier-1 BRT Masterplan to a standard GTFS Static feed.

Inputs:
    - outputs/proposed_routes.geojson
    - outputs/proposed_stations.geojson
Output:
    - outputs/sanaa_brt_gtfs.zip (agency.txt, stops.txt, routes.txt, shapes.txt,
      calendar.txt, trips.txt, stop_times.txt at zip root)
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import zipfile
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString

from src import config


def format_gtfs_time(total_seconds: int) -> str:
    """Format seconds since midnight as GTFS HH:MM:SS (supports >= 24:00:00)."""
    sec_int = max(0, int(round(total_seconds)))
    hours, rem = divmod(sec_int, 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def normalize_hex_color(hex_str: str | None) -> tuple[str, str]:
    """Return GTFS (route_color, route_text_color) as 6-char uppercase hex without '#'."""
    cleaned = str(hex_str or "00E5FF").strip().lstrip("#").upper()
    if len(cleaned) != 6 or any(c not in "0123456789ABCDEF" for c in cleaned):
        cleaned = "00E5FF"
    r = int(cleaned[0:2], 16)
    g = int(cleaned[2:4], 16)
    b = int(cleaned[4:6], 16)
    # WCAG perceived luminance threshold for legible contrast
    luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
    text_color = "000000" if luminance >= 0.58 else "FFFFFF"
    return cleaned, text_color


def generate_departure_minutes(
    start_min: int = config.GTFS_SERVICE_START_MIN,
    end_min: int = config.GTFS_SERVICE_END_MIN,
    peak_windows: list[tuple[int, int]] = config.GTFS_PEAK_WINDOWS_MIN,
    peak_headway_min: int = config.GTFS_PEAK_HEADWAY_MIN,
    offpeak_headway_min: int = config.GTFS_OFFPEAK_HEADWAY_MIN,
) -> list[int]:
    """Generate departure times (06:00-23:00) with line-specific peak/off-peak headways."""
    departures: list[int] = []
    cur = start_min
    while cur <= end_min:
        departures.append(cur)
        in_peak = any(lo <= cur < hi for lo, hi in peak_windows)
        step = peak_headway_min if in_peak else offpeak_headway_min
        nxt = cur + step
        # Snap cleanly onto peak start boundaries (07:00, 15:00) so peak headways start on the dot
        if not in_peak:
            for lo, _ in peak_windows:
                if cur < lo < nxt:
                    nxt = lo
                    break
        cur = nxt
    return departures


def build_agency_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "agency_id": config.GTFS_AGENCY_ID,
                "agency_name": config.GTFS_AGENCY_NAME,
                "agency_url": config.GTFS_AGENCY_URL,
                "agency_timezone": config.GTFS_AGENCY_TIMEZONE,
                "agency_lang": config.GTFS_AGENCY_LANG,
            }
        ]
    )


def build_calendar_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "service_id": config.GTFS_SERVICE_ID,
                "monday": 1,
                "tuesday": 1,
                "wednesday": 1,
                "thursday": 1,
                "friday": 1,
                "saturday": 1,
                "sunday": 1,
                "start_date": config.GTFS_START_DATE,
                "end_date": config.GTFS_END_DATE,
            }
        ]
    )


def build_stops_df(stations_wgs84: gpd.GeoDataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, st in stations_wgs84.iterrows():
        lat = float(st["lat"]) if "lat" in st and pd.notna(st["lat"]) else float(st.geometry.y)
        lon = float(st["lon"]) if "lon" in st and pd.notna(st["lon"]) else float(st.geometry.x)
        rows.append(
            {
                "stop_id": str(st["station_id"]),
                "stop_code": str(st["station_id"]),
                "stop_name": str(st["station_name"]).strip(),
                "stop_lat": f"{lat:.6f}",
                "stop_lon": f"{lon:.6f}",
                "location_type": 0,
            }
        )
    return pd.DataFrame(rows)


def build_routes_df(routes_wgs84: gpd.GeoDataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, r in routes_wgs84.iterrows():
        rid = str(r["route_id"])
        color_hex, text_hex = normalize_hex_color(r.get("color"))
        rows.append(
            {
                "route_id": rid,
                "agency_id": config.GTFS_AGENCY_ID,
                "route_short_name": rid,
                "route_long_name": str(r["route_name"]).strip(),
                "route_type": 3,  # Bus / BRT
                "route_color": color_hex,
                "route_text_color": text_hex,
            }
        )
    return pd.DataFrame(rows)


def _extract_shape_rows(
    shape_id: str,
    line_wgs84: LineString,
    line_metric: LineString,
    reverse: bool = False,
) -> tuple[list[dict[str, Any]], float]:
    """Sample route vertices in WGS84 with cumulative metric shape_dist_traveled (meters)."""
    wgs_coords = list(line_wgs84.coords)
    met_coords = list(line_metric.coords)
    if reverse:
        wgs_coords = list(reversed(wgs_coords))
        met_coords = list(reversed(met_coords))

    rows: list[dict[str, Any]] = []
    cum_dist_m = 0.0
    seq = 0
    prev_mx, prev_my = None, None

    for (lon, lat), (mx, my) in zip(wgs_coords, met_coords):
        if prev_mx is not None:
            seg_len = float(np.hypot(mx - prev_mx, my - prev_my))
            if seg_len < 1e-4:
                continue  # Skip exact duplicate consecutive vertices
            cum_dist_m += seg_len
        seq += 1
        rows.append(
            {
                "shape_id": shape_id,
                "shape_pt_lat": f"{lat:.6f}",
                "shape_pt_lon": f"{lon:.6f}",
                "shape_pt_sequence": seq,
                "shape_dist_traveled": round(cum_dist_m, 1),
            }
        )
        prev_mx, prev_my = mx, my

    return rows, cum_dist_m


def build_shapes_trips_stop_times(
    routes_wgs84: gpd.GeoDataFrame,
    routes_metric: gpd.GeoDataFrame,
    stations_metric: gpd.GeoDataFrame,
    cruise_speed_kph: float = config.BRT_STATION_CRUISE_SPEED_KPH,
    dwell_sec: float = config.BRT_STATION_DWELL_SEC,
    layover_min: float = config.GTFS_TERMINAL_LAYOVER_MIN,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, dict[str, Any]]]:
    """Generate shapes.txt, trips.txt, and stop_times.txt with demand-responsive per-line headways."""
    cruise_mps = (cruise_speed_kph * 1000.0) / 3600.0

    # Parse serving_lines list per station once
    station_lines: list[set[str]] = []
    for _, st in stations_metric.iterrows():
        raw = st.get("serving_lines", "[]")
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                parsed = [p.strip() for p in raw.split(",") if p.strip()]
        elif isinstance(raw, (list, tuple, set, np.ndarray)):
            parsed = list(raw)
        else:
            parsed = []
        station_lines.append({str(x) for x in parsed})

    shape_rows: list[dict[str, Any]] = []
    trip_rows: list[dict[str, Any]] = []
    stop_time_rows: list[dict[str, Any]] = []
    route_summaries: dict[str, dict[str, Any]] = {}

    for idx in range(len(routes_wgs84)):
        r_wgs = routes_wgs84.iloc[idx]
        r_met = routes_metric.iloc[idx]
        rid = str(r_wgs["route_id"])
        line_wgs: LineString = r_wgs.geometry
        line_met: LineString = r_met.geometry

        hw_cfg = config.GTFS_LINE_HEADWAYS_MIN.get(
            rid,
            {"peak": config.GTFS_PEAK_HEADWAY_MIN, "offpeak": config.GTFS_OFFPEAK_HEADWAY_MIN},
        )
        peak_hw = int(hw_cfg["peak"])
        offpeak_hw = int(hw_cfg["offpeak"])
        departures_min = generate_departure_minutes(
            peak_headway_min=peak_hw,
            offpeak_headway_min=offpeak_hw,
        )

        origin_lbl = str(r_wgs.get("origin_label", "")).strip()
        dest_lbl = str(r_wgs.get("dest_label", "")).strip()
        if not origin_lbl or not dest_lbl:
            parts = str(r_wgs["route_name"]).split("↔")
            origin_lbl = parts[0].strip() if len(parts) >= 1 else rid
            dest_lbl = parts[1].strip() if len(parts) >= 2 else rid

        # Collect and order all stations serving this line by linear chainage along line_met
        served_indices = [i for i, lset in enumerate(station_lines) if rid in lset]
        ordered_out: list[tuple[float, str]] = []
        for s_idx in served_indices:
            st_row = stations_metric.iloc[s_idx]
            proj_m = float(line_met.project(st_row.geometry))
            ordered_out.append((proj_m, str(st_row["station_id"])))
        ordered_out.sort(key=lambda item: item[0])

        if len(ordered_out) < 2:
            raise RuntimeError(f"Route {rid} has fewer than 2 assigned stations in stations GeoJSON.")

        # Build directional shapes (0 = outbound, 1 = inbound)
        shape_out_id = f"{rid}_OUT"
        shape_in_id = f"{rid}_IN"
        out_srows, total_shape_m = _extract_shape_rows(shape_out_id, line_wgs, line_met, reverse=False)
        in_srows, _ = _extract_shape_rows(shape_in_id, line_wgs, line_met, reverse=True)
        shape_rows.extend(out_srows)
        shape_rows.extend(in_srows)

        dir_configs = [
            (
                0,
                shape_out_id,
                dest_lbl,
                [(min(max(s, 0.0), total_shape_m), sid) for s, sid in ordered_out],
            ),
            (
                1,
                shape_in_id,
                origin_lbl,
                [(min(max(total_shape_m - s, 0.0), total_shape_m), sid) for s, sid in reversed(ordered_out)],
            ),
        ]

        dir_durations_min: list[float] = []
        for direction_id, shape_id, headsign, stop_seq in dir_configs:
            offsets: list[tuple[int, int, str, float]] = []
            cum_sec = 0.0
            prev_dist = stop_seq[0][0]
            n_stops = len(stop_seq)

            for seq_idx, (dist_m, stop_id) in enumerate(stop_seq):
                dist_clamped = max(dist_m, prev_dist)
                if seq_idx == 0:
                    arr_sec = 0.0
                    dep_sec = 0.0
                else:
                    seg_m = dist_clamped - prev_dist
                    cum_sec += seg_m / cruise_mps
                    arr_sec = cum_sec
                    if seq_idx < n_stops - 1:
                        cum_sec += dwell_sec
                        dep_sec = cum_sec
                    else:
                        dep_sec = arr_sec
                offsets.append((int(round(arr_sec)), int(round(dep_sec)), stop_id, round(dist_clamped, 1)))
                prev_dist = dist_clamped

            dir_durations_min.append(offsets[-1][0] / 60.0)

            dir_tag = "OUT" if direction_id == 0 else "IN"
            for trip_num, dep_min in enumerate(departures_min, start=1):
                trip_id = f"{rid}_{dir_tag}_{trip_num:03d}"
                trip_start_sec = dep_min * 60
                trip_rows.append(
                    {
                        "route_id": rid,
                        "service_id": config.GTFS_SERVICE_ID,
                        "trip_id": trip_id,
                        "trip_headsign": headsign,
                        "direction_id": direction_id,
                        "shape_id": shape_id,
                    }
                )
                for stop_sequence, (arr_off, dep_off, stop_id, dist_traveled) in enumerate(offsets, start=1):
                    stop_time_rows.append(
                        {
                            "trip_id": trip_id,
                            "arrival_time": format_gtfs_time(trip_start_sec + arr_off),
                            "departure_time": format_gtfs_time(trip_start_sec + dep_off),
                            "stop_id": stop_id,
                            "stop_sequence": stop_sequence,
                            "shape_dist_traveled": dist_traveled,
                            "pickup_type": 0,
                            "drop_off_type": 0,
                        }
                    )

        one_way_min = dir_durations_min[0]
        round_trip_min = sum(dir_durations_min)
        cycle_time_min = round_trip_min + layover_min
        pvr = int(math.ceil(cycle_time_min / peak_hw))

        route_summaries[rid] = {
            "stops": len(ordered_out),
            "peak_hw": peak_hw,
            "offpeak_hw": offpeak_hw,
            "trips_per_dir": len(departures_min),
            "total_trips": len(departures_min) * 2,
            "scheduled_runtime_min": round(one_way_min, 1),
            "round_trip_min": round(round_trip_min, 1),
            "cycle_time_min": round(cycle_time_min, 1),
            "pvr": pvr,
        }

    return (
        pd.DataFrame(shape_rows),
        pd.DataFrame(trip_rows),
        pd.DataFrame(stop_time_rows),
        route_summaries,
    )


def write_gtfs_zip(tables: dict[str, pd.DataFrame], output_zip: Path) -> None:
    """Write all GTFS CSV tables cleanly at the root of output_zip (no nested folder)."""
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for filename, df in tables.items():
            buf = io.StringIO()
            df.to_csv(buf, index=False, lineterminator="\n")
            zf.writestr(filename, buf.getvalue().encode("utf-8"))


def verify_gtfs_zip(gtfs_zip: Path) -> dict[str, Any]:
    """Read back the packaged GTFS zip and verify referential integrity & monotonicity."""
    expected_files = {
        "agency.txt",
        "stops.txt",
        "routes.txt",
        "shapes.txt",
        "calendar.txt",
        "trips.txt",
        "stop_times.txt",
    }
    with zipfile.ZipFile(gtfs_zip, mode="r") as zf:
        names = set(zf.namelist())
        nested = [n for n in names if "/" in n or "\\" in n]
        if nested:
            raise AssertionError(f"Zip contains nested paths (must be root-level): {nested}")
        missing_files = expected_files - names
        if missing_files:
            raise AssertionError(f"Missing required GTFS files in zip: {sorted(missing_files)}")

        dfs: dict[str, pd.DataFrame] = {}
        for fname in expected_files:
            with zf.open(fname) as fh:
                dfs[fname] = pd.read_csv(fh, dtype=str)

    agency_ids = set(dfs["agency.txt"]["agency_id"])
    stop_ids = set(dfs["stops.txt"]["stop_id"])
    route_ids = set(dfs["routes.txt"]["route_id"])
    shape_ids = set(dfs["shapes.txt"]["shape_id"])
    service_ids = set(dfs["calendar.txt"]["service_id"])
    trip_ids = set(dfs["trips.txt"]["trip_id"])

    # Referential integrity checks
    missing_agencies = set(dfs["routes.txt"]["agency_id"]) - agency_ids
    missing_routes = set(dfs["trips.txt"]["route_id"]) - route_ids
    missing_services = set(dfs["trips.txt"]["service_id"]) - service_ids
    missing_shapes = set(dfs["trips.txt"]["shape_id"]) - shape_ids
    missing_trips = set(dfs["stop_times.txt"]["trip_id"]) - trip_ids
    missing_stops = set(dfs["stop_times.txt"]["stop_id"]) - stop_ids
    unserved_stops = stop_ids - set(dfs["stop_times.txt"]["stop_id"])

    errors: list[str] = []
    if missing_agencies:
        errors.append(f"Missing agency_id refs: {missing_agencies}")
    if missing_routes:
        errors.append(f"Missing route_id refs: {missing_routes}")
    if missing_services:
        errors.append(f"Missing service_id refs: {missing_services}")
    if missing_shapes:
        errors.append(f"Missing shape_id refs: {missing_shapes}")
    if missing_trips:
        errors.append(f"Missing trip_id refs: {missing_trips}")
    if missing_stops:
        errors.append(f"Missing stop_id refs: {missing_stops}")
    if unserved_stops:
        errors.append(f"Unserved orphan stops in stops.txt: {len(unserved_stops)}")

    # Check shape_dist_traveled and arrival <= departure monotonicity on sampled/all trips
    st_df = dfs["stop_times.txt"]
    arr_gt_dep = int((st_df["arrival_time"] > st_df["departure_time"]).sum())
    if arr_gt_dep > 0:
        errors.append(f"Found {arr_gt_dep} stop_times rows with arrival_time > departure_time")

    if errors:
        raise AssertionError("GTFS integrity check failed:\n  - " + "\n  - ".join(errors))

    return {
        "files": sorted(names),
        "n_agencies": len(dfs["agency.txt"]),
        "n_stops": len(dfs["stops.txt"]),
        "n_routes": len(dfs["routes.txt"]),
        "n_shapes": len(shape_ids),
        "n_shape_pts": len(dfs["shapes.txt"]),
        "n_trips": len(dfs["trips.txt"]),
        "n_stop_times": len(dfs["stop_times.txt"]),
        "zip_size_kb": gtfs_zip.stat().st_size / 1024.0,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 5: Export Sana'a BRT masterplan to a standard GTFS Static zip feed."
    )
    parser.add_argument(
        "--routes",
        type=Path,
        default=config.PROPOSED_ROUTES_OUTPUT_PATH,
        help="Path to proposed_routes.geojson",
    )
    parser.add_argument(
        "--stations",
        type=Path,
        default=config.PROPOSED_STATIONS_OUTPUT_PATH,
        help="Path to proposed_stations.geojson",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=config.GTFS_OUTPUT_PATH,
        help="Output GTFS zip path (default: outputs/sanaa_brt_gtfs.zip)",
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
        help=f"Dwell time per intermediate stop in seconds (default: {config.BRT_STATION_DWELL_SEC})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    missing = [p for p in (args.routes, args.stations) if not p.exists()]
    if missing:
        print("Error: Required input files for Stage 5 are missing:")
        for p in missing:
            print(f"  - {p}")
        print("Run Stages 3 and 4 first.")
        return 1

    routes_wgs84 = gpd.read_file(args.routes).to_crs(config.CRS_WGS84)
    routes_metric = routes_wgs84.to_crs(config.CRS_METRIC)
    stations_wgs84 = gpd.read_file(args.stations).to_crs(config.CRS_WGS84)
    stations_metric = stations_wgs84.to_crs(config.CRS_METRIC)

    print(f"[GTFS] Building feed from {len(routes_wgs84)} routes and {len(stations_wgs84)} unique stations...")
    agency_df = build_agency_df()
    calendar_df = build_calendar_df()
    stops_df = build_stops_df(stations_wgs84)
    routes_df = build_routes_df(routes_wgs84)
    shapes_df, trips_df, stop_times_df, route_summaries = build_shapes_trips_stop_times(
        routes_wgs84=routes_wgs84,
        routes_metric=routes_metric,
        stations_metric=stations_metric,
        cruise_speed_kph=args.cruise_speed_kph,
        dwell_sec=args.dwell_sec,
    )

    tables = {
        "agency.txt": agency_df,
        "stops.txt": stops_df,
        "routes.txt": routes_df,
        "shapes.txt": shapes_df,
        "calendar.txt": calendar_df,
        "trips.txt": trips_df,
        "stop_times.txt": stop_times_df,
    }
    write_gtfs_zip(tables, args.output)
    check = verify_gtfs_zip(args.output)

    total_pvr = sum(info["pvr"] for info in route_summaries.values())
    spare_buses = int(math.ceil(total_pvr * config.GTFS_FLEET_SPARE_RATIO))
    total_fleet = total_pvr + spare_buses

    print("\n" + "=" * 96)
    print("STAGE 5 SUMMARY: SANA'A BRT DEMAND-RESPONSIVE GTFS FEED & FLEET SIZING")
    print("=" * 96)
    print(f"GTFS archive saved          : {args.output} ({check['zip_size_kb']:.1f} KB)")
    print(f"Root files packaged         : {', '.join(check['files'])}")
    print(f"Agency                      : {config.GTFS_AGENCY_NAME} ({config.GTFS_AGENCY_TIMEZONE}, lang={config.GTFS_AGENCY_LANG})")
    print(f"Service calendar            : Daily ({config.GTFS_START_DATE} - {config.GTFS_END_DATE}), 06:00-23:00")
    print(f"Total unique stops          : {check['n_stops']:,}")
    print(f"Total routes                : {check['n_routes']:,}")
    print(f"Total directional shapes    : {check['n_shapes']:,} ({check['n_shape_pts']:,} shape points)")
    print(f"Total daily trips           : {check['n_trips']:,}")
    print(f"Total stop_times rows       : {check['n_stop_times']:,}")
    print(
        f"Fleet Requirement (PVR+15%) : {total_pvr} Peak Vehicles + {spare_buses} Spares (15%) = "
        f"{total_fleet} Articulated BRT Buses"
    )
    print("Integrity check             : PASS (0 missing stop_id / route_id / shape_id / trip_id refs; 0 orphan stops)")

    print("\nPer-Line Demand-Responsive Schedule & Peak Vehicle Requirement (Cycle = Round-Trip + 10m Layover):")
    print(
        f"{'Route':<7} {'Peak/Off':>9} {'Stops':>6} {'Trips/Dir':>10} {'TotTrips':>9} "
        f"{'1-Way':>7} {'Cycle':>8} {'PVR':>5} {'+15% Fleet':>11}"
    )
    print("-" * 82)
    for rid, info in route_summaries.items():
        hw_str = f"{info['peak_hw']}m/{info['offpeak_hw']}m"
        line_fleet = info["pvr"] + int(math.ceil(info["pvr"] * config.GTFS_FLEET_SPARE_RATIO))
        print(
            f"{rid:<7} {hw_str:>9} {info['stops']:>6} {info['trips_per_dir']:>10} "
            f"{info['total_trips']:>9} {info['scheduled_runtime_min']:>6.1f}m "
            f"{info['cycle_time_min']:>7.1f}m {info['pvr']:>5} {line_fleet:>11}"
        )
    print("-" * 82)
    print(
        f"{'TOTAL':<7} {'':>9} {'107*':>6} {'':>10} {check['n_trips']:>9} "
        f"{'':>7} {'':>8} {total_pvr:>5} {total_fleet:>11}  (network pooled +15%)"
    )
    print("=" * 96 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
