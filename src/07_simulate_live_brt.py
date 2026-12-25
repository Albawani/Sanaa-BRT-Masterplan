#!/usr/bin/env python3
"""Stage 7: Full-day (06:00-23:00) capacity-constrained BRT operations simulation & live dashboard.

Simulates all 1,740 scheduled GTFS trips chronologically with FIFO boarding, 150-pax vehicle
capacity, 0/1-transfer passenger routing, and bimodal AM/PM rush-hour demand, then exports a
single self-contained interactive Leaflet telemetry dashboard.

Inputs:
    - outputs/sanaa_brt_gtfs.zip
    - outputs/proposed_stations.geojson
    - outputs/sanaa_zones.geojson
    - outputs/sanaa_od_matrix.csv
    - outputs/mandatory_anchors.json (optional, for star landmark overlays)
Output:
    - outputs/sanaa_brt_live_sim.html
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import zipfile
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src import config


def parse_gtfs_time_sec(time_str: str) -> int:
    """Parse GTFS HH:MM:SS (supports hours >= 24) to integer seconds since midnight."""
    parts = str(time_str).strip().split(":")
    return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])


def load_gtfs_tables(gtfs_zip: Path) -> dict[str, pd.DataFrame]:
    """Load required GTFS CSV files directly from the packaged zip archive."""
    tables: dict[str, pd.DataFrame] = {}
    with zipfile.ZipFile(gtfs_zip, mode="r") as zf:
        for fname in ("routes.txt", "stops.txt", "shapes.txt", "trips.txt", "stop_times.txt"):
            with zf.open(fname) as fh:
                tables[fname] = pd.read_csv(fh)
    return tables


def build_diurnal_arrival_profile(
    start_min: int = 6 * 60,
    end_min: int = 22 * 60 + 45,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a bimodal rush-hour arrival probability distribution across 06:00-22:45.

    Morning peak centered around 08:15 (07:00-10:00), evening peak around 17:00 (15:00-19:00),
    with realistic midday plateau and early-morning / late-evening shoulders.
    """
    minutes = np.arange(start_min, end_min + 1, dtype=np.int32)
    t_hr = minutes / 60.0

    am_peak = 1.00 * np.exp(-0.5 * ((t_hr - 8.25) / 1.05) ** 2)
    pm_peak = 1.12 * np.exp(-0.5 * ((t_hr - 17.00) / 1.35) ** 2)
    midday = 0.30 * np.exp(-0.5 * ((t_hr - 12.50) / 2.20) ** 2)
    base = np.where((t_hr >= 7.0) & (t_hr <= 21.0), 0.14, 0.07)
    # Taper arrivals smoothly near end of service so riders can still catch 23:00 departures
    late_taper = np.where(t_hr > 21.5, np.clip((22.85 - t_hr) / 1.35, 0.05, 1.0), 1.0)

    weights = (am_peak + pm_peak + midday + base) * late_taper
    probs = weights / weights.sum()
    return minutes, probs


def extract_canonical_patterns(
    trips_df: pd.DataFrame,
    stop_times_df: pd.DataFrame,
) -> tuple[list[dict[str, Any]], dict[tuple[str, int], int]]:
    """Extract the 12 canonical directional service patterns (route_id, direction_id)."""
    st = stop_times_df.copy()
    st["arr_sec"] = st["arrival_time"].map(parse_gtfs_time_sec)
    st["dep_sec"] = st["departure_time"].map(parse_gtfs_time_sec)
    st["stop_sequence"] = st["stop_sequence"].astype(int)
    st["shape_dist_traveled"] = st["shape_dist_traveled"].astype(float)

    patterns: list[dict[str, Any]] = []
    pattern_key_to_idx: dict[tuple[str, int], int] = {}

    grouped = trips_df.sort_values("trip_id").groupby(["route_id", "direction_id"], sort=True)
    for (route_id, direction_id), grp in grouped:
        sample_trip = grp.iloc[0]
        tid = str(sample_trip["trip_id"])
        sub = st[st["trip_id"] == tid].sort_values("stop_sequence")
        t0 = int(sub["dep_sec"].iloc[0])

        stops_seq = sub["stop_id"].astype(str).tolist()
        rel_arr = (sub["arr_sec"].to_numpy(dtype=np.int32) - t0).tolist()
        rel_dep = (sub["dep_sec"].to_numpy(dtype=np.int32) - t0).tolist()
        dists = [round(float(x), 1) for x in sub["shape_dist_traveled"].to_numpy()]

        p_idx = len(patterns)
        pattern_key_to_idx[(str(route_id), int(direction_id))] = p_idx
        patterns.append(
            {
                "pattern_idx": p_idx,
                "route_id": str(route_id),
                "direction_id": int(direction_id),
                "headsign": str(sample_trip.get("trip_headsign", "")),
                "shape_id": str(sample_trip["shape_id"]),
                "stops": stops_seq,
                "rel_arr": rel_arr,
                "rel_dep": rel_dep,
                "dists": dists,
                "duration_sec": int(rel_arr[-1]),
            }
        )

    return patterns, pattern_key_to_idx


def compute_shortest_transit_paths(
    patterns: list[dict[str, Any]],
    transfer_penalty_sec: float = config.SIM_TRANSFER_WAIT_PENALTY_SEC,
) -> dict[tuple[str, str], tuple[int, str, int | None, str]]:
    """Precompute shortest 0- or 1-transfer itinerary for all routable station pairs.

    Returns dict mapping (orig_stop, dest_stop) ->
        (first_pattern_idx, first_alight_stop, second_pattern_idx_or_None, final_dest_stop)
    """
    # Direct legs: (orig, dest) -> (best_time_sec, pattern_idx)
    direct_best: dict[tuple[str, str], tuple[float, int]] = {}
    stop_to_patterns: dict[str, list[tuple[int, int]]] = defaultdict(list)

    for p in patterns:
        p_idx = p["pattern_idx"]
        stops = p["stops"]
        rel_arr = p["rel_arr"]
        rel_dep = p["rel_dep"]
        n = len(stops)
        for i in range(n):
            stop_to_patterns[stops[i]].append((p_idx, i))
            for j in range(i + 1, n):
                tt = float(rel_arr[j] - rel_dep[i])
                key = (stops[i], stops[j])
                if key not in direct_best or tt < direct_best[key][0]:
                    direct_best[key] = (tt, p_idx)

    itineraries: dict[tuple[str, str], tuple[int, str, int | None, str]] = {}
    best_times: dict[tuple[str, str], float] = {}

    # Seed all direct paths
    for (o, d), (tt, p_idx) in direct_best.items():
        itineraries[(o, d)] = (p_idx, d, None, d)
        best_times[(o, d)] = tt

    # Identify shared transfer stations (served by >= 2 distinct routes)
    pattern_by_idx = {p["pattern_idx"]: p for p in patterns}
    transfer_stops: list[str] = []
    for sid, p_list in stop_to_patterns.items():
        routes_here = {pattern_by_idx[p_idx]["route_id"] for p_idx, _ in p_list}
        if len(routes_here) >= 2:
            transfer_stops.append(sid)

    # Evaluate 1-transfer paths through every shared transfer hub
    for hub in transfer_stops:
        p_entries = stop_to_patterns[hub]
        # Inbound legs arriving at hub: (orig, p1_idx, leg1_time)
        inbound: list[tuple[str, int, str, float]] = []
        outbound: list[tuple[str, int, str, float]] = []

        for p_idx, h_pos in p_entries:
            p = pattern_by_idx[p_idx]
            rid = p["route_id"]
            stops = p["stops"]
            rel_arr = p["rel_arr"]
            rel_dep = p["rel_dep"]
            for i in range(h_pos):
                inbound.append((stops[i], p_idx, rid, float(rel_arr[h_pos] - rel_dep[i])))
            for j in range(h_pos + 1, len(stops)):
                outbound.append((stops[j], p_idx, rid, float(rel_arr[j] - rel_dep[h_pos])))

        for o, p1, r1, t1 in inbound:
            for d, p2, r2, t2 in outbound:
                if o == d or r1 == r2:
                    continue
                total_t = t1 + transfer_penalty_sec + t2
                key = (o, d)
                # Prefer direct if already available and within 2 minutes of transfer path
                if key in direct_best and direct_best[key][0] <= total_t + 120.0:
                    continue
                if key not in best_times or total_t < best_times[key]:
                    best_times[key] = total_t
                    itineraries[key] = (p1, hub, p2, d)

    return itineraries


def map_od_demand_to_station_arrivals(
    zones_metric: gpd.GeoDataFrame,
    stations_metric: gpd.GeoDataFrame,
    od_df: pd.DataFrame,
    itineraries: dict[tuple[str, str], tuple[int, str, int | None, str]],
    mode_share: float = config.BRT_MODE_SHARE,
    max_access_m: float = config.SIM_ZONE_MAX_ACCESS_M,
    seed: int = config.SIM_SEED,
) -> tuple[dict[int, list[tuple[str, int, str, int | None, str, int]]], dict[str, float]]:
    """Map zone OD pairs within 1,000 m of BRT stations to minute-by-minute passenger batches.

    Returns:
        arrivals_by_min: minute_of_day -> list of (orig_stop, p1_idx, alight1, p2_idx, final_dest, count)
        demand_summary: summary counts for terminal logging
    """
    st_coords = np.column_stack(
        [stations_metric.geometry.x.to_numpy(), stations_metric.geometry.y.to_numpy()]
    )
    st_ids = stations_metric["station_id"].astype(str).to_numpy()
    tree = cKDTree(st_coords)

    z_centroids = zones_metric.geometry.centroid
    z_coords = np.column_stack([z_centroids.x.to_numpy(), z_centroids.y.to_numpy()])
    dists, idxs = tree.query(z_coords, k=1)

    zone_to_station: dict[str, str] = {}
    for zid, dist_m, st_i in zip(zones_metric["zone_id"].astype(str), dists, idxs):
        if float(dist_m) <= max_access_m:
            zone_to_station[zid] = str(st_ids[int(st_i)])

    # Aggregate daily BRT demand by (orig_station, dest_station)
    od_sub = od_df[
        od_df["origin_id"].astype(str).isin(zone_to_station)
        & od_df["dest_id"].astype(str).isin(zone_to_station)
    ].copy()
    od_sub["orig_st"] = od_sub["origin_id"].astype(str).map(zone_to_station)
    od_sub["dest_st"] = od_sub["dest_id"].astype(str).map(zone_to_station)
    od_sub = od_sub[od_sub["orig_st"] != od_sub["dest_st"]]

    st_od = (
        od_sub.groupby(["orig_st", "dest_st"], as_index=False)["daily_trips"]
        .sum()
    )
    st_od["brt_trips"] = st_od["daily_trips"] * mode_share

    minutes, probs = build_diurnal_arrival_profile()
    rng = np.random.default_rng(seed)

    # Aggregate expected demand by unique itinerary tuple (orig, p1, alight1, p2, final_dest)
    itin_totals: dict[tuple[str, int, str, int | None, str], float] = defaultdict(float)
    routable_trips = 0.0
    direct_trips = 0.0
    transfer_trips = 0.0
    unroutable_trips = 0.0

    for _, row in st_od.iterrows():
        o = str(row["orig_st"])
        d = str(row["dest_st"])
        vol = float(row["brt_trips"])
        itin = itineraries.get((o, d))
        if itin is None:
            unroutable_trips += vol
            continue
        p1, alight1, p2, final_dest = itin
        itin_totals[(o, p1, alight1, p2, final_dest)] += vol
        routable_trips += vol
        if p2 is None:
            direct_trips += vol
        else:
            transfer_trips += vol

    # Distribute each itinerary's daily volume across minute bins via multinomial sampling
    arrivals_by_min: dict[int, list[tuple[str, int, str, int | None, str, int]]] = defaultdict(list)
    total_simulated_pax = 0

    for (o, p1, alight1, p2, final_dest), expected_vol in itin_totals.items():
        n_pax = int(round(expected_vol))
        if n_pax <= 0:
            continue
        counts = rng.multinomial(n_pax, probs)
        nz = np.flatnonzero(counts)
        for idx_m in nz:
            c = int(counts[idx_m])
            arrivals_by_min[int(minutes[idx_m])].append((o, p1, alight1, p2, final_dest, c))
            total_simulated_pax += c

    summary = {
        "zones_within_1km": len(zone_to_station),
        "total_zones": len(zones_metric),
        "total_od_matrix_trips": float(od_df["daily_trips"].sum()),
        "total_simulated_pax": float(total_simulated_pax),
        "direct_pax_est": direct_trips,
        "transfer_pax_est": transfer_trips,
        "unroutable_pax_est": unroutable_trips,
    }
    return arrivals_by_min, summary


def run_capacity_simulation(
    trips_df: pd.DataFrame,
    stop_times_df: pd.DataFrame,
    stops_df: pd.DataFrame,
    patterns: list[dict[str, Any]],
    pattern_key_to_idx: dict[tuple[str, int], int],
    arrivals_by_min: dict[int, list[tuple[str, int, str, int | None, str, int]]],
    vehicle_capacity: int = config.BRT_VEHICLE_CAPACITY,
) -> dict[str, Any]:
    """Chronologically simulate all 1,740 GTFS trips with 150-pax capacity & FIFO queues."""
    stop_ids_ordered = stops_df["stop_id"].astype(str).tolist()
    stop_id_to_idx = {sid: i for i, sid in enumerate(stop_ids_ordered)}
    n_stops = len(stop_ids_ordered)

    route_ids_ordered = sorted({p["route_id"] for p in patterns})
    route_id_to_idx = {rid: i for i, rid in enumerate(route_ids_ordered)}
    n_routes = len(route_ids_ordered)

    # Pre-index trip metadata
    trip_meta: dict[str, tuple[int, int, str]] = {}  # trip_id -> (pattern_idx, start_sec, route_id)
    st = stop_times_df.copy()
    st["arr_sec"] = st["arrival_time"].map(parse_gtfs_time_sec)
    st["dep_sec"] = st["departure_time"].map(parse_gtfs_time_sec)
    st["stop_sequence"] = st["stop_sequence"].astype(int)

    trip_lookup = trips_df.set_index("trip_id")
    first_stops = st[st["stop_sequence"] == 1].set_index("trip_id")
    for tid, trow in trip_lookup.iterrows():
        tid_s = str(tid)
        p_idx = pattern_key_to_idx[(str(trow["route_id"]), int(trow["direction_id"]))]
        start_sec = int(first_stops.loc[tid, "dep_sec"])
        trip_meta[tid_s] = (p_idx, start_sec, str(trow["route_id"]))

    # Group all stop events by simulation minute (dep_sec // 60) for crisp 1-minute snapshots
    events_by_min: dict[int, list[tuple[int, int, str, str, int]]] = defaultdict(list)
    for row in st.itertuples(index=False):
        tid_s = str(row.trip_id)
        arr_s = int(row.arr_sec)
        dep_s = int(row.dep_sec)
        sid = str(row.stop_id)
        seq = int(row.stop_sequence)
        events_by_min[dep_s // 60].append((arr_s, dep_s, tid_s, sid, seq))

    for m_events in events_by_min.values():
        m_events.sort(key=lambda e: (e[0], e[1], e[2], e[4]))

    # FIFO waiting queues keyed by (stop_id, pattern_idx)
    # Each entry: [count, alight_stop_id, next_pattern_idx_or_None, final_dest_stop]
    queues: dict[tuple[str, int], deque[list[Any]]] = defaultdict(deque)
    station_waiting = np.zeros(n_stops, dtype=np.int64)
    station_denied_cum = np.zeros(n_stops, dtype=np.int64)
    station_peak_queue = np.zeros(n_stops, dtype=np.int64)

    # Onboard passenger loads per active trip
    # bus_onboard[trip_id][alight_stop] -> list of (count, next_p_idx_or_None, final_dest)
    bus_onboard: dict[str, dict[str, list[tuple[int, int | None, str]]]] = {}
    bus_load: dict[str, int] = {}
    bus_route: dict[str, int] = {}

    # Recorded trip load after each stop (0-indexed by stop_sequence - 1)
    trip_stop_loads: dict[str, list[int]] = {}
    for tid_s, (p_idx, _, _) in trip_meta.items():
        n_p_stops = len(patterns[p_idx]["stops"])
        trip_stop_loads[tid_s] = [0] * max(n_p_stops - 1, 1)

    # Peak load factor tracking per route (AM 07-10 & PM 15-19)
    route_peak_loads: dict[str, list[float]] = defaultdict(list)
    route_max_load: dict[str, int] = defaultdict(int)
    route_boardings: dict[str, int] = defaultdict(int)
    route_denied: dict[str, int] = defaultdict(int)

    total_completed = 0
    total_denied = 0

    # Minute-by-minute telemetry arrays (06:00 = 360 to 23:00 = 1380 -> 1,021 frames)
    sim_start_min = 6 * 60
    sim_end_min = 23 * 60
    sim_tail_end_min = 24 * 60 + 5  # Run tail to drain buses departing at 23:00

    kpi_frames: list[list[int]] = []
    line_load_frames: list[list[int]] = []
    station_sparse_frames: list[list[int]] = []

    for cur_min in range(sim_start_min, sim_tail_end_min + 1):
        # 1. Inject new passenger arrivals for this minute
        for o_st, p1, alight1, p2, final_dest, count in arrivals_by_min.get(cur_min, ()):
            queues[(o_st, p1)].append([count, alight1, p2, final_dest])
            s_i = stop_id_to_idx[o_st]
            station_waiting[s_i] += count
            if station_waiting[s_i] > station_peak_queue[s_i]:
                station_peak_queue[s_i] = station_waiting[s_i]

        # 2. Process all GTFS bus stop events occurring in this minute
        for arr_s, dep_s, tid_s, sid, seq in events_by_min.get(cur_min, ()):
            p_idx, _, rid = trip_meta[tid_s]
            p_n_stops = len(patterns[p_idx]["stops"])
            r_idx = route_id_to_idx[rid]
            s_i = stop_id_to_idx[sid]

            if seq == 1:
                bus_onboard[tid_s] = defaultdict(list)
                bus_load[tid_s] = 0
                bus_route[tid_s] = r_idx

            # 2A. Alighting
            alighting_batches = bus_onboard[tid_s].pop(sid, None)
            if alighting_batches:
                alighted_total = 0
                for cnt, next_p, final_dest in alighting_batches:
                    alighted_total += cnt
                    if next_p is None:
                        total_completed += cnt
                    else:
                        # Transferring passenger joins second-leg FIFO queue immediately
                        queues[(sid, next_p)].append([cnt, final_dest, None, final_dest])
                        station_waiting[s_i] += cnt
                        if station_waiting[s_i] > station_peak_queue[s_i]:
                            station_peak_queue[s_i] = station_waiting[s_i]
                bus_load[tid_s] -= alighted_total

            # 2B. Boarding (not at final terminal stop)
            if seq < p_n_stops:
                q = queues.get((sid, p_idx))
                if q:
                    avail = vehicle_capacity - bus_load[tid_s]
                    boarded_here = 0
                    while q and avail > 0:
                        front = q[0]
                        cnt = front[0]
                        if cnt <= avail:
                            q.popleft()
                            bus_onboard[tid_s][front[1]].append((cnt, front[2], front[3]))
                            avail -= cnt
                            boarded_here += cnt
                        else:
                            front[0] = cnt - avail
                            bus_onboard[tid_s][front[1]].append((avail, front[2], front[3]))
                            boarded_here += avail
                            avail = 0

                    if boarded_here > 0:
                        bus_load[tid_s] += boarded_here
                        station_waiting[s_i] -= boarded_here
                        route_boardings[rid] += boarded_here

                    # 2C. Denied boardings if bus departed full with passengers still queued
                    if avail == 0 and q:
                        left_behind = sum(item[0] for item in q)
                        if left_behind > 0:
                            station_denied_cum[s_i] += left_behind
                            total_denied += left_behind
                            route_denied[rid] += left_behind

                cur_ld = bus_load[tid_s]
                trip_stop_loads[tid_s][seq - 1] = cur_ld
                if cur_ld > route_max_load[rid]:
                    route_max_load[rid] = cur_ld
                if (7 * 60 <= cur_min < 10 * 60) or (15 * 60 <= cur_min < 19 * 60):
                    route_peak_loads[rid].append(cur_ld / vehicle_capacity)
            else:
                # Final terminal stop: retire active bus
                bus_onboard.pop(tid_s, None)
                bus_load.pop(tid_s, None)
                bus_route.pop(tid_s, None)

        # 3. Record 1-minute dashboard snapshot (06:00 - 23:00 inclusive)
        if sim_start_min <= cur_min <= sim_end_min:
            active_buses = len(bus_load)
            total_onboard = int(sum(bus_load.values()))
            total_waiting = int(station_waiting.sum())
            kpi_frames.append(
                [active_buses, total_onboard, total_waiting, int(total_completed), int(total_denied)]
            )

            # Per-line average load factor (%)
            r_sums = np.zeros(n_routes, dtype=np.float64)
            r_cnts = np.zeros(n_routes, dtype=np.int32)
            for tid_s, ld in bus_load.items():
                ri = bus_route[tid_s]
                r_sums[ri] += ld
                r_cnts[ri] += 1
            line_pcts = [
                int(round(100.0 * (r_sums[ri] / (r_cnts[ri] * vehicle_capacity))))
                if r_cnts[ri] > 0
                else 0
                for ri in range(n_routes)
            ]
            line_load_frames.append(line_pcts)

            # Sparse station state: flat triplets [st_idx, waiting, cum_denied] for stations with activity
            sparse_st: list[int] = []
            for s_i in range(n_stops):
                w_val = int(station_waiting[s_i])
                d_val = int(station_denied_cum[s_i])
                if w_val > 0 or d_val > 0:
                    sparse_st.extend((s_i, w_val, d_val))
            station_sparse_frames.append(sparse_st)

    # Package compact trip schedule records sorted by start_sec for fast JS binary-window lookup
    compact_trips: list[list[Any]] = []
    for tid_s, (p_idx, start_sec, _) in sorted(trip_meta.items(), key=lambda item: item[1][1]):
        compact_trips.append([p_idx, start_sec, trip_stop_loads[tid_s]])

    route_stats: dict[str, dict[str, Any]] = {}
    for rid in route_ids_ordered:
        peak_vals = route_peak_loads.get(rid, [])
        avg_peak_lf = float(np.mean(peak_vals) * 100.0) if peak_vals else 0.0
        p95_peak_lf = float(np.percentile(peak_vals, 95) * 100.0) if peak_vals else 0.0
        route_stats[rid] = {
            "boardings": int(route_boardings[rid]),
            "denied": int(route_denied[rid]),
            "avg_peak_load_pct": avg_peak_lf,
            "p95_peak_load_pct": p95_peak_lf,
            "max_load_pax": int(route_max_load[rid]),
        }

    return {
        "route_ids": route_ids_ordered,
        "stop_ids": stop_ids_ordered,
        "compact_trips": compact_trips,
        "kpi_frames": kpi_frames,
        "line_load_frames": line_load_frames,
        "station_sparse_frames": station_sparse_frames,
        "station_peak_queue": station_peak_queue.tolist(),
        "station_denied_cum": station_denied_cum.tolist(),
        "route_stats": route_stats,
        "total_completed": int(total_completed),
        "total_denied": int(total_denied),
        "remaining_waiting_end": int(station_waiting.sum()),
    }


def build_compact_dashboard_payload(
    routes_df: pd.DataFrame,
    stops_df: pd.DataFrame,
    shapes_df: pd.DataFrame,
    stations_gdf: gpd.GeoDataFrame,
    patterns: list[dict[str, Any]],
    sim_res: dict[str, Any],
    sim_p1_res: dict[str, Any],
    anchors_list: list[dict[str, Any]],
    mode_share: float,
    vehicle_capacity: int,
) -> dict[str, Any]:
    """Assemble ultra-compact JSON payload (5-decimal coords, short keys) for the HTML dashboard."""
    # Routes metadata (including configured peak/off-peak headways & phase)
    phase1_set = set(config.PHASE1_ROUTES)
    route_list: list[dict[str, Any]] = []
    for _, r in routes_df.sort_values("route_id").iterrows():
        rid = str(r["route_id"])
        col = "#" + str(r.get("route_color", "00E5FF")).lstrip("#")
        hw = config.GTFS_LINE_HEADWAYS_MIN.get(
            rid,
            {"peak": config.GTFS_PEAK_HEADWAY_MIN, "offpeak": config.GTFS_OFFPEAK_HEADWAY_MIN},
        )
        route_list.append(
            {
                "id": rid,
                "name": str(r["route_long_name"]),
                "c": col,
                "hw": f"{hw['peak']}m/{hw['offpeak']}m",
                "ph": 1 if rid in phase1_set else 2,
            }
        )

    # Shapes: shape_id -> [[lat, lon, dist_m], ...] rounded to 5 decimals (~1.1 m)
    shapes_map: dict[str, list[list[float]]] = {}
    for sid, grp in shapes_df.groupby("shape_id", sort=True):
        grp_s = grp.sort_values("shape_pt_sequence")
        pts = [
            [
                round(float(row.shape_pt_lat), 5),
                round(float(row.shape_pt_lon), 5),
                round(float(row.shape_dist_traveled), 1),
            ]
            for row in grp_s.itertuples(index=False)
        ]
        shapes_map[str(sid)] = pts

    # Stations metadata aligned with sim_res["stop_ids"]
    st_extra = stations_gdf.set_index("station_id") if not stations_gdf.empty else pd.DataFrame()
    stops_lookup = stops_df.set_index("stop_id")
    stop_id_to_idx = {sid: i for i, sid in enumerate(sim_res["stop_ids"])}

    station_list: list[dict[str, Any]] = []
    for idx, sid in enumerate(sim_res["stop_ids"]):
        srow = stops_lookup.loc[sid]
        lines_str = ""
        st_type = "standard"
        is_hub = False
        st_phase = 2
        if not st_extra.empty and sid in st_extra.index:
            erow = st_extra.loc[sid]
            lines_str = str(erow.get("serving_lines_str", ""))
            st_type = str(erow.get("station_type", "standard"))
            is_hub = bool(erow.get("is_transfer_hub", False))
            st_phase = 1 if any(r in lines_str for r in config.PHASE1_ROUTES) else 2
        station_list.append(
            {
                "id": sid,
                "n": str(srow["stop_name"]),
                "lat": round(float(srow["stop_lat"]), 5),
                "lon": round(float(srow["stop_lon"]), 5),
                "l": lines_str,
                "t": st_type,
                "h": 1 if is_hub else 0,
                "ph": st_phase,
                "pk": int(sim_res["station_peak_queue"][idx]),
                "pk1": int(sim_p1_res["station_peak_queue"][idx]),
            }
        )

    # Compact patterns referencing stop integer indices
    route_id_to_idx = {r["id"]: i for i, r in enumerate(route_list)}
    compact_patterns: list[dict[str, Any]] = []
    for p in patterns:
        compact_patterns.append(
            {
                "r": route_id_to_idx[p["route_id"]],
                "d": p["direction_id"],
                "hs": p["headsign"],
                "sh": p["shape_id"],
                "st": [stop_id_to_idx[s] for s in p["stops"]],
                "ra": p["rel_arr"],
                "rd": p["rel_dep"],
                "ds": p["dists"],
                "dur": p["duration_sec"],
            }
        )

    compact_anchors = [
        {
            "n": str(a.get("short_name", a["name"])),
            "lat": round(float(a["lat"]), 5),
            "lon": round(float(a["lon"]), 5),
        }
        for a in anchors_list
    ]

    # Map Phase 1 per-line load frames into full 6-route slot indices so JS reads identically
    p1_route_slots = [route_id_to_idx[rid] for rid in sim_p1_res["route_ids"]]
    p1_line_frames_aligned: list[list[int]] = []
    for frame in sim_p1_res["line_load_frames"]:
        full_row = [0] * len(route_list)
        for local_i, global_ri in enumerate(p1_route_slots):
            full_row[global_ri] = frame[local_i]
        p1_line_frames_aligned.append(full_row)

    return {
        "meta": {
            "cap": vehicle_capacity,
            "ms": round(mode_share * 100.0, 1),
            "sMin": 360,
            "eMin": 1380,
        },
        "R": route_list,
        "SH": shapes_map,
        "ST": station_list,
        "P": compact_patterns,
        "T": sim_res["compact_trips"],
        "K": sim_res["kpi_frames"],
        "L": sim_res["line_load_frames"],
        "Q": sim_res["station_sparse_frames"],
        "P1": {
            "T": sim_p1_res["compact_trips"],
            "K": sim_p1_res["kpi_frames"],
            "L": p1_line_frames_aligned,
            "Q": sim_p1_res["station_sparse_frames"],
        },
        "A": compact_anchors,
    }


def render_live_dashboard_html(payload: dict[str, Any]) -> str:
    """Render a single self-contained Leaflet interactive simulation dashboard HTML string."""
    payload_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    # Escape closing script tags defensively
    payload_json = payload_json.replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Sana'a Tier-1 BRT — Live Operations &amp; Capacity Simulation</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  :root {{
    --bg-panel: rgba(11, 17, 32, 0.94);
    --bg-card: rgba(30, 41, 59, 0.72);
    --border: rgba(71, 85, 105, 0.55);
    --text: #f8fafc;
    --muted: #94a3b8;
    --green: #22c55e;
    --amber: #f59e0b;
    --red: #ef4444;
    --cyan: #38bdf8;
    --gold: #facc15;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    height: 100%; width: 100%; overflow: hidden;
    background: #0b1120; color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  #app {{ display: flex; height: 100vh; width: 100vw; }}
  #map-wrap {{ position: relative; flex: 1; height: 100%; }}
  #map {{ height: 100%; width: 100%; background: #090d16; }}

  /* Sidebar Telemetry HUD */
  #hud {{
    width: 375px; min-width: 340px; max-width: 400px;
    height: 100vh; overflow-y: auto;
    background: var(--bg-panel);
    border-left: 1px solid var(--border);
    padding: 14px 16px 18px;
    display: flex; flex-direction: column; gap: 12px;
    z-index: 1000;
    box-shadow: -6px 0 24px rgba(0, 0, 0, 0.5);
  }}
  .hud-header {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; }}
  .hud-title {{ font-size: 15px; font-weight: 700; letter-spacing: 0.2px; line-height: 1.25; }}
  .hud-sub {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}

  /* Network Phase Toggle */
  .phase-bar {{
    display: flex; gap: 5px; background: rgba(15, 23, 42, 0.9);
    border: 1px solid var(--border); border-radius: 8px; padding: 3px;
  }}
  .ph-btn {{
    flex: 1; border: none; border-radius: 6px; padding: 6px 8px;
    font-size: 11.5px; font-weight: 700; cursor: pointer;
    background: transparent; color: var(--muted); transition: all 0.15s;
  }}
  .ph-btn:hover {{ color: #ffffff; background: rgba(51, 65, 85, 0.6); }}
  .ph-btn.active-full {{ background: #0284c7; color: #ffffff; }}
  .ph-btn.active-p1 {{ background: #059669; color: #ffffff; }}

  /* Digital Clock & Period Badge */
  .clock-row {{
    display: flex; align-items: center; justify-content: space-between;
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.95), rgba(30, 41, 59, 0.85));
    border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 14px;
  }}
  #clock {{
    font-size: 30px; font-weight: 800; letter-spacing: 1.5px;
    font-variant-numeric: tabular-nums; color: #f8fafc;
  }}
  .period-badge {{
    font-size: 11px; font-weight: 700; padding: 4px 9px; border-radius: 999px;
    text-transform: uppercase; letter-spacing: 0.5px;
  }}
  .period-peak {{ background: rgba(239, 68, 68, 0.2); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.5); }}
  .period-mid {{ background: rgba(56, 189, 248, 0.16); color: #7dd3fc; border: 1px solid rgba(56, 189, 248, 0.45); }}
  .period-off {{ background: rgba(148, 163, 184, 0.16); color: #cbd5e1; border: 1px solid rgba(148, 163, 184, 0.35); }}

  /* Playback Controls */
  .ctrl-card {{
    background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 10px; padding: 10px 12px; display: flex; flex-direction: column; gap: 9px;
  }}
  .btn-row {{ display: flex; align-items: center; gap: 6px; }}
  .btn {{
    border: 1px solid var(--border); background: rgba(15, 23, 42, 0.9);
    color: var(--text); border-radius: 6px; padding: 6px 10px;
    font-size: 12px; font-weight: 600; cursor: pointer; transition: all 0.15s;
  }}
  .btn:hover {{ background: rgba(51, 65, 85, 0.9); border-color: var(--cyan); }}
  .btn-primary {{
    background: #0284c7; border-color: #38bdf8; color: #ffffff; min-width: 82px;
  }}
  .btn-primary:hover {{ background: #0369a1; }}
  .speed-group {{ display: flex; flex: 1; justify-content: flex-end; gap: 3px; }}
  .spd-btn {{
    padding: 5px 6px; font-size: 11px; border-radius: 5px;
    border: 1px solid var(--border); background: rgba(15, 23, 42, 0.85);
    color: var(--muted); cursor: pointer; font-weight: 600;
  }}
  .spd-btn.active {{ background: rgba(56, 189, 248, 0.25); color: #e0f2fe; border-color: var(--cyan); }}
  #scrubber {{ width: 100%; accent-color: var(--cyan); cursor: pointer; }}
  .scrub-labels {{
    display: flex; justify-content: space-between; font-size: 10px; color: var(--muted);
    margin-top: -5px;
  }}
  .jump-row {{ display: flex; gap: 5px; }}
  .jump-btn {{
    flex: 1; font-size: 10px; padding: 4px 5px; border-radius: 5px;
    border: 1px solid var(--border); background: rgba(15, 23, 42, 0.7);
    color: #cbd5e1; cursor: pointer; font-weight: 600;
  }}
  .jump-btn:hover {{ border-color: var(--gold); color: var(--gold); }}

  /* KPI Grid */
  .kpi-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 7px; }}
  .kpi {{
    background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px;
  }}
  .kpi-label {{ font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.4px; }}
  .kpi-val {{
    font-size: 18px; font-weight: 800; margin-top: 2px;
    font-variant-numeric: tabular-nums;
  }}
  .val-cyan {{ color: var(--cyan); }}
  .val-green {{ color: var(--green); }}
  .val-amber {{ color: var(--amber); }}
  .val-red {{ color: var(--red); }}

  /* Section Titles & Lists */
  .sec-card {{
    background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 10px; padding: 10px 12px;
  }}
  .sec-title {{
    font-size: 11px; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.5px; color: #cbd5e1; margin-bottom: 8px;
    display: flex; justify-content: space-between; align-items: center;
  }}
  .line-bar-row {{ margin-bottom: 6px; }}
  .line-bar-row:last-child {{ margin-bottom: 0; }}
  .line-bar-head {{
    display: flex; justify-content: space-between; font-size: 11px; margin-bottom: 3px;
  }}
  .line-pill {{
    display: inline-flex; align-items: center; gap: 6px; font-weight: 700;
  }}
  .swatch {{ width: 10px; height: 10px; border-radius: 2px; display: inline-block; }}
  .bar-track {{
    width: 100%; height: 7px; background: rgba(15, 23, 42, 0.9);
    border-radius: 4px; overflow: hidden;
  }}
  .bar-fill {{ height: 100%; border-radius: 4px; transition: width 0.12s linear, background 0.2s; }}

  /* Top 5 Crowded Stations */
  .crowd-item {{
    display: flex; justify-content: space-between; align-items: center;
    padding: 5px 6px; border-radius: 6px; cursor: pointer;
    font-size: 11px; transition: background 0.15s;
    border-bottom: 1px solid rgba(51, 65, 85, 0.4);
  }}
  .crowd-item:last-child {{ border-bottom: none; }}
  .crowd-item:hover {{ background: rgba(56, 189, 248, 0.14); }}
  .crowd-name {{ font-weight: 600; color: #f1f5f9; max-width: 210px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .crowd-meta {{ font-size: 10px; color: var(--muted); }}
  .crowd-q {{ font-weight: 800; font-variant-numeric: tabular-nums; text-align: right; }}

  /* Floating Map Legend */
  .map-legend {{
    position: absolute; bottom: 20px; left: 14px; z-index: 900;
    background: rgba(11, 17, 32, 0.90); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 11px; font-size: 11px;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.45);
    pointer-events: auto;
  }}
  .leg-row {{ display: flex; align-items: center; gap: 7px; margin-top: 4px; }}
  .leg-dot {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; }}

  /* Pulsing Full-Capacity Bus Marker */
  @keyframes pulseFull {{
    0% {{ box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.9); }}
    70% {{ box-shadow: 0 0 0 9px rgba(239, 68, 68, 0); }}
    100% {{ box-shadow: 0 0 0 0 rgba(239, 68, 68, 0); }}
  }}
  .bus-dot {{
    width: 13px; height: 13px; border-radius: 50%;
    border: 2px solid #0f172a;
    box-shadow: 0 0 0 1.5px rgba(255, 255, 255, 0.95), 0 1px 5px rgba(0, 0, 0, 0.55);
    transition: background-color 0.15s;
  }}
  .bus-full {{
    border-color: #fef08a;
    animation: pulseFull 1.1s infinite;
  }}

  /* Leaflet Dark Popup */
  .leaflet-popup-content-wrapper {{
    background: rgba(15, 23, 42, 0.96); color: #f8fafc;
    border: 1px solid #475569; border-radius: 8px;
  }}
  .leaflet-popup-tip {{ background: rgba(15, 23, 42, 0.96); }}
  .pop-title {{ font-weight: 700; font-size: 13px; margin-bottom: 4px; }}
  .pop-hr {{ border: none; border-top: 1px solid #334155; margin: 5px 0; }}
  .pop-row {{ font-size: 12px; line-height: 1.5; }}
</style>
</head>
<body>
<div id="app">
  <div id="map-wrap">
    <div id="map"></div>
    <div class="map-legend">
      <div style="font-weight:700;color:#e2e8f0;margin-bottom:2px;">Bus Load Factor</div>
      <div class="leg-row"><span class="leg-dot" style="background:#22c55e;border:1.5px solid #fff;"></span> &lt; 50% (&lt; 75 pax)</div>
      <div class="leg-row"><span class="leg-dot" style="background:#f59e0b;border:1.5px solid #fff;"></span> 50% – 85% (75–127 pax)</div>
      <div class="leg-row"><span class="leg-dot" style="background:#ef4444;border:1.5px solid #fef08a;"></span> &gt; 85% (pulsing at 100% full)</div>
      <div style="font-weight:700;color:#e2e8f0;margin-top:6px;">Stations</div>
      <div class="leg-row"><span class="leg-dot" style="background:#0f172a;border:2px solid #facc15;"></span> Transfer Hub / Sized by Queue</div>
    </div>
  </div>

  <aside id="hud">
    <div class="hud-header">
      <div>
        <div class="hud-title">Sana'a Tier-1 BRT Live Operations</div>
        <div class="hud-sub" id="meta-sub">Loading simulation...</div>
      </div>
    </div>

    <div class="phase-bar">
      <button id="ph-p1-btn" class="ph-btn">Phase 1 Starter (BRT-1+4)</button>
      <button id="ph-full-btn" class="ph-btn active-full">Full Network (6 Lines)</button>
    </div>

    <div class="clock-row">
      <div id="clock">06:00</div>
      <span id="period-badge" class="period-badge period-off">Early AM</span>
    </div>

    <div class="ctrl-card">
      <div class="btn-row">
        <button id="play-btn" class="btn btn-primary">&#9654; Play</button>
        <div class="speed-group" id="speed-group">
          <button class="spd-btn" data-spd="1">1x</button>
          <button class="spd-btn" data-spd="10">10x</button>
          <button class="spd-btn active" data-spd="30">30x</button>
          <button class="spd-btn" data-spd="60">60x</button>
          <button class="spd-btn" data-spd="120">120x</button>
        </div>
      </div>
      <input id="scrubber" type="range" min="360" max="1380" step="0.25" value="480" />
      <div class="scrub-labels">
        <span>06:00</span><span>08:30 AM</span><span>13:00</span><span>17:00 PM</span><span>23:00</span>
      </div>
      <div class="jump-row">
        <button class="jump-btn" data-min="480">AM Rush (08:00)</button>
        <button class="jump-btn" data-min="750">Midday (12:30)</button>
        <button class="jump-btn" data-min="1020">PM Rush (17:00)</button>
      </div>
    </div>

    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">Active Buses</div>
        <div class="kpi-val val-cyan" id="kpi-buses">0</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Riders Onboard</div>
        <div class="kpi-val val-green" id="kpi-onboard">0</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Waiting at Stops</div>
        <div class="kpi-val val-amber" id="kpi-waiting">0</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Completed Trips</div>
        <div class="kpi-val" id="kpi-done">0</div>
      </div>
      <div class="kpi" style="grid-column: span 2; display:flex; justify-content:space-between; align-items:center;">
        <div>
          <div class="kpi-label">Cumulative Denied Boardings (Overflow)</div>
          <div class="kpi-val val-red" id="kpi-denied">0</div>
        </div>
        <div style="text-align:right;">
          <div class="kpi-label">Fleet Load</div>
          <div class="kpi-val" id="kpi-fleet-lf">0%</div>
        </div>
      </div>
    </div>

    <div class="sec-card">
      <div class="sec-title">
        <span>Per-Line Load Factor</span>
        <span style="font-weight:500;color:var(--muted);">Avg % Capacity</span>
      </div>
      <div id="line-bars"></div>
    </div>

    <div class="sec-card">
      <div class="sec-title">
        <span>Top 5 Most Crowded Stations</span>
        <span style="font-weight:500;color:var(--muted);">Click to focus</span>
      </div>
      <div id="crowd-list"></div>
    </div>
  </aside>
</div>

<script>
const SIM = {payload_json};

(function() {{
  const CAP = SIM.meta.cap;
  const START_SEC = SIM.meta.sMin * 60;
  const END_SEC = SIM.meta.eMin * 60;

  document.getElementById("meta-sub").textContent =
    `${{SIM.meta.ms}}% Mode Share • ${{CAP}} pax/bus • ${{SIM.T.length.toLocaleString()}} daily trips`;

  // ------------------------------------------------------------------
  // 1. Initialize Leaflet Map & Basemaps (Default: OpenStreetMap Light)
  // ------------------------------------------------------------------
  const map = L.map("map", {{ zoomControl: true, preferCanvas: true }}).setView([15.355, 44.205], 12);

  const lightTiles = L.tileLayer("https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png", {{
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    maxZoom: 19
  }}).addTo(map);
  const darkTiles = L.tileLayer("https://{{s}}.basemaps.cartocdn.com/dark_all/{{z}}/{{x}}/{{y}}{{r}}.png", {{
    attribution: "&copy; OpenStreetMap contributors &copy; CARTO",
    subdomains: "abcd", maxZoom: 20
  }});

  const routesGroup = L.layerGroup().addTo(map);
  const stationsGroup = L.layerGroup().addTo(map);
  const busesGroup = L.layerGroup().addTo(map);
  const anchorsGroup = L.layerGroup().addTo(map);

  L.control.layers(
    {{ "OpenStreetMap (Light)": lightTiles, "Dark Matter (CARTO)": darkTiles }},
    {{
      "BRT Corridors": routesGroup,
      "BRT Stations (Queue-Sized)": stationsGroup,
      "Live Buses": busesGroup,
      "Civic Anchors": anchorsGroup
    }},
    {{ collapsed: true }}
  ).addTo(map);

  // Draw the 6 BRT corridors using outbound shapes (keep refs for phase filtering)
  const allBounds = [];
  const corridorLayers = [];
  SIM.R.forEach((r) => {{
    const sh = SIM.SH[r.id + "_OUT"];
    if (!sh) return;
    const latlngs = sh.map(pt => [pt[0], pt[1]]);
    latlngs.forEach(ll => allBounds.push(ll));
    const casing = L.polyline(latlngs, {{ color: "#0f172a", weight: 7.5, opacity: 0.82 }}).addTo(routesGroup);
    const line = L.polyline(latlngs, {{ color: r.c, weight: 4.0, opacity: 0.92 }})
      .bindTooltip(`${{r.id}}: ${{r.name}}`)
      .addTo(routesGroup);
    corridorLayers.push({{ meta: r, casing, line }});
  }});
  if (allBounds.length > 0) map.fitBounds(allBounds, {{ padding: [24, 24] }});

  // Draw Civic Anchor star markers
  SIM.A.forEach((a) => {{
    const starHtml = `<div style="display:flex;align-items:center;justify-content:center;width:22px;height:22px;border-radius:50%;background:rgba(15,23,42,0.9);border:1.5px solid #facc15;box-shadow:0 0 8px rgba(250,204,21,0.7);"><svg width="12" height="12" viewBox="0 0 24 24" fill="#facc15"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg></div>`;
    L.marker([a.lat, a.lon], {{
      icon: L.divIcon({{ html: starHtml, className: "", iconSize: [22, 22], iconAnchor: [11, 11] }}),
      interactive: true, zIndexOffset: 200
    }}).bindTooltip(`★ ${{a.n}}`, {{ direction: "right", offset: [10, 0] }}).addTo(anchorsGroup);
  }});

  // ------------------------------------------------------------------
  // 2. Dynamic Station Markers & Popup State
  // ------------------------------------------------------------------
  const curStationQueue = new Int32Array(SIM.ST.length);
  const curStationDenied = new Int32Array(SIM.ST.length);
  let openStationIdx = null;
  let openBusTripIdx = null;

  let activePhase = "full"; // "full" | "phase1"
  function activeDS() {{ return activePhase === "phase1" ? SIM.P1 : SIM; }}

  function stationPopupHtml(idx) {{
    const s = SIM.ST[idx];
    const q = curStationQueue[idx];
    const den = curStationDenied[idx];
    const pk = activePhase === "phase1" ? s.pk1 : s.pk;
    const qColor = q >= 80 ? "#ef4444" : (q >= 30 ? "#f59e0b" : "#22c55e");
    return `
      <div class="pop-title">${{s.id}}: ${{s.n}}</div>
      <hr class="pop-hr"/>
      <div class="pop-row"><b>Serving Lines:</b> ${{s.l || "—"}}</div>
      <div class="pop-row"><b>Type:</b> ${{s.t.replace("_", " ")}}</div>
      <div class="pop-row"><b>Currently Waiting:</b> <b style="color:${{qColor}};">${{q.toLocaleString()}} pax</b></div>
      <div class="pop-row"><b>Peak Queue Today:</b> ${{pk.toLocaleString()}} pax</div>
      <div class="pop-row"><b>Cumulative Denied Boardings:</b> <b style="color:#fca5a5;">${{den.toLocaleString()}}</b></div>
    `;
  }}

  const stationMarkers = SIM.ST.map((s, idx) => {{
    const m = L.circleMarker([s.lat, s.lon], {{
      radius: s.h ? 6.5 : 4.2,
      color: s.h ? "#f59e0b" : "#0f172a",
      weight: s.h ? 2.4 : 1.5,
      fillColor: "#ffffff",
      fillOpacity: 0.92
    }}).addTo(stationsGroup);
    m.bindPopup(() => stationPopupHtml(idx), {{ maxWidth: 280 }});
    m.on("popupopen", () => {{ openStationIdx = idx; }});
    m.on("popupclose", () => {{ if (openStationIdx === idx) openStationIdx = null; }});
    return m;
  }});

  // ------------------------------------------------------------------
  // 3. Per-Line HUD Bars Initialization
  // ------------------------------------------------------------------
  const lineBarsWrap = document.getElementById("line-bars");
  const lineBarEls = SIM.R.map((r) => {{
    const row = document.createElement("div");
    row.className = "line-bar-row";
    row.innerHTML = `
      <div class="line-bar-head">
        <span class="line-pill"><span class="swatch" style="background:${{r.c}};"></span>${{r.id}} <span style="font-weight:500;color:var(--muted);font-size:10px;">(${{r.hw || ''}})</span></span>
        <span class="lf-txt" style="font-variant-numeric:tabular-nums;color:#cbd5e1;">0%</span>
      </div>
      <div class="bar-track"><div class="bar-fill" style="width:0%;background:#22c55e;"></div></div>
    `;
    lineBarsWrap.appendChild(row);
    return {{
      row,
      phase: r.ph,
      txt: row.querySelector(".lf-txt"),
      fill: row.querySelector(".bar-fill")
    }};
  }});

  // ------------------------------------------------------------------
  // 4. Exact Shape Distance Interpolation & Bus Marker Pool
  // ------------------------------------------------------------------
  function interpShape(shapePts, distM) {{
    const n = shapePts.length;
    if (distM <= shapePts[0][2]) return [shapePts[0][0], shapePts[0][1]];
    if (distM >= shapePts[n - 1][2]) return [shapePts[n - 1][0], shapePts[n - 1][1]];
    let lo = 0, hi = n - 1;
    while (lo + 1 < hi) {{
      const mid = (lo + hi) >> 1;
      if (shapePts[mid][2] <= distM) lo = mid; else hi = mid;
    }}
    const p0 = shapePts[lo], p1 = shapePts[hi];
    const span = p1[2] - p0[2];
    const f = span > 1e-6 ? (distM - p0[2]) / span : 0;
    return [p0[0] + f * (p1[0] - p0[0]), p0[1] + f * (p1[1] - p0[1])];
  }}

  function loadColor(load) {{
    const ratio = load / CAP;
    if (ratio > 0.85) return "#ef4444";
    if (ratio >= 0.50) return "#f59e0b";
    return "#22c55e";
  }}

  // Precompute trip end times for both Full and Phase 1 datasets
  const tripEndFull = SIM.T.map(t => t[1] + SIM.P[t[0]].dur);
  const tripEndP1 = SIM.P1.T.map(t => t[1] + SIM.P[t[0]].dur);
  const activeBusMarkers = new Map(); // tripIdx -> {{ marker, state }}

  function busPopupHtml(tripIdx) {{
    const entry = activeBusMarkers.get(tripIdx);
    if (!entry) return `<div class="pop-title">Trip Completed</div>`;
    const st = entry.state;
    const r = SIM.R[st.rIdx];
    const pct = Math.round((st.load / CAP) * 100);
    const col = loadColor(st.load);
    const dirLbl = st.dir === 0 ? "Outbound" : "Inbound";
    return `
      <div class="pop-title" style="color:${{r.c}};">${{r.id}} — ${{dirLbl}}</div>
      <div class="pop-row" style="color:#94a3b8;font-size:11px;margin-bottom:4px;">Toward ${{st.headsign}}</div>
      <hr class="pop-hr"/>
      <div class="pop-row"><b>Current Load:</b> <b style="color:${{col}};">${{st.load}} / ${{CAP}} (${{pct}}%)</b></div>
      <div class="bar-track" style="margin:5px 0 6px;"><div class="bar-fill" style="width:${{Math.min(pct,100)}}%;background:${{col}};"></div></div>
      <div class="pop-row"><b>Next Stop:</b> ${{st.nextStopName}}</div>
    `;
  }}

  function makeBusIcon(col, isFull) {{
    return L.divIcon({{
      html: `<div class="bus-dot${{isFull ? ' bus-full' : ''}}" style="background:${{col}};"></div>`,
      className: "",
      iconSize: [13, 13],
      iconAnchor: [6, 6]
    }});
  }}

  // ------------------------------------------------------------------
  // 5. Render Frame at Continuous Simulation Time `curSec`
  // ------------------------------------------------------------------
  let lastMinuteIdx = -1;
  const clockEl = document.getElementById("clock");
  const periodEl = document.getElementById("period-badge");
  const scrubberEl = document.getElementById("scrubber");
  const kpiBuses = document.getElementById("kpi-buses");
  const kpiOnboard = document.getElementById("kpi-onboard");
  const kpiWaiting = document.getElementById("kpi-waiting");
  const kpiDone = document.getElementById("kpi-done");
  const kpiDenied = document.getElementById("kpi-denied");
  const kpiFleetLf = document.getElementById("kpi-fleet-lf");
  const crowdListEl = document.getElementById("crowd-list");

  function formatClock(sec) {{
    const mTotal = Math.floor(sec / 60);
    const hh = Math.floor(mTotal / 60);
    const mm = mTotal % 60;
    return `${{String(hh).padStart(2, "0")}}:${{String(mm).padStart(2, "0")}}`;
  }}

  function updateMinuteTelemetry(minIdx) {{
    const ds = activeDS();
    const isP1 = activePhase === "phase1";
    const k = ds.K[minIdx];
    kpiBuses.textContent = k[0].toLocaleString();
    kpiOnboard.textContent = k[1].toLocaleString();
    kpiWaiting.textContent = k[2].toLocaleString();
    kpiDone.textContent = k[3].toLocaleString();
    kpiDenied.textContent = k[4].toLocaleString();
    const fleetPct = k[0] > 0 ? Math.round((100 * k[1]) / (k[0] * CAP)) : 0;
    kpiFleetLf.textContent = `${{fleetPct}}%`;
    kpiFleetLf.style.color = fleetPct > 85 ? "#ef4444" : (fleetPct >= 50 ? "#f59e0b" : "#22c55e");

    // Period badge
    const simMin = SIM.meta.sMin + minIdx;
    if (simMin >= 420 && simMin < 600) {{
      periodEl.textContent = "AM Peak"; periodEl.className = "period-badge period-peak";
    }} else if (simMin >= 900 && simMin < 1140) {{
      periodEl.textContent = "PM Peak"; periodEl.className = "period-badge period-peak";
    }} else if (simMin >= 600 && simMin < 900) {{
      periodEl.textContent = "Midday"; periodEl.className = "period-badge period-mid";
    }} else {{
      periodEl.textContent = "Off-Peak"; periodEl.className = "period-badge period-off";
    }}

    // Per-line load bars (show only Phase 1 lines when toggled to Phase 1)
    const lfArr = ds.L[minIdx];
    for (let ri = 0; ri < SIM.R.length; ri++) {{
      const el = lineBarEls[ri];
      el.row.style.display = (isP1 && el.phase === 2) ? "none" : "";
      const pct = lfArr[ri] || 0;
      const col = pct > 85 ? "#ef4444" : (pct >= 50 ? "#f59e0b" : "#22c55e");
      el.txt.textContent = `${{pct}}%`;
      el.fill.style.width = `${{Math.min(pct, 100)}}%`;
      el.fill.style.background = col;
    }}

    // Update station waiting queues & denied counts from sparse frame
    curStationQueue.fill(0);
    curStationDenied.fill(0);
    const sp = ds.Q[minIdx];
    for (let i = 0; i < sp.length; i += 3) {{
      curStationQueue[sp[i]] = sp[i + 1];
      curStationDenied[sp[i]] = sp[i + 2];
    }}

    // Update station marker sizes/colors & collect Top 5 crowded stations
    const topList = [];
    for (let sIdx = 0; sIdx < SIM.ST.length; sIdx++) {{
      const s = SIM.ST[sIdx];
      if (isP1 && s.ph === 2) continue;
      const q = curStationQueue[sIdx];
      const den = curStationDenied[sIdx];
      const baseR = s.h ? 6.0 : 4.0;
      const r = q > 0 ? Math.min(15.5, baseR + Math.sqrt(q) * 0.72) : baseR;
      let fillCol = "#ffffff";
      let strokeCol = s.h ? "#f59e0b" : "#0f172a";
      if (q >= 80) {{
        fillCol = "#ef4444"; strokeCol = "#0f172a";
      }} else if (q >= 30) {{
        fillCol = "#f59e0b"; strokeCol = "#0f172a";
      }} else if (q >= 10) {{
        fillCol = "#0284c7"; strokeCol = "#0f172a";
      }}
      stationMarkers[sIdx].setStyle({{ radius: r, fillColor: fillCol, color: strokeCol }});
      if (q > 0 || den > 0) topList.push({{ idx: sIdx, q, den }});
    }}

    topList.sort((a, b) => (b.q - a.q) || (b.den - a.den));
    const top5 = topList.slice(0, 5);
    if (top5.length === 0) {{
      crowdListEl.innerHTML = `<div style="font-size:11px;color:var(--muted);padding:4px 0;">All stations clear</div>`;
    }} else {{
      crowdListEl.innerHTML = top5.map((item, rank) => {{
        const s = SIM.ST[item.idx];
        const qCol = item.q >= 80 ? "#ef4444" : (item.q >= 30 ? "#f59e0b" : "#38bdf8");
        return `
          <div class="crowd-item" data-sidx="${{item.idx}}">
            <div>
              <div class="crowd-name">${{rank + 1}}. ${{s.n}}</div>
              <div class="crowd-meta">${{s.l}} • Denied: ${{item.den.toLocaleString()}}</div>
            </div>
            <div class="crowd-q" style="color:${{qCol}};">${{item.q}} <span style="font-size:9px;color:var(--muted);">wait</span></div>
          </div>
        `;
      }}).join("");
    }}

    if (openStationIdx !== null) {{
      stationMarkers[openStationIdx].setPopupContent(stationPopupHtml(openStationIdx));
    }}
  }}

  crowdListEl.addEventListener("click", (ev) => {{
    const row = ev.target.closest(".crowd-item");
    if (!row) return;
    const idx = parseInt(row.dataset.sidx, 10);
    const s = SIM.ST[idx];
    map.setView([s.lat, s.lon], Math.max(map.getZoom(), 14), {{ animate: true }});
    stationMarkers[idx].openPopup();
  }});

  function renderFrame(curSec) {{
    clockEl.textContent = formatClock(curSec);
    scrubberEl.value = (curSec / 60).toFixed(2);

    const ds = activeDS();
    const tripsArr = ds.T;
    const endArr = activePhase === "phase1" ? tripEndP1 : tripEndFull;

    const minIdx = Math.max(0, Math.min(ds.K.length - 1, Math.floor(curSec / 60) - SIM.meta.sMin));
    if (minIdx !== lastMinuteIdx) {{
      lastMinuteIdx = minIdx;
      updateMinuteTelemetry(minIdx);
    }}

    // Smoothly interpolate all active buses at exact timestamp curSec
    const seen = new Set();
    for (let ti = 0; ti < tripsArr.length; ti++) {{
      const trip = tripsArr[ti];
      const startS = trip[1];
      if (startS > curSec) break;
      if (endArr[ti] < curSec) continue;

      seen.add(ti);
      const p = SIM.P[trip[0]];
      const relT = curSec - startS;
      const ra = p.ra, rd = p.rd, ds = p.ds, stIdxs = p.st;
      const nStops = stIdxs.length;

      // Locate current segment or dwell stop
      let seg = nStops - 2;
      let distM = ds[nStops - 1];
      for (let k = 0; k < nStops - 1; k++) {{
        if (relT <= ra[k + 1]) {{
          seg = k;
          if (relT <= rd[k]) {{
            distM = ds[k];
          }} else {{
            const span = Math.max(ra[k + 1] - rd[k], 1);
            const frac = Math.min(1, Math.max(0, (relT - rd[k]) / span));
            distM = ds[k] + frac * (ds[k + 1] - ds[k]);
          }}
          break;
        }}
      }}

      const ll = interpShape(SIM.SH[p.sh], distM);
      const load = trip[2][seg] || 0;
      const col = loadColor(load);
      const isFull = load >= CAP;
      const nextStopName = SIM.ST[stIdxs[Math.min(seg + 1, nStops - 1)]].n;
      const state = {{ rIdx: p.r, dir: p.d, headsign: p.hs, load, nextStopName, col, isFull }};

      const existing = activeBusMarkers.get(ti);
      if (!existing) {{
        const marker = L.marker(ll, {{
          icon: makeBusIcon(col, isFull),
          zIndexOffset: isFull ? 600 : 400
        }}).addTo(busesGroup);
        marker.bindPopup(() => busPopupHtml(ti), {{ maxWidth: 260 }});
        marker.on("popupopen", () => {{ openBusTripIdx = ti; }});
        marker.on("popupclose", () => {{ if (openBusTripIdx === ti) openBusTripIdx = null; }});
        activeBusMarkers.set(ti, {{ marker, state, lastCol: col, lastFull: isFull }});
      }} else {{
        existing.marker.setLatLng(ll);
        existing.state = state;
        if (existing.lastCol !== col || existing.lastFull !== isFull) {{
          existing.marker.setIcon(makeBusIcon(col, isFull));
          existing.marker.setZIndexOffset(isFull ? 600 : 400);
          existing.lastCol = col;
          existing.lastFull = isFull;
        }}
      }}
    }}

    // Remove finished buses
    for (const [ti, entry] of activeBusMarkers.entries()) {{
      if (!seen.has(ti)) {{
        busesGroup.removeLayer(entry.marker);
        activeBusMarkers.delete(ti);
        if (openBusTripIdx === ti) openBusTripIdx = null;
      }}
    }}

    if (openBusTripIdx !== null && activeBusMarkers.has(openBusTripIdx)) {{
      activeBusMarkers.get(openBusTripIdx).marker.setPopupContent(busPopupHtml(openBusTripIdx));
    }}
  }}

  // ------------------------------------------------------------------
  // 6. Phase Toggle & Playback Animation Loop (Starts at 08:00 AM Peak)
  // ------------------------------------------------------------------
  const phP1Btn = document.getElementById("ph-p1-btn");
  const phFullBtn = document.getElementById("ph-full-btn");

  function setSimPhase(mode) {{
    activePhase = mode;
    const isP1 = mode === "phase1";
    phP1Btn.className = "ph-btn" + (isP1 ? " active-p1" : "");
    phFullBtn.className = "ph-btn" + (!isP1 ? " active-full" : "");

    const tripCnt = activeDS().T.length;
    document.getElementById("meta-sub").textContent = isP1
      ? `Phase 1 Starter (BRT-1 + BRT-4) • ${{CAP}} pax/bus • ${{tripCnt.toLocaleString()}} daily trips`
      : `${{SIM.meta.ms}}% Mode Share • ${{CAP}} pax/bus • ${{tripCnt.toLocaleString()}} daily trips`;

    // Clear active bus markers so IDs don't collide across datasets
    for (const entry of activeBusMarkers.values()) {{
      busesGroup.removeLayer(entry.marker);
    }}
    activeBusMarkers.clear();
    openBusTripIdx = null;

    // Show/hide corridors & stations cleanly by phase
    corridorLayers.forEach(({{ meta, casing, line }}) => {{
      const show = !isP1 || meta.ph === 1;
      if (show) {{
        if (!routesGroup.hasLayer(casing)) routesGroup.addLayer(casing);
        if (!routesGroup.hasLayer(line)) routesGroup.addLayer(line);
      }} else {{
        if (routesGroup.hasLayer(casing)) routesGroup.removeLayer(casing);
        if (routesGroup.hasLayer(line)) routesGroup.removeLayer(line);
      }}
    }});

    SIM.ST.forEach((s, idx) => {{
      const show = !isP1 || s.ph === 1;
      const m = stationMarkers[idx];
      if (show) {{
        if (!stationsGroup.hasLayer(m)) stationsGroup.addLayer(m);
      }} else {{
        if (stationsGroup.hasLayer(m)) stationsGroup.removeLayer(m);
        if (openStationIdx === idx) openStationIdx = null;
      }}
    }});

    lastMinuteIdx = -1;
    renderFrame(simSec);
  }}

  phP1Btn.addEventListener("click", () => setSimPhase("phase1"));
  phFullBtn.addEventListener("click", () => setSimPhase("full"));

  let simSec = 8 * 3600;
  let playing = true;
  let speed = 30; // 30x = 30 sim-seconds per real second
  let lastWallMs = performance.now();

  const playBtn = document.getElementById("play-btn");
  function syncPlayBtn() {{
    playBtn.innerHTML = playing ? "&#10074;&#10074; Pause" : "&#9654; Play";
  }}
  syncPlayBtn();

  playBtn.addEventListener("click", () => {{
    playing = !playing;
    lastWallMs = performance.now();
    syncPlayBtn();
  }});

  document.getElementById("speed-group").addEventListener("click", (ev) => {{
    const btn = ev.target.closest(".spd-btn");
    if (!btn) return;
    speed = parseInt(btn.dataset.spd, 10);
    document.querySelectorAll(".spd-btn").forEach(b => b.classList.toggle("active", b === btn));
  }});

  scrubberEl.addEventListener("input", () => {{
    simSec = parseFloat(scrubberEl.value) * 60;
    renderFrame(simSec);
  }});

  document.querySelectorAll(".jump-btn").forEach((btn) => {{
    btn.addEventListener("click", () => {{
      simSec = parseInt(btn.dataset.min, 10) * 60;
      renderFrame(simSec);
    }});
  }});

  function tick(nowMs) {{
    const dtSec = Math.min((nowMs - lastWallMs) / 1000, 0.25);
    lastWallMs = nowMs;
    if (playing) {{
      simSec += dtSec * speed;
      if (simSec > END_SEC) simSec = START_SEC;
      renderFrame(simSec);
    }}
    requestAnimationFrame(tick);
  }}

  setSimPhase("full");
  requestAnimationFrame(tick);
}})();
</script>
</body>
</html>
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 7: Full-day BRT capacity simulation & live animated telemetry dashboard."
    )
    parser.add_argument(
        "--gtfs",
        type=Path,
        default=config.GTFS_OUTPUT_PATH,
        help="Path to GTFS zip feed (default: outputs/sanaa_brt_gtfs.zip)",
    )
    parser.add_argument(
        "--stations",
        type=Path,
        default=config.PROPOSED_STATIONS_OUTPUT_PATH,
        help="Path to proposed_stations.geojson",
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
        help="Optional path to mandatory_anchors.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=config.LIVE_SIM_HTML_OUTPUT_PATH,
        help="Output self-contained HTML dashboard (default: outputs/sanaa_brt_live_sim.html)",
    )
    parser.add_argument(
        "--mode-share",
        type=float,
        default=config.BRT_MODE_SHARE,
        help=f"BRT mode share fraction (default: {config.BRT_MODE_SHARE})",
    )
    parser.add_argument(
        "--capacity",
        type=int,
        default=config.BRT_VEHICLE_CAPACITY,
        help=f"Articulated BRT bus capacity in passengers (default: {config.BRT_VEHICLE_CAPACITY})",
    )
    parser.add_argument(
        "--max-access-m",
        type=float,
        default=config.SIM_ZONE_MAX_ACCESS_M,
        help=f"Max distance (m) to assign zone centroid to nearest station (default: {config.SIM_ZONE_MAX_ACCESS_M})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.SIM_SEED,
        help=f"Random seed for reproducible arrival timing (default: {config.SIM_SEED})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    required = [args.gtfs, args.stations, args.zones, args.od_matrix]
    missing = [p for p in required if not p.exists()]
    if missing:
        print("Error: Required input files for Stage 7 are missing:")
        for p in missing:
            print(f"  - {p}")
        return 1

    print(f"[Sim] Loading GTFS feed from {args.gtfs}...")
    gtfs = load_gtfs_tables(args.gtfs)
    stations_gdf = gpd.read_file(args.stations)
    stations_metric = stations_gdf.to_crs(config.CRS_METRIC)
    zones_metric = gpd.read_file(args.zones).to_crs(config.CRS_METRIC)
    od_df = pd.read_csv(args.od_matrix)
    anchors_list = (
        json.loads(args.anchors.read_text(encoding="utf-8"))
        if args.anchors.exists()
        else []
    )

    # 1. Extract canonical GTFS directional patterns & compute shortest 0/1-transfer paths
    patterns, pattern_key_to_idx = extract_canonical_patterns(
        gtfs["trips.txt"], gtfs["stop_times.txt"]
    )
    itineraries = compute_shortest_transit_paths(patterns)
    print(
        f"[Sim] Built {len(patterns)} directional service patterns and "
        f"{len(itineraries):,} routable station-to-station paths (0 or 1 transfer)."
    )

    # 2. Assign zone OD demand within 1 km of stations & build bimodal diurnal arrivals
    arrivals_by_min, demand_summary = map_od_demand_to_station_arrivals(
        zones_metric=zones_metric,
        stations_metric=stations_metric,
        od_df=od_df,
        itineraries=itineraries,
        mode_share=args.mode_share,
        max_access_m=args.max_access_m,
        seed=args.seed,
    )
    print(
        f"[Sim] Mapped {demand_summary['zones_within_1km']}/{demand_summary['total_zones']} zones "
        f"(<= {args.max_access_m:.0f} m) -> {demand_summary['total_simulated_pax']:,.0f} daily BRT passengers "
        f"(mode share={args.mode_share*100:.0f}%)."
    )

    # 3. Run full-day capacity-constrained FIFO event simulation (Full Network + Phase 1 Starter)
    print(
        f"[Sim] Simulating Full Network ({len(gtfs['trips.txt']):,} GTFS trips, 06:00-23:00, "
        f"capacity={args.capacity} pax/bus)..."
    )
    sim_res = run_capacity_simulation(
        trips_df=gtfs["trips.txt"],
        stop_times_df=gtfs["stop_times.txt"],
        stops_df=gtfs["stops.txt"],
        patterns=patterns,
        pattern_key_to_idx=pattern_key_to_idx,
        arrivals_by_min=arrivals_by_min,
        vehicle_capacity=args.capacity,
    )

    # Phase 1 Starter Simulation (BRT-1 + BRT-4 only, sharing global pattern & stop indices)
    phase1_set = set(config.PHASE1_ROUTES)
    p1_patterns = [p for p in patterns if p["route_id"] in phase1_set]
    p1_itineraries = compute_shortest_transit_paths(p1_patterns)
    p1_stations_metric = stations_metric[
        stations_metric["serving_lines_str"].astype(str).apply(lambda s: any(r in s for r in phase1_set))
    ].copy()
    p1_arrivals_by_min, p1_demand_summary = map_od_demand_to_station_arrivals(
        zones_metric=zones_metric,
        stations_metric=p1_stations_metric,
        od_df=od_df,
        itineraries=p1_itineraries,
        mode_share=args.mode_share,
        max_access_m=args.max_access_m,
        seed=args.seed,
    )
    p1_trips_df = gtfs["trips.txt"][gtfs["trips.txt"]["route_id"].isin(phase1_set)].copy()
    p1_trip_ids = set(p1_trips_df["trip_id"].astype(str))
    p1_st_df = gtfs["stop_times.txt"][gtfs["stop_times.txt"]["trip_id"].astype(str).isin(p1_trip_ids)].copy()
    print(
        f"[Sim] Simulating Phase 1 Starter ({', '.join(config.PHASE1_ROUTES)}: "
        f"{len(p1_trips_df):,} GTFS trips, {p1_demand_summary['total_simulated_pax']:,.0f} daily pax)..."
    )
    sim_p1_res = run_capacity_simulation(
        trips_df=p1_trips_df,
        stop_times_df=p1_st_df,
        stops_df=gtfs["stops.txt"],
        patterns=patterns,
        pattern_key_to_idx=pattern_key_to_idx,
        arrivals_by_min=p1_arrivals_by_min,
        vehicle_capacity=args.capacity,
    )

    # 4. Build compact JSON payload & render self-contained HTML dashboard
    payload = build_compact_dashboard_payload(
        routes_df=gtfs["routes.txt"],
        stops_df=gtfs["stops.txt"],
        shapes_df=gtfs["shapes.txt"],
        stations_gdf=stations_gdf,
        patterns=patterns,
        sim_res=sim_res,
        sim_p1_res=sim_p1_res,
        anchors_list=anchors_list,
        mode_share=args.mode_share,
        vehicle_capacity=args.capacity,
    )
    html_str = render_live_dashboard_html(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html_str, encoding="utf-8")
    file_size_kb = args.output.stat().st_size / 1024.0

    # 5. Terminal Summary Metrics
    total_sim_pax = int(demand_summary["total_simulated_pax"])
    completed = sim_res["total_completed"]
    denied = sim_res["total_denied"]
    peak_active_buses = max(k[0] for k in sim_res["kpi_frames"])
    am_peak_active = max(sim_res["kpi_frames"][i][0] for i in range(60, 240))
    pm_peak_active = max(sim_res["kpi_frames"][i][0] for i in range(540, 780))

    p1_peak_buses = max(k[0] for k in sim_p1_res["kpi_frames"])
    p1_sim_pax = int(p1_demand_summary["total_simulated_pax"])
    p1_completed = sim_p1_res["total_completed"]
    p1_denied = sim_p1_res["total_denied"]

    print("\n" + "=" * 92)
    print("STAGE 7 SUMMARY: SANA'A LIVE BRT OPERATIONS & CAPACITY SIMULATION")
    print("=" * 92)
    print(f"BRT Mode Share / Capacity       : {args.mode_share * 100:.1f}% / {args.capacity} pax per articulated bus")
    print(f"Full Network Trips / Peak Buses : {len(gtfs['trips.txt']):,} trips | {peak_active_buses} peak active buses (AM:{am_peak_active}, PM:{pm_peak_active})")
    print(
        f"Full Network Riders / Denied    : {completed:,} / {total_sim_pax:,} completed "
        f"({100.0 * completed / max(total_sim_pax, 1):.1f}%) | {denied:,} denied events"
    )
    print(
        f"Phase 1 (BRT-1+4) Trips / Buses : {len(p1_trips_df):,} trips | {p1_peak_buses} peak active buses | "
        f"{p1_completed:,} / {p1_sim_pax:,} completed ({p1_denied:,} denied events)"
    )
    print(f"Dashboard HTML saved            : {args.output} ({file_size_kb:.1f} KB / {file_size_kb / 1024.0:.2f} MB)")

    print("\nPer-Line Peak-Hour Load Factor & Ridership (AM 07-10 & PM 15-19):")
    print(
        f"{'Line':<8} {'Boardings':>11} {'Avg Peak LF':>12} {'P95 Peak LF':>12} "
        f"{'Max Bus Load':>13} {'Denied Evts':>12}"
    )
    print("-" * 74)
    for rid in sim_res["route_ids"]:
        rs = sim_res["route_stats"][rid]
        print(
            f"{rid:<8} {rs['boardings']:>11,} {rs['avg_peak_load_pct']:>11.1f}% "
            f"{rs['p95_peak_load_pct']:>11.1f}% {rs['max_load_pax']:>8}/{args.capacity:<4} "
            f"{rs['denied']:>12,}"
        )

    # Top 5 bottleneck stations by denied boardings then peak queue
    stop_lookup = gtfs["stops.txt"].set_index("stop_id")
    st_extra = stations_gdf.set_index("station_id")
    bottlenecks = []
    for idx, sid in enumerate(sim_res["stop_ids"]):
        pk = int(sim_res["station_peak_queue"][idx])
        den = int(sim_res["station_denied_cum"][idx])
        name = str(stop_lookup.loc[sid, "stop_name"])
        lines_str = str(st_extra.loc[sid, "serving_lines_str"]) if sid in st_extra.index else ""
        bottlenecks.append((den, pk, sid, name, lines_str))
    bottlenecks.sort(key=lambda x: (x[0], x[1]), reverse=True)

    print("\nTop 5 Bottleneck Stations (Highest Denied Boardings / Peak Queue):")
    print(f"{'Rank':<5} {'Station':<9} {'Peak Queue':>11} {'Denied Evts':>12}  {'Name (Lines)'}")
    print("-" * 92)
    for rank, (den, pk, sid, name, lines_str) in enumerate(bottlenecks[:5], start=1):
        print(f"{rank:<5} {sid:<9} {pk:>11,} {den:>12,}  {name} ({lines_str})")
    print("=" * 92 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
