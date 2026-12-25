# Sana'a Tier-1 BRT Masterplan & Live Operations Pipeline

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Live Demo](https://img.shields.io/badge/Live%20Portal-GitHub%20Pages-22c55e)](https://albawani.github.io/Sanaa-BRT-Masterplan/)

> 🌐 **[اقرأ هذا التقرير باللغة العربية (README.ar.md)](README.ar.md)** | 🚀 **[Live Interactive Portal](https://albawani.github.io/Sanaa-BRT-Masterplan/)**

An open-source, fully reproducible geospatial planning, multi-objective optimization, GTFS scheduling, capacity simulation, and economic appraisal pipeline proposing a **6-line, 69.1 km Bus Rapid Transit (BRT) network** for **Sana'a, Yemen**.

---

## Executive Summary: Why Sana'a Needs BRT

Sana'a (`Amanat Al Asimah`) is home to over **2.58 million residents** across a dense highland basin yet lacks a formal, high-capacity mass transit backbone. Commuters rely on fragmented, aging informal minibuses (*dabab*) and private cars crawling at **9–11 km/h** through chronic chokepoints like **Al-Zubairi Street**, **Ring Road**, **Sixtieth Street**, and **Bab al-Yemen**—forcing families to pay multiple unintegrated fares daily while draining household budgets and foreign-exchange fuel imports.

This project uses open geospatial data (**WorldPop** + **OpenStreetMap**), multi-objective evolutionary optimization (**NSGA-II**), standard **GTFS** transit engineering, and full-day capacity simulation to demonstrate that a **69.1 km Tier-1 BRT network** with **107 stations** and **175 articulated buses** can:

- Put **1,162,493 residents (`45.1%` of Sana'a)** within a **500 m (~6-minute) walk** of rapid transit.
- Directly link Sana'a's three premier civic anchors—**Bab al-Yemen (Old City)**, **Sana'a University**, and **Al-Saleh Mosque (Al-Sabeen)**—with **<= 1.7%** corridor edge overlap.
- Carry **191,117 daily passengers (`64.96M` trips/year)** at a conservative **15% mode share** with **100.0% trip completion** and **98.9% fewer peak-hour overflows** after headway rebalancing.
- Achieve **103%–144% farebox cost recovery** at an affordable **\$0.25–\$0.35** flat fare while saving commuters **27.1 minutes/day**, saving households **\$41/month (\$497/year)**, and avoiding **4,876 metric tons of CO₂** and **2.54M liters of imported fuel** every year.

---

## Visual Preview

| Sana'a Tier-1 BRT Masterplan & 500 m Catchment | Live Operations & Capacity Simulation Dashboard |
| :---: | :---: |
| ![Sana'a Tier-1 BRT Masterplan & 500 m Catchment](assets/masterplan_preview.png) | ![Live Operations & Capacity Simulation Dashboard](assets/live_sim_preview.png) |

![QGIS GTFS Network & Frequency Analysis](assets/qgis_network_preview.png)
*QGIS GTFS Network & Frequency Analysis — 6 trunk corridors, 107 stations, and demand-responsive peak frequencies.*

---

## Live Interactive Demos (GitHub Pages)

Explore the masterplan directly in your browser via GitHub Pages, or open `docs/index.html` locally (zero server or CORS setup required):

| Interactive Dashboard | Live GitHub Pages Link | Local File |
| :--- | :--- | :--- |
| **Bilingual Portal (EN / العربية)** | [albawani.github.io/Sanaa-BRT-Masterplan](https://albawani.github.io/Sanaa-BRT-Masterplan/) | [`docs/index.html`](docs/index.html) |
| **Live Operations Simulation (06:00–23:00)** | [Open Live Simulation](https://albawani.github.io/Sanaa-BRT-Masterplan/live_sim.html) | [`docs/live_sim.html`](docs/live_sim.html) |
| **Tier-1 BRT Masterplan & 500 m Catchment** | [Open Masterplan Map](https://albawani.github.io/Sanaa-BRT-Masterplan/masterplan.html) | [`docs/masterplan.html`](docs/masterplan.html) |
| **Synthetic OD Demand & POI Hub Map** | [Open Demand Map](https://albawani.github.io/Sanaa-BRT-Masterplan/demand_map.html) | [`docs/demand_map.html`](docs/demand_map.html) |

---

## Network Design & Rebalanced Simulation KPIs

### Tier-1 Trunk Network (`69.09 km` | `107` Unique Stations | `7` Transfer Hubs)
| Line | Corridor Termini | Length | Stations (Avg Spacing) | Peak / Off-Peak Headway | Daily Trips | Cycle Time | PVR | Fleet (+15%) |
| :--- | :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: |
| **BRT-1** | Al Qadesyah ↔ Al Kawlah *(serves Bab al-Yemen)* | 14.05 km | 24 (611 m) | 3m / 8m | 434 | 106.5 m | 36 | 42 |
| **BRT-2** | Bustan al Yaman ↔ Bayt Bus *(serves Al-Saleh Mosque)* | 10.92 km | 18 (642 m) | 5m / 10m | 290 | 83.5 m | 17 | 20 |
| **BRT-3** | حارة الحضارة ↔ Ayn al Faqih *(serves Sana'a University)* | 11.41 km | 19 (634 m) | 3m / 8m | 434 | 87.3 m | 30 | 35 |
| **BRT-4** | Bab an Nahrayn ↔ Shamlan *(Al-Zubairi St. Spine)* | 14.11 km | 23 (641 m) | 2m / 6m | 622 | 105.2 m | 53 | 61 |
| **BRT-5** | Wadi al 'Inab ↔ Harat al Barakah *(SW Feeder)* | 8.01 km | 13 (668 m) | 10m / 15m | 166 | 63.0 m | 7 | 9 |
| **BRT-6** | Bayt 'Ajlan ↔ Zahr Humayr ash Sharqiyah *(East Corridor)* | 10.59 km | 17 (662 m) | 10m / 15m | 166 | 80.5 m | 9 | 11 |
| **Total** | **6 Non-Overlapping Corridors (`1.7%` max edge overlap)** | **69.09 km** | **107 unique** | **Demand-Responsive** | **2,112** | — | **152** | **175** *(pooled)* |

### Capacity Simulation: Baseline vs. Demand-Responsive Rebalancing (`15%` Mode Share, `150` pax/bus)
| Simulation KPI | Baseline (Uniform 5m / 10m) | Rebalanced (Per-Line Headways) | Impact |
| :--- | ---: | ---: | ---: |
| **Scheduled Daily GTFS Trips** | 1,740 | 2,112 | +21.4% |
| **Peak Active Buses on Road** | 98 | 136 | +38 buses |
| **Simulated Daily BRT Passengers** | 191,119 | 191,119 | — |
| **Completed Passenger Trips** | 189,236 (`99.0%`) | **191,117 (`100.0%`)** | +1,881 trips |
| **Total Denied Boarding Events** | 682,258 | **7,704** | **−98.9%** |
| **Worst Hub Queue (`Al-Zubairi / Ring Rd`)** | 2,409 pax | **245 pax** | **−89.8%** |

---

## Cost, Financial Sustainability & Economic Impact

Full breakdown exported in [`outputs/IMPACT_REPORT.md`](outputs/IMPACT_REPORT.md) and [`outputs/impact_report.json`](outputs/impact_report.json).

### CAPEX Across 3 Implementation Tiers (Full `69.1 km` vs. Phase 1 Starter `BRT-1 + BRT-4`, `28.2 km`)
| Tier *(ITDP / World Bank Benchmarks)* | Full Non-Fleet Infra | Full Fleet (`175` Buses @ \$450k) | **Full Network CAPEX** | **Phase 1 Starter (`28.2 km`, `103` Buses)** |
| :--- | ---: | ---: | ---: | ---: |
| **Light BRT (Quick-Win Tactical)** | \$245.8M | \$78.8M | **\$324.5M** | **\$149.1M** |
| **Standard / Hybrid BRT (ITDP Silver)** | \$539.6M | \$78.8M | **\$618.3M** | **\$272.3M** |
| **Full BRT (ITDP Gold)** | \$995.1M | \$78.8M | **\$1,073.8M** | **\$462.1M** |

> **Phase 1 Depot Front-Loading Note:** Because Phase 1 (`28.2 km`, 40.8% of corridor length) already deploys **103 of the 175 total articulated buses (58.9% of the fleet)** on Sana'a's two heaviest spines, major depot, heavy maintenance workshop, and fueling infrastructure must be **front-loaded in Phase 1** rather than scaled linearly by corridor length.

### Annual OPEX & Farebox Sensitivity Stress-Test (`9.55M` bus-km/yr | `64.96M` trips/yr)
- **Base Case (MENA Benchmark):** `\$1.65 / bus-km`, `0%` leakage → **`\$15.76M / yr`** (`\$0.24 / trip`, break-even fare: **`\$0.243`**).
- **Conservative Stress-Test (Yemen Operational Context):** `\$2.40 / bus-km` (spare-parts import premiums, fuel volatility, local maintenance realities) + `15%` revenue leakage → **`\$22.93M / yr`** (`\$0.35 / trip`, break-even fare: **`\$0.415`**).

| Flat Fare (USD-eq.) | Base Revenue | **Base Recovery** | Base Net Balance | Stress Net Rev (−15%) | **Stress Recovery** | Stress Net Balance |
| :---: | ---: | :---: | ---: | ---: | :---: | ---: |
| **\$0.25** | \$16.24M | **103.0%** | +\$0.48M/yr | \$13.80M | **60.2%** | −\$9.12M/yr |
| **\$0.35** | \$22.74M | **144.2%** | +\$6.97M/yr | \$19.33M | **84.3%** | −\$3.60M/yr |
| **\$0.40** | \$25.99M | **164.9%** | +\$10.22M/yr | \$22.09M | **96.3%** | −\$0.84M/yr |

### Socioeconomic & Environmental Returns
| Metric | Value | Notes / Cited Basis |
| :--- | ---: | :--- |
| **Commuter Time Saved** | **27.1 min / commuter / day** | `17.2 km/h` BRT vs. `10.0 km/h` mixed traffic (`14.68M hrs/yr`) |
| **Monetized Value of Time (VoT)** | **\$12.5M / yr** | Conservative Yemen GDP-adjusted VoT (\$0.85/hr, World Bank) |
| **Household Cash Savings** | **\$41 / month (\$497 / yr)** | Integrated BRT vs. multi-leg *dabab*/taxi (\$37.4M/yr citywide) |
| **Net CO₂ Emissions Avoided** | **4,876 tCO₂ / yr** | Gross `16,817 t` displaced minus `11,941 t` BRT fleet (IPCC/DEFRA) |
| **Net Fuel Imports Avoided** | **2.54M liters / yr (\$2.4M/yr)** | Reduces foreign-exchange refined fuel import dependency |

---

## Methodological Limitations & Implementation Risks

As an open-data pre-feasibility masterplan, this study carries five transparent modeling and implementation caveats that should be addressed during bankable feasibility engineering:

1. **Synthetic OD Demand:** Ridership (`191,117` daily passengers at `15%` mode share) is derived from an open-data gravity model rather than empirical household travel surveys; local boarding counts and stated-preference surveys are required to calibrate bankable feasibility forecasts.
2. **OPEX & Farebox Sensitivity:** As shown in the Base Case vs. Conservative Stress-Test table above, while corridor demand is strong, real-world spare-parts import premiums (`\$2.40/bus-km`) and `15%` revenue leakage shift the break-even fare from `\$0.24` to `\$0.415`—requiring either modest public operating support at lower fares (`\$0.25–\$0.35`) or strict off-board fare collection enforcement.
3. **Population Baseline (WorldPop 2020) & Civil Engineering:** WorldPop 2020 is the latest open 100 m raster and is likely conservative given post-2020 urban growth and IDP inflows. Physical corridor design must also incorporate dedicated civil-works budgets for flash-flood (*sailah*) drainage and heritage buffer protections near UNESCO-listed Bab al-Yemen.
4. **Phase 1 Fleet & Depot Scaling:** Operating **103 articulated buses** in Phase 1 requires early institutional readiness, a full-scale front-loaded maintenance depot, driver training pipelines, and reliable fuel and spare-parts supply chains.
5. **Residual Peak Denied Boardings (`7,704` events/day):** Residual overflows represent roughly `~2.6%` of total daily boardings concentrated in peak rush minutes (typically a `2–3 minute` wait for the next bus on `BRT-1/3/4`), which can be mitigated further via dynamic peak short-turn dispatch or `24 m` bi-articulated buses.

---

## Reproducibility Guide

### 1. Environment Setup (Python 3.10+)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Download Raw WorldPop Raster
Download the **WorldPop Yemen 2020 100m UN-Adjusted GeoTIFF** into `data/`:
```bash
curl -L -o data/yem_ppp_2020_UNadj.tif \
  https://data.worldpop.org/GIS/Population/Global_2000_2020/2020/YEM/yem_ppp_2020_UNadj.tif
```

### 3. Run the Full Pipeline
```bash
python src/01_build_od_matrix.py     # 1 km TAZ grid, WorldPop stats, OSM POIs & civic anchors, gravity OD
python src/02_visualize_corridors.py # Interactive dark-mode OD corridor & population map
python src/03_optimize_routes.py     # Constrained NSGA-II trunk corridor optimizer (8-15 km, <=25% overlap)
python src/04_place_stations.py      # Data-driven station placement (500-800 m) & 500 m walk catchment
python src/05_export_gtfs.py         # Demand-responsive GTFS Static export & PVR + 15% fleet sizing
python src/07_simulate_live_brt.py   # Full-day FIFO capacity simulation & animated Leaflet dashboard
python src/08_impact_report.py       # CAPEX/OPEX, time savings, household savings & CO2 impact report
```

### 4. Opening the GTFS Feed in QGIS
1. Install the **GTFS-GO** or **Standard GTFS Loader** plugin in QGIS (or unzip `outputs/sanaa_brt_gtfs.zip` and load `stops.txt` / `shapes.txt` via *Layer → Add Layer → Add Delimited Text Layer* using `EPSG:4326`).
2. Or load the ready-made GeoJSON layers directly into QGIS:
   - `outputs/proposed_routes.geojson`
   - `outputs/proposed_stations.geojson`
   - `outputs/station_catchment_500m.geojson`
   - `outputs/sanaa_zones.geojson`

---

## Data Sources & References
- **WorldPop (2020):** Yemen 100m UN-Adjusted Population Density Raster (`yem_ppp_2020_UNadj.tif`).
- **OpenStreetMap Contributors:** Street network, POIs, commercial/retail landuse, administrative boundaries, civic anchors, and neighborhood labels via `osmnx`.
- **ITDP (Institute for Transportation & Development Policy):** *The BRT Planning Guide, 4th Edition*.
- **World Bank:** *MENA Urban Mobility Benchmarks* & *Yemen Economic Monitor*.
- **UN-Habitat:** *Sana'a Urban Profile*.
- **IPCC / UK DEFRA:** Greenhouse Gas Emission Conversion Factors.

## License
Released under the [MIT License](LICENSE) © 2026 Albawani.
