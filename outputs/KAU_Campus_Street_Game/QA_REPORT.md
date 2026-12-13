# KAU_Campus_Street_Game - Game Map QA Report

## Verdict: PASS (automatic gates, see qa_gates.json)

| Gate | Value | Requirement | Result |
|---|---|---|---|
| leveling_converged_deg | 0.012 | < 0.10 | PASS |
| road_length_m | 142.3 | >= 60 | PASS |
| road_width_m | 11.69 | 5 .. 20 | PASS |
| road_max_grade | 0.111 | < 0.12 (10 m window) | PASS |
| road_max_bump_m | 0.079 | < 0.25 per station | PASS |
| bridge_clearance_m | 4.97 | >= 4.5 | PASS |
| buildings | 18 | >= 1, heights 2.5..60 m | PASS |
| vegetation_items | 95 | >= 1 | PASS |
| render_road_view | mean 146 / std 64 | exists, not blank/burnt (std > 12, 15 < mean < 235) | PASS |
| render_bridge_view | mean 113 / std 58 | exists, not blank/burnt (std > 12, 15 < mean < 235) | PASS |
| render_overview | mean 122 / std 58 | exists, not blank/burnt (std > 12, 15 < mean < 235) | PASS |
| render_topdown | mean 108 / std 53 | exists, not blank/burnt (std > 12, 15 < mean < 235) | PASS |
| file_fbx | 28.40 MB | >= 1.0 MB | PASS |
| file_xodr | 0.01 MB | >= 0.001 MB | PASS |
| osm_road_fit_rms_m | 1.59 | < 8 (map road vs OSM street, after anchoring) | PASS |
| opposite_carriageway_width_ratio | 0.91 | 0.6 .. 1.4 x measured carriageway (divided street) | PASS |
| reference_render_coverage | 0.999 | >= 0.85 of the image below the horizon | PASS |
| reference_colour_dE | 17.7 | < 30 (real photo vs render, same pose) | PASS |

## 1. SLAM integrity & leveling (Stage 1)
- Leveling method: trajectory-corridor (fastlio_gravity coarse + corridor RANSAC/SVD refine)
- Tilt corrected: **22.88 deg** (FAST-LIO gravity estimate said 29.2 deg)
- Trajectory Z span after leveling: [-4.472991389972321, 2.1298766957468285]
- SLAM guard applied: True - kept 229 m of 403 m driven (pass 2: 181.39192525883618)
- Points kept / input: 7,910,302 / 19,064,345

## 2. Scene layout (Stage 4)
- Road: 142 m long, 11.7 m wide
- Objects: barrier=2, bollard=27, building=15, canopy=4, georef=anchored, overhead=1, pier=5, pole=16, shrub=49, tree=82, tree_broadleaf=37, tree_cypress=13, tree_palm=32, wall=33

## 3. OpenDRIVE (Stage 5)
- 6 linked road segments, 284.44 m, lane width 3.9 m

## 4. Renders (Stage 6)
| View | File |
|---|---|
| road_view | `qa_road_view.png` |
| bridge_view | `qa_bridge_view.png` |
| overview | `qa_overview.png` |
| topdown | `qa_topdown.png` |
| drive_speedup | `qa_drive_speedup.mp4` |
| layout_preview | `layout_preview.png` |

## 4b. Geo-reference (OpenStreetMap)
- Road: **Al-Oloum Street** (شارع العلوم)
- Map origin: 21.4967903, 39.2447291; map rotated 7.8 deg so +X = east
- OSM road fit RMS 1.59 m; OSM context buildings added: 2
- OpenDRIVE geoReference: `+proj=tmerc +lat_0=21.49679032 +lon_0=39.24472909 +k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs`
- OSM parking 'parking': surface_or_unseen (LiDAR coverage 0.05, tall 1.0)
- OSM parking 'parking': parking_structure (LiDAR coverage 0.43, tall 0.84, height 13.05 m)
- OSM parking 'parking': osm_surface (LiDAR coverage 0.04, tall 0.92)
- OSM x LiDAR fusion: measured carriageway one-way=True; separator barrier_blocks at 5.92-6.72 m
- Opposite carriageway (lidar_edges+return_track): centre 12.07 m, width 10.7 m; OSM had it at 6.66 m (OSM error 5.42 m, corrected by LiDAR)

## 5. CARLA package
- `KAU_Campus_Street_Game_CARLA_Package.zip` -> see docs/OUTDOOR_GAME_MAP.md#importing-into-carla
