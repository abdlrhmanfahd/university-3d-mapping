# Lessons Learned — Error Log

Every error or mistake hit while building a pipeline cycle goes here: its symptom, root cause, fix, and the
**guard** that now stops it happening again (a check in code, a QA gate, or a rule). Add a row whenever
something breaks. Read this file before changing the pipeline.

Rule of thumb: if a mistake can be caught by code, catch it in code (QA gate, assertion, fallback) rather than
relying on a person or an agent to notice it in a render.

## Cycle 1 — Outdoor game map (`feat/outdoor-game-map`, Dec 2026)

### Data and SLAM

| # | Symptom | Root cause | Fix | Guard against repeat |
|---|---|---|---|---|
| 1 | After leveling, the road was still 4.5 m off level and buildings leaned | FAST-LIO2 failed at t≈430 s (12 m Z jump, then 20 m drift). The return leg is 3 m higher than the outbound leg | SLAM integrity guard crops the map to the longest consistent pose segment (PCD is scan-ordered) | `slam_guard` runs twice (gravity frame and leveled frame); gate `leveling_converged_deg` |
| 2 | The "ground" plane was tilted | Plane fitted to the lowest points of the whole map: parking decks and ramps below road level | Fit only LiDAR returns in a ±3 m corridor under the driven path | `method: trajectory_corridor` is the default; idempotence (`noop_tilt_deg`) |
| 3 | DTM had pits at −10 m | Lower parking levels seen through gaps | Two-sided median test, then the road-extension terrain (IDW of road stations) | Gates `road_max_grade`, `road_max_bump_m` |
| 4 | A re-run would have cost 20 min of SLAM | Stage 0 recomputed by default | `find_cached_slam()` reuses `raw_map.pcd` + `mat_pre.txt`; SLAM only with `--allow-slam` | Default CLI behaviour |

### Layout extraction

| # | Symptom | Root cause | Fix | Guard against repeat |
|---|---|---|---|---|
| 5 | Road only 72 m long | U-turn cut used an index window, not a distance window | 14 m distance-based heading window | Gate `road_length_m >= 60` |
| 6 | Bridge not detected | Clutter under the deck filled the column | Vertical-gap test (returns ≥ 4 m and none in 2.2–4 m) | Gate `bridge_clearance_m >= 4.5` when a bridge exists |
| 7 | Bridge deck 94 × 44 m (merged with tree crowns) | Connected component not limited to the road crossing | Keep only the dominant road-crossing station block | Same gate plus the layout preview |
| 8 | Too many poles | Palm trunks without a crown classified as poles | Pole with ≥ 25 crown points becomes a tree; dedupe at 3 m / 2.5 m | `crown_min_points`, `tree_min_spacing_m` |
| 9 | Road chicanes, asymmetric halves (L 6.9 / R 5.3 m) | Raw edge widths noisy; centre-line was the drive path, not the road middle | Clip widths to median ± 0.6 m, smooth, recentre centre-line | Gate `road_width_m` 5–20 |
| 10 | Black roof triangle | Building traced as one self-intersecting polygon | Chain of oriented 16 m blocks | Gate `buildings` (heights 2.5–60 m) |
| 11 | Building blocks 1.1 m and 2.4 m tall (low slabs) | Block saw only the bottom of the wall (low sensor, occlusion) | Block height floored at 3.0 m (one storey) | Gate `buildings` caught it automatically |
| 12 | Curb kink at the road end | Curved end of the drive kept | Trim ends with > 12° curvature | Gate `road_max_bump_m`; visual check |

### Blender build and rendering

| # | Symptom | Root cause | Fix | Guard against repeat |
|---|---|---|---|---|
| 13 | `matplotlib._contour` import error | Private matplotlib API | Use `contourpy` | — |
| 14 | No matplotlib inside Blender | Blender ships its own Python | Custom point-in-polygon class `_P` | Never import non-bundled packages in `blender_*.py` |
| 15 | Sand plane hid the west ramp | Flat ground plane at Z = 0 cut sloped terrain | One terrain mesh following the road surface, with two materials | Visual check |
| 16 | Palm placed on the bridge deck | No keep-out zones | Keep-out polygons (bridge box, building footprints) | Built into `build_objects` |
| 17 | Asset preview overexposed | Sky and sun too strong | `setup_sky(strength 0.22, sun 3.2)`, AgX, exposure −0.3 | Gate `render_*` (mean 15–235) |
| 18 | Chase render could not import `pipeline` | Script run from a copied snapshot | Run from the repo (`sys.path` = repo root) | — |
| 19 | No MP4 from Blender 5.3 | Blender 5.x dropped the FFMPEG output format | Render PNG frames, encode with ffmpeg | ffmpeg looked up on PATH, then `FFMPEG_BIN`, then WinGet |
| 20 | Chase frames went to `C:\runs\...`, not the project | Relative `--qa-dir` passed to Blender, which resolves render paths against the drive root | `out_dir = os.path.abspath(...)` | Always pass absolute paths to Blender |
| 21 | Chase render died at frame 40 (`VK_ERROR_DEVICE_LOST`) | EEVEE on the laptop GPU through Vulkan, headless | Default video engine is now Cycles (CPU-safe) | `--chase-engine cycles` default; gate `drive_video` |
| 22 | 12 s chase = 288 frames ≈ 30+ min, and it only showed part of the road | Video sampled by time at 24 fps | Sped-up drive: one frame every 0.75 m over the whole road at 30 fps (≈ 5.6× real time, ~180 frames) | `--video-step-m`, `--video-fps` |

### Process

| # | Mistake | Lesson |
|---|---|---|
| 23 | The agent had to look at every render to judge a run (expensive in tokens) | Stage 7 now runs numeric **QA gates** (`qa_gates.json`, verdict in `QA_REPORT.md`, exit code 2 on FAIL). Only a FAIL needs a human or agent. |
| 24 | A 12 GB `sessions/` folder was almost committed | It is now in `.gitignore`. Check `git status` for large untracked folders before every commit. |
| 25 | The texture generator was slow and produced odd leaf shapes on the first runs | Generated assets are committed in `assets/`; `ensure_assets` only rebuilds them when missing |

### Appearance (found after review)

| # | Mistake | Root cause | Fix (planned) | Guard against repeat |
|---|---|---|---|---|
| 26 | README renders look clean but **not like KAU**: glass-tube bridge instead of the steel tied arch, brick facades instead of cream parking structures, yellow curbs, palms only, no shade structures or bollards | QA checked geometry and exposure only; appearance was never compared with the real camera frames (`3dgut_dataset/images`), and the point-cloud RGB was ignored | `s4_appearance.py`: camera colours projected from the real frames, measured style classes (arch, species, bollards, markings, open-deck facades), KAU asset kit | Gate `reference_colour_dE` + `qa_reference_compare.png`: renders from the real camera poses compared with the photos |
| 27 | `map.osm` in the session is detected but ignored | Local SLAM frame has no GPS, so OSM was never aligned | `s4_georef.py`: OSM direction, names, context buildings, `.xodr` geoReference | See #33 |
| 28 | Road "markings" detected along the QCar's own track | LiDAR intensity rises near the sensor (range effect), which looks like paint | Paint must be a narrow band ≥ 1.4× its neighbours 0.6–1.2 m away, and ≥ 1 m from the vehicle's lateral track | `detect_markings` guards; faded paint is rendered faded (strength ∝ intensity ratio) |
| 29 | Arch bridge read as a flat walkway | Arch measured only inside the deck box, which holds just the crown; nearby roof parapets and a tall structure contaminated a least-squares fit | Trace the rib from its crown outwards (stop where the envelope flattens or rises), then fit a circle for the span | `bridge_arch` returns the fit RMS; `is_arch` only when apex > clearance + 6 m and RMS < 1.5 m |
| 30 | Point-cloud "RGB" assumed to be camera colour | FAST-LIO / CloudCompare write an intensity colour map into the RGB fields (everything greenish) | Colour from the real fisheye frames: poses + calibration + z-buffer occlusion, white-balanced on the asphalt | Never read colour from cloud RGB fields; `appearance.json` records frames used and coloured fraction |
| 31 | Restyled buildings came out pink | Dawn sky light tints vertical walls; white balance on the asphalt only corrects horizontal surfaces | Facade albedo saturation clamped to 0.09 (near-neutral plaster); sidewalk uses plain concrete instead of the patterned paver texture | `reference_colour_dE` gate compares against the real photos |
| 32 | Reference renders were half black, yet the colour gate passed | The real camera is 0.10 m above the road but the road model has a 2 % crown, so the virtual camera sat under the surface; the colour metric skipped black pixels | Reference camera lifted to ≥ road + 0.22 m | New gate `reference_render_coverage` ≥ 0.85; a metric must never silently skip missing data |
| 33 | Automatic OSM registration looked possible but is not | A straight 142 m capture fits a 590 m straight OSM street equally well anywhere (road-fit cost flat from −240 to +200 m, both directions), and side features in dense point clouds match everywhere (~70 % support at every offset) | One `geo_anchor.json` per site (landmark the pipeline detects + its lat/lon, optional drive bearing); never guess | Unanchored runs are reported as "not geo-referenced"; anchored runs gated by `osm_road_fit_rms_m < 8` |
| 34 | First OSM pass treated the street as one symmetric line | Ignored OSM's `oneway` carriageways and crossovers, and the U-turn in the raw track | U-turn (from the raw FAST-LIO XY past the guard cut) must sit at an OSM crossover: 3 placement hypotheses instead of a 440 m continuum, listed for a one-number confirmation | Read every tag of an input file before concluding what it can't do |
| 35 | All 3 U-turn placements were wrong (user checked in Google Maps: none of the "bridge" pins is on the bridge) | Assumed every median crossover is mapped in OSM; the one the QCar used is missing, so every candidate was built on a wrong premise | Candidates are now labelled unverified and come second; the primary input is the bridge's own coordinates plus the travel direction | OSM is crowd-sourced and incomplete: never treat "not in OSM" as "doesn't exist" |
| 36 | Drive-start anchor on a junction rotated the map 90° (bridge placed north of the start, road name empty) | The street was chosen as "the road with most OSM geometry near the anchor": at a junction that was the crossing north–south road | With a travel bearing, choose the nearby road whose direction matches it (mod 180°); prefer named roads | Empty road name or yaw far from the bearing is visible in the log; `qa_osm_overlay.png` shows the map over OSM |
| 37 | Map modelled a one-way carriageway as a two-way road (1 lane each direction) and ignored the opposite carriageway | Only LiDAR was used for road semantics; OSM `oneway` and the second carriageway were not | OSM × LiDAR fusion: OSM decides topology (one-way, opposite carriageway exists, direction), LiDAR decides geometry (edges, width, separator). On KAU, OSM's opposite carriageway was 5.4 m off and LiDAR corrected it. Return-leg evidence only from poses before the SLAM failure; far edge = curb nearest the symmetric width (the strongest band was the parking-lot edge) | Gate `opposite_carriageway_width_ratio` 0.6–1.4; `qa_osm_overlay.png` |
| 38 | (user) The carriageways are split by stone blocks, not a raised median | A low (0.1 m) LiDAR can't see behind blocks: the 8–11 m band was an occlusion shadow, not "no road" | Separator type measured: low returns + an occlusion shadow behind them = `barrier_blocks` (rendered as a line of concrete blocks) | An empty band right behind low obstacles means "hidden", not "nothing there" |
| 39 | (user) Renders "not accurate"; camera colours and the real-vs-render check were built on misaligned camera poses | `runs/KAU_Campus_Street_01/qa_reprojection_check.png` (LiDAR drawn over the photo) does NOT line up, yet it was never inspected; camera colours and `reference_colour_dE` (17.4, "PASS") inherited the misalignment, so that gate passed on wrong data | Open: automatic camera–LiDAR sync check (search the time offset / extrinsic that best aligns projected LiDAR edges with image edges) as a gate before any camera colour is used | A check is only as good as its inputs: gate the input alignment first |
| 40 | (user) North-side "P" areas are multi-storey parking buildings, but the map showed trees, walls and canopies there | The low LiDAR sees only fragments of a big structure, which the per-cluster classifier split into many objects; OSM `amenity=parking` was used for nothing | Fusion: OSM outline (where) + LiDAR coverage and heights (whether it is a building and how tall): one parking building replaces 36 fragments. `parking=surface` in OSM is never overruled silently; a LiDAR disagreement is reported as a conflict | Report lists each OSM parking decision |
