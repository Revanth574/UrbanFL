# Silo 3 v2: planner feasibility and plan (roadmap phase B)

Status, 2026-11-09: **planner code approved**, on branch `phaseB/planner`. Status, 2026-11-08: plan only. The desk research below was done with web access on 2026-11-08,
and every source item is marked by how sure we are of it.

All counts, coverage figures and alignment checks come from a committed feasibility script
(`experiments/silo3_feasibility.py`, writing `results/silo3_feasibility/`). It runs only when free commit memory is
above 3 GB, i.e. after the GPU jobs. Until then those cells say **pending**.

Status labels:
- **verified**: confirmed on the source's own page or API on 2026-11-08.
- **reported**: a number the source's API returned on 2026-11-08; the script will re-fetch it.
- **to verify**: from prior knowledge; the source was unreachable from here or not yet checked.
- **pending**: needs the feasibility script.

Showcase events (decision of 2026-11-08):

- **palu-tsunami** (Sulawesi, 2018-09-28; earthquake + tsunami). **It has no text layer:** no HumAID tweets exist for
  this event, and this is stated wherever Palu results appear.
- **hurricane-harvey** (Texas, 2017; rain flooding), confirmed by the user on 2026-11-09. It wins on the rule stated
  before the numbers (section 7).

Decisions of 2026-11-09 (user):

1. **Harvey hazard (phase 1 prior).** A flood source replaces the retired STN Services API, tried in this order:
   - a manual export from the USGS STN web app (exact browser steps given to the user if needed);
   - another public high-water-mark or inundation layer;
   - if neither exists, Harvey rainfall totals as a **labelled proxy** for flood hazard.
2. **Harvey capacity.** Available beds = f × HIFLD `BEDS`, where f is a labelled assumption. f is one of the parameters
   in the ×0.5 / ×2 sensitivity check, and a planner conclusion is reported only if it holds across that range.
3. **Michael** becomes an optional planner-only stress test (wind hazard, 6 hospitals). It runs only after Harvey and
   Palu are done, and has no text layer.
4. **Palu.**
   - The hazard-only plan uses the 172 NCEI runups inside the footprint.
   - The ShakeMap does not separate damage classes at its 1.8 km resolution; this is recorded wherever Palu's hazard
     prior is described.
   - Minor-damage metrics on Palu are reported as **undefined** (1 minor building).
   - Response bases are a labelled assumption, since OSM has no fire or ambulance stations within 25 km.
5. **Planner code** starts on its own branch (`phaseB/planner`), while the Silo 1 reruns have priority for compute.

External files are recorded in `docs/EXTERNAL_DATA.md` and `docs/external_data_manifest.json` (SHA-256, URL, access
date, licence), and stored under `C:\data\external\`.

## 1. Design

```
xBD pre/post imagery ──> Silo 2 (stage 1 + stage 2) ──> per-building damage-class probabilities ──┐
hazard (ShakeMap / runup / best track) ──> hazard-only damage prior ─────────────────────────────┤
                                                                                                  v
                                                                expected damage per building and zone
                                                                                                  v
OSM buildings / population ──> exposure ──> expected casualties (cited rates x damage-state probs)
                                                                                                  v
OSM road graph ──> travel times, impaired near damaged buildings / in the hazard footprint
                                                                                                  v
hospitals (OSM / HIFLD) + ambulance & fire stations ──> hospital-aware dispatch ──> plan
                                                                                                  v
                                                     evaluation under TRUE damage (xBD labels) ──> decision regret
```

- **Damage input.** The planner uses the stage-2 per-building class probabilities (the phase A inference pass), i.e.
  expected damage, not only the argmax.
  - Uncertainty-aware variant: plan on expected casualties.
  - Robustness check: sample damage states from the probabilities with a seeded RNG, labelled simulated, and report the
    spread of outcomes.
- **Two-phase planning (phase C).**
  - Phase 1 plans from the hazard-only prior, before imagery.
  - Phase 2 replans with the imagery-derived probabilities.
  - The regret of each phase is reported, so the value of the imagery is measured.
- **Zones.** A grid or administrative units over the xBD tile footprint. Priority = expected casualties in the zone,
  adjusted for access time.
- **Dispatch.** Ambulances from their stations to the patient zones, then on to a hospital.
  - Real hospital fields (beds, trauma level) are used where they exist. Labelled defaults apply where they don't.
  - Greedy priority dispatch is the planner. Baselines: nearest-first and random.

## 2. Evaluation

- **Ground truth.** The xBD post-disaster labels give each building's true damage state. Patients are realised from
  the true damage with the same casualty table, a seeded simulation labelled as such. The same patient draws are used
  for every method.
- **Plans compared.** One plan per input:
  - true damage (the oracle);
  - each Silo 2 method's probabilities (centralized, local-only, FedAvg, FedAvg+FT), for split seeds 0–2;
  - the hazard-only prior;
  - the two baselines, nearest-first and random.
- **Decision regret** = outcome(the plan from the method's input, executed under the true damage) − outcome(the oracle
  plan, under the true damage). It is reported on two outcomes:
  - mean (and 90th-percentile) **time-to-treatment** of patients treated within the horizon;
  - number of **untreated patients** at the horizon (e.g. 24 h and 72 h).
- **Uncertainty.** Mean ± std over split seeds and patient-realisation seeds, with paired comparisons between methods
  on the same draws and Holm correction.

## 3. Data feasibility findings

### 3.1 Roads and exposure

| Item | Palu | Michael | Status |
|---|---|---|---|
| OSM road graph (nodes, edges, drivable km) | pending | pending | pending |
| Road coverage vs xBD building density | pending | pending | pending |
| xBD tile footprint (bbox from the label `lng_lat` polygons) | pending | pending | pending |
| Population grid | WorldPop / GHSL GHS-POP / Meta HRSL (Indonesia) | US Census blocks; WorldPop / GHSL | to verify |
| Licences | OSM: ODbL 1.0. WorldPop, GHS-POP, HRSL: CC BY 4.0. Census: public domain | | to verify |
| Fallback exposure | xBD building polygons (real), with an assumed occupants-per-building figure (labelled) | | |

### 3.2 Hazard

| Item | Exists? | Format / resolution | Licence | Alignment with xBD | Status |
|---|---|---|---|---|---|
| USGS ShakeMap, Palu M7.5, event `us1000h3p4` | **Yes.** ATLAS-contributed, version 1, updated 2020-07-10, marked "not reviewed by a scientist" | Usually grid.xml / raster / shapefiles of PGA, PGV, MMI, PSA; spacing to read from grid.xml | USGS, public domain (US government) | pending (grid vs tile bbox) | existence verified; format and resolution to verify |
| NOAA NCEI tsunami runups, Palu (tsunami event 5689) | **Yes** | JSON API (`hazel/hazard-service/api/v1/tsunamis/runups?tsunamiEventId=5689`): **291 records**, 2 pages. Point observations with lat/lon, `runupHt`, `runupHoriz`, `distFromSource`, and partial deaths/damage fields. Not a gridded inundation map | NOAA, public domain (US government) | pending (points within or near the tiles) | count reported; fields verified |
| NOAA best track, Michael (HURDAT2, AL14 2018) | Yes | 6-hourly position, Vmax, central pressure, and 34/50/64-kt wind radii by quadrant. The radius of maximum wind was added to HURDAT2 only from the 2021 season (per NHC format notes), so it is absent for 2018 | NOAA, public domain | pending (track vs tiles) | wind radii verified in the format docs; Michael record to verify |
| Wind-field approximation (Michael) | Needs Vmax, central pressure, environmental pressure, Rmax and translation speed | A parametric profile (e.g. Holland 1980 / Willoughby 2006) plus asymmetry from forward motion. Rmax from the Extended Best Track (RAMMB/CIRA) or the NHC Tropical Cyclone Report. The output is an **approximation, labelled as such** | Public sources | — | Rmax source to verify |

### 3.3 Medical and response facilities

| Item | Palu | Michael | Real fields | Status |
|---|---|---|---|---|
| OSM `amenity=hospital` / `healthcare=hospital` | count pending | count pending | name, location. Beds or emergency tags only where mapped | pending |
| OSM `emergency=ambulance_station`, `amenity=fire_station` | count pending | count pending | location | pending |
| HIFLD Open Hospitals (archived, DataLumos, DOI 10.3886/E239108V1) | — | to load | BEDS, TRAUMA (level I–V), HELIPAD (Y/N), STATUS, TYPE per HIFLD metadata | The DOI resolves to DataLumos project 239108; the files and the field list need a download (your approval) |
| Missing everywhere | ambulance fleet sizes, real-time bed occupancy, staff on duty | | | → labelled assumptions |

### 3.4 Medical demand model (decision of 2026-11-08)

| Event | Demand model | Source | Status |
|---|---|---|---|
| Palu | **Casualties** from the Hazus earthquake indoor casualty rates, by structural damage state (slight / moderate / extensive / complete) and 4 injury severity levels | FEMA Hazus 6.1 Earthquake Model Technical Manual (July 2024), downloaded (manifest), public domain | The table is extracted once the GPU jobs finish (PDF parsing needs Python) |
| Hurricane | **People needing assistance or evacuation from damaged residential buildings.** No casualty rates, and earthquake rates are **not** borrowed. Demand = occupants × P(needs assistance \| damage state), for residential buildings only | Occupants: population data or an assumed occupancy. P(assist \| state): an **assumption, labelled** | — |

- **Mapping xBD → Hazus states (Palu).** no-damage → none; minor → slight; major → extensive; destroyed → complete.
  This is an **assumption, labelled**. xBD has no building type, so one regional default type is assumed and labelled.
- **Sensitivity rule** (applies to every assumed parameter: the casualty-rate scaling, occupants per building,
  P(assist | state), fleet sizes, hospital capacity defaults, the road impairment rule, travel speeds):
  - each parameter is run at **×0.5 and ×2** of its default, one at a time, with everything else at default;
  - a planner conclusion (e.g. "method A has lower regret than method B") is reported **only if it holds at the
    default and at both ends for every assumed parameter**;
  - otherwise it is reported as "not robust to parameter X", with the range shown.

### 3.5 Text (decides phase D)

| Item | Finding | Status |
|---|---|---|
| HumAID event list (19 events, 2016–2019) | Ecuador EQ 2016, Canada wildfires 2016, Italy EQ (Aug) 2016, Kaikoura EQ 2016, Hurricane Matthew 2016, Sri Lanka floods 2017, Hurricanes Harvey / Irma / Maria 2017, Puebla (Mexico) EQ 2017, Maryland floods 2018, Greece wildfires 2018, Kerala floods 2018, Hurricane Florence 2018, California wildfires 2018, Cyclone Idai 2019, Midwestern US floods 2019, Hurricane Dorian 2019, Pakistan EQ 2019 | verified (QCRI/HumAID-events file listing) |
| Overlap with xBD events | hurricane-matthew, hurricane-harvey, hurricane-florence, mexico-earthquake and midwest-flooding appear in both. **palu-tsunami and hurricane-michael do not** | depends on the row above |
| Licence | CC BY-NC(-SA) 4.0. The HF mirrors disagree between NC and NC-SA; check the Dataverse record | to verify |
| Consequence | Palu has no text layer (decided). For the hurricane, same-event HumAID tweets exist only if Harvey or Florence is chosen (section 7) | decided for Palu; hurricane pending section 7 |
| Source used | **QCRI/HumAID-events on Hugging Face**, pinned to commit 2e7ea23, public and not gated. 19 events, each with train/dev/test JSON of `{tweet_text, class_label}`, all downloaded (manifest). The event list matches the paper: `hurricane_harvey_2017` and `hurricane_florence_2018` are present; no Michael, no Palu. Other overlaps with xBD: `hurricane_matthew_2016`, `puebla_mexico_earthquake_2017`, `midwestern_us_floods_2019`. Licence on the card: CC BY-NC-SA 4.0 (header) and CC BY-NC 4.0 (text); the stricter CC BY-NC-SA 4.0 is applied | verified |
| Not used | The Dataverse `HumAID_data_v1.0.tar.gz`: access requested, pending the owner's approval. `QCRI/HumAID-all` has no event field, so it cannot give per-event tweets | — |

**Label mapping HumAID → Silo 1 (CrisisNLP, 9 classes).** This is a draft, checked against the label set in the
downloaded files before use:

| HumAID label | Silo 1 label | Note |
|---|---|---|
| caution_and_advice | caution_and_advice | 1:1 |
| displaced_people_and_evacuations | displaced_people_and_evacuations | 1:1 |
| infrastructure_and_utility_damage | infrastructure_and_utilities_damage | 1:1 (name differs) |
| injured_or_dead_people | injured_or_dead_people | 1:1 |
| missing_or_found_people | missing_trapped_or_found_people | 1:1 (Silo 1 also includes "trapped") |
| not_humanitarian | not_related_or_irrelevant | 1:1 in intent |
| other_relevant_information | other_useful_information | 1:1 in intent |
| sympathy_and_support | sympathy_and_emotional_support | 1:1 |
| rescue_volunteering_or_donation_effort | donation_needs_or_offers_or_volunteering_services | Partial: HumAID also puts rescue here. The rescue share is reported |
| requests_or_urgent_needs | — | No Silo 1 class. Excluded from scoring, count reported |
| dont_know_cant_judge | — | Excluded, count reported |

**Applying Silo 1 to the chosen event's HumAID tweets is an unseen-disaster test.** The event and the annotation
campaign are both new, and the models were trained on CrisisNLP 2013–2015 events. It is reported under that name, with
macro-F1 on the mapped classes, the excluded counts, and the in-distribution and unseen-disaster (leave-one-event-out)
Silo 1 numbers for context.

## 4. Real vs simulated inputs

| Input | Real | Simulated / assumed (labelled in outputs) |
|---|---|---|
| Building footprints and true damage | xBD labels | — |
| Predicted damage probabilities | Silo 2 models (committed runs) | — |
| Hazard | ShakeMap, NCEI runups, HURDAT2 track | Michael wind field (parametric approximation); runup interpolation between points |
| Roads | OSM (pre-event snapshot) | Edge impairment rule near damaged buildings or in the hazard footprint |
| Exposure | Population grid or census (if adopted) | Occupants per building if no population data |
| Facilities | OSM locations; HIFLD fields for Michael | Missing beds / trauma level / fleet sizes → stated defaults |
| Medical demand | Palu: Hazus earthquake casualty rates (cited) | Palu: the xBD → Hazus state mapping, building type, time of day. Hurricane: P(needs assistance / evacuation \| damage state) for residential buildings, and occupancy. Both: patient realisation (seeded RNG). Every one of these is run at ×0.5 and ×2 |
| Incident timing (replay) | Event time, imagery and tweet timestamps where real | Patient arrival times within the horizon |

## 5. Assumptions (all labelled in outputs)

1. Palu only: Hazus earthquake casualty rates apply to xBD damage states via the mapping in 3.4, with one assumed
   building type. The hurricane uses an assistance / evacuation demand model, never earthquake rates. Every assumed
   parameter is run at ×0.5 and ×2, and conclusions must hold across that range (3.4).
2. Patients are realised once per building from the expected casualties (seeded) and shared across all methods.
3. Ambulance fleet size per station and hospital capacity are defaults where no real field exists.
4. Road travel speeds come from OSM `maxspeed` or the road class. Edges next to destroyed or major-damage buildings, or
   inside a hazard threshold, are slowed or closed by a stated rule.
5. The planning horizon is 72 h with no new resources arriving (the scenario boundary).
6. The OSM snapshot date is recorded. Present-day OSM is not the 2018 network; this is a stated limitation.

## 7. Hurricane event choice: harvey vs florence vs michael (evidence from the feasibility script)

Filled from `results/silo3_feasibility/feasibility/metrics.json` (commit c953fd6, clean tree, run 2026-11-09). No
switch away from michael happens until the user confirms.

| Criterion | harvey | florence | michael |
|---|---|---|---|
| xBD pairs / buildings / footprint | 309 / 23,014 / 161 km² | 317 / 6,446 / 126 km² | 339 / 22,686 / 136 km² |
| Damage mix, all pairs (no / minor / major / destroyed) | 11,423 / 2,663 / 8,238 / 401 | 4,689 / 132 / 1,245 / 54 | 14,588 / 5,207 / 1,902 / 757 |
| Test pairs, split seeds 0 / 1 / 2 | 41 / 41 / 49 | 47 / 42 / 43 | 44 / 52 / 45 |
| Test buildings, seed 0 (no / minor / major / destroyed) | 2,638 / 146 / 259 / 13 | 1,236 / 21 / 20 / **1** | 2,222 / 571 / 139 / 38 |
| Test buildings, seed 1 | 1,535 / 395 / 418 / 56 | 318 / 14 / 217 / 7 | 1,795 / 582 / 132 / 51 |
| Test buildings, seed 2 | 828 / 1,077 / 3,272 / 68 | 971 / 38 / 224 / 4 | 932 / 481 / 88 / 45 |
| HumAID tweets (measured from the files; train / dev / test) | **9,112** (6,378 / 929 / 1,805) | **6,264** (4,384 / 639 / 1,241) | none (not in HumAID) |
| HumAID labels after mapping: excluded ("requests or urgent needs"); HumAID's rescue/volunteering/donation class (mapped to Silo 1 donation) | 333 excluded; 2,823 rescue/donation | 54 excluded; 1,478 rescue/donation | — |
| HIFLD hospitals within 25 km (open; BEDS filled; TRAUMA filled; HELIPAD filled) | 127 (114; 126; 28; 127) | 7 (7; 7; 2; 7) | 6 (6; 5; 1; 6) |
| HIFLD hospitals within 50 km | 156 | 19 | 9 |
| OSM drivable km; road km per km² | 7,480; 46.3 | 1,736; 13.8 | 2,550; 18.8 |
| Share of buildings within 100 m / 250 m of a drivable road | 88.9% / 97.2% | 85.1% / 95.3% | 95.9% / 99.7% |
| OSM within 25 km: hospitals (with `beds` tag) / fire stations / ambulance stations | 112 (69) / 304 / 8 | 8 (1) / 58 / 4 | 9 (0) / 21 / 1 |
| Track: closest approach to the footprint; max Vmax within 300 km | 154 km; 115 kt | 47 km; 90 kt | **26 km; 140 kt** |
| Rmax (EBTRK) available near the region | 20 of 20 points | 11 of 11 | 4 of 4 (10–15 nm) |
| USGS STN high-water marks | **unavailable**: the STN Services API now redirects to the STN web app (HTML); the documentation page returns 403 | unavailable (same) | unavailable (same) |
| Hazard type that caused the xBD damage | flooding (rain), far from the track | flooding (rain / surge) | wind + surge, at landfall |

### Recommendation: hurricane-harvey (confirmed by the user on 2026-11-09)

Applying the rule stated beforehand, in order:

1. **Text layer.** Harvey (9,112 tweets) and Florence (6,264) qualify; Michael has none.
2. **Test size with all 4 classes.**
   - Harvey has all four classes in every seed, though destroyed is small: 13, 56 and 68 buildings.
   - Florence is very thin: seed 0's test set has 1 destroyed, 20 major and 21 minor buildings.
   - Harvey is clearly stronger.
3. **Real hospital fields.**
   - Harvey has 127 HIFLD hospitals within 25 km, with BEDS filled for 126 and TRAUMA for 28.
   - Florence has 7, Michael 6.
   - Harvey is the richest.
4. **Usable hazard aligned with the tiles.**
   - Harvey's xBD damage is rain flooding 154 km from the track, so the track and wind field are not its hazard.
   - The flood evidence would be the USGS high-water marks, and the API is currently unavailable.
   - Florence has the same problem.
   - Michael is the best aligned (landfall 26 km away, Rmax available), but it fails criterion 1.
5. **Tie-break** (major + destroyed share of all buildings): Harvey 8,639 / 23,014; Florence 1,299 / 6,446; Michael
   2,659 / 22,686. Harvey is the highest.

**Harvey wins on criteria 1–3 and 5.**

Trade-offs to weigh before confirming:
- **Hazard layer.** Harvey's two-phase planning (phase C) needs a flood source in place of STN. Options: the STN web app's
  manual export, or a state high-water-mark service (e.g. the Texas GLO / TNRIS layer). Until then, Harvey's
  hazard-only phase is weaker than Michael's wind field would be.
- **Capacity pressure.** With 127 hospitals nearby, capacity limits rarely bind around Harvey. Michael's 6 hospitals
  would make dispatch decisions harder and more interesting. Harvey's regret is likely to be driven more by travel time
  and access than by capacity.
- **The text test.** It runs on Harvey's 9,112 tweets as an unseen-disaster test either way, so it is not lost if the
  planner showcase stays on Michael.

### Palu (kept; no text layer): measured

- **Shaking.** The reviewed USGS ShakeMap (0.0167° ≈ 1.8 km grid) covers 100% of the buildings, with MMI 7.65–9.24
  (median 8.72) at building locations.
  - **The mean MMI is nearly the same for every damage class** (8.62–8.74; destroyed 8.62 vs no-damage 8.74).
  - At this resolution shaking does not separate damaged from undamaged buildings inside the footprint. That fits
    damage driven by the tsunami and liquefaction.
  - A hazard-only plan for Palu should therefore use the runup points and the coastline, not the ShakeMap.
- **Runups.** 291 NCEI records; 172 lie inside the footprint (median runup 3.7 m, max 10.7 m).
- **Damage mix.** 25,455 no / **1** minor / 571 major / 4,966 destroyed. Minor damage is essentially absent, so any
  per-class metric for minor damage on Palu is undefined, and planner demand comes from major + destroyed.
- **Roads and facilities.**
  - 2,137 drivable km, with 92.9% of buildings within 100 m of a drivable road.
  - OSM lists 15 hospitals within 25 km (none with a `beds` tag) and **no fire or ambulance stations**. Response bases
    will be a labelled assumption.

### Harvey flood layer: measured (2026-11-09)

Source: USGS data release doi:10.5066/F7VH5N3N, inundation layers for the Brazos, San Bernard and San Jacinto basins.
It was downloaded by hand, since ScienceBase blocks automated access, and every file is in the manifest. The STN
portals (Flood Event Viewer, STN Data Portal) now require a USGS sign-in.

Measured by `experiments/silo3_harvey_flood.py` (results/silo3_feasibility/harvey_flood, commit b2d5a99):

- **Only 2,274 of 23,014 xBD Harvey buildings (9.9%) lie inside a mapped boundary.** The flood status of the other
  90.1% is **unknown**: they are not mapped, which does not mean dry. Only two reaches overlap the buildings, the upper
  Brazos (1,295 buildings) and San Jacinto (979); the San Bernard reaches and the lower Brazos overlap none.
- **Inside the mapped area, inundation tracks damage.** Share inundated: no-damage 56.6%, minor 71.9%, major 93.3%,
  destroyed 72.9% (59 destroyed buildings mapped).
- **High-water marks:** 5 of the release's HWM points lie inside the xBD footprint.
- **Depth at buildings:** to be read with the pinned raster library (`rasterio==1.4.3`, added 2026-11-10). The two
  Brazos depth folders both hold a file named `brazos_lower_depth.tif`, but the files differ (different SHA-256).

**Decision (user, 2026-11-10): option 2.**
- **Hazard-only prior for Harvey = a rainfall proxy everywhere**, labelled as a proxy: storm-total rainfall
  (2017-08-25 to 09-01) at each building, from the NOAA/NWS Stage IV daily precipitation analysis (download pending
  approval).
- **The USGS layer is only a cross-check.** On the 2,274 mapped buildings, report how well the rainfall proxy agrees
  with mapped inundation (inundated vs not) and with mapped flood depth.
- **Rule, stated before the numbers:** if that agreement is weak, Harvey's hazard-only plan is reported as weak, and
  Palu carries the two-phase (hazard-only → imagery) result.
- **Cross-check rules, confirmed by the user on 2026-11-11 and recorded here before any number was computed:**
  1. **Resolution first.** Report the number of distinct Stage IV cells covering the 2,274 mapped buildings. If it is
     **fewer than 10**, the cross-check is **"uninformative"** (rainfall cannot resolve variation within the
     footprint), and Harvey's hazard-only plan treats the hazard as **uniform**.
  2. **Otherwise**, compute the AUC (proxy for inundated vs not-inundated mapped buildings) and the Spearman
     correlation (proxy vs mapped depth at inundated buildings), each with a **95% CI from a cluster bootstrap over
     rainfall cells** (cells are resampled, not buildings; seeded, labelled simulated).
  3. **Bands**, per metric:

     | Band | AUC | Spearman |
     |---|---|---|
     | no useful signal | < 0.60 | < 0.30 |
     | weak | 0.60 – 0.70 | 0.30 – 0.50 |
     | usable | ≥ 0.70 | ≥ 0.50 |

     - A metric whose CI crosses a band edge is **"inconclusive"**.
     - Overall: "inconclusive" if either metric is; otherwise "no useful signal" if either metric is in that band;
       otherwise "weak" if either is; "usable" only if both are.
  4. **Only "usable" lets Harvey's hazard-only plan stand.** Anything else ("uninformative", "no useful signal",
     "weak", "inconclusive") means **Palu carries the two-phase result**.
- (Superseded: the single-threshold rule proposed on 2026-11-10, AUC < 0.60 or Spearman < 0.30 = weak.)
- **Data:** Stage IV daily files 2017-08-25 to 09-01 (8 GeoTIFFs, in the manifest). Band 1 is the observation in
  inches, on the ~4.76 km HRAP grid. That grid is coarse next to the 161 km² footprint, so the buildings fall in few
  rainfall cells; the script reports how many.
- **Code:** `experiments/silo3_harvey_rain.py`.
- **Outcome (run 2026-11-11 at 2fbe564; `results/silo3_feasibility/harvey_rain/metrics.json`):**
  - Rule 1: 24 distinct Stage IV cells cover the 2,274 mapped buildings (≥ 10), so the cross-check is computed.
  - AUC, rainfall proxy vs mapped inundation: 0.607, 95% cluster-bootstrap CI 0.446–0.702. The CI crosses band
    edges: **inconclusive**.
  - Spearman, proxy vs mapped depth: −0.23, CI −0.50 to 0.12. The whole CI is below 0.30: **no useful signal**.
  - **Verdict: inconclusive.** Under rule 4, Harvey's hazard-only plan does not stand, and **Palu carries the
    two-phase (hazard-only → imagery) result**. Harvey keeps a planner showcase with imagery-derived damage only.
  - Information only, not part of the rule: the proxy's AUC for major + destroyed vs no + minor damage over all
    classified buildings is 0.515.

### Planner defaults: sources (2026-11-09)

Every default is in the ×0.5 / ×2 grid. The status column follows `src/planner/assumptions.py`.

**All sourced defaults are normal-operations figures** (routine EMS calls, normal offload times, a peacetime fleet,
census households). None describes a disaster day. Disaster-day realism comes from the sensitivity range, not from
the defaults: a conclusion is reported only if it holds from ×0.5 to ×2 of every parameter.

| Parameter | Default | Status | Source |
|---|---|---|---|
| on-scene time | 15.5 min | sourced | Medrano et al., Prehosp Emerg Care 2023;27(1):46–53 (NEMSIS 2016–2019): urban ground on-scene interval, mean 15.50 ± 10.46 min (severe trauma) |
| hospital handover (offload) | 28.9 min | sourced | Feldmeier et al., JAMA Netw Open 2024;7(12):e2451022: median monthly hospital-level APOT 28.9 min (IQR 14.9–46.3), California 2021–2023 |
| ambulances per station | 1.03 | sourced | Houston Fire Department station list (accessed 2026-11-09): 92 full-time Ambulance + Medic units over 89 active stations; a 2026 snapshot used for 2017 |
| road speeds | OSM, ×1.0 | data + assumption | OSM `maxspeed` tags, with missing values imputed per highway type (osmnx); the ×1.0 factor is an assumption |
| occupants per building | 2.73 | reported | Persons per household (Census QuickFacts, Harris County, 2019–2023), used as an approximation of occupants per building; it underestimates multi-unit buildings. Seen in a search result (census.gov refused automated access), so the value needs re-checking; Fort Bend not checked |
| P(assist \| damage state) | 0 / 0.02 / 0.2 / 0.6 | assumption | none found |
| bed fraction of HIFLD BEDS | 0.1 | assumption | candidate: national hospital occupancy (NCHS, Health, United States); not used until verified |
| default beds (no BEDS field) | 50 | assumption | Palu only |
| road impairment factor | 3.0 | assumption | to be replaced by the flood layer where it exists |

Palu uses the same EMS figures as transferred values (no Indonesian source found yet), and its response bases are an
assumption.

Recommendation rule (stated before the numbers):
- prefer the event with a text layer (HumAID tweets);
- adequate xBD test size, with all 4 damage classes present;
- real hospital fields;
- usable hazard data aligned with the tiles.

Ties are broken by the share of destroyed + major damage, since that drives planner demand.

### Palu planner model: fixed 2026-12-05, before any comparison with xBD damage

User decisions of 2026-12-05. Everything below was committed before the first end-to-end run.

**Region**
- **Buildings:** each split seed's TEST pairs only, the only buildings every Silo 2 method predicted out of sample.
  Un-classified buildings and buildings without own pixels are dropped and counted.
- **Dropped (2026-12-06):** the union of the test sets of seeds 0–2. The leave-Palu-out design replaces it
  (`docs/LEAVE_PALU_OUT.md`).

**What each input sees**
- **True demand:** generated from the TRUE damage of ALL region buildings, including those a method failed to detect.
- **Imagery methods:** a method plans only for the buildings its stage 1 detected (≥ 50% of the building's pixels
  localised). Undetected buildings count as undamaged in its demand and road beliefs.
- **Hazard-only plan:** assumes the pre-event building inventory is known.

**Casualties (primary)**
- **Source:** Hazus 6.1 earthquake indoor casualty rates per damage state, building type URML (closest to confined
  masonry with unreinforced clay brick; assumption).
- **Ambulance demand:** severities 2 + 3. Complete damage mixes in the 15% collapse share. xBD → Hazus mapping:
  minor → slight, major → extensive, destroyed → complete.
- **Label:** "damage-state proxy; Palu 2018 was earthquake + tsunami + liquefaction".
- **Scope (2026-12-06):** the model counts injuries from building damage, using the Hazus earthquake rates. Tsunami
  drowning is **not** modelled: the Hazus tsunami method depends on evacuation timing, not on damage states (next
  bullet).
- **Hazus Tsunami method (Hazus 6.1 Tsunami Technical Manual, Sect. 6.3):** keyed on evacuation timing (pedestrian
  travel time to safety, arrival and warning times, community preparedness) and on block population in the
  inundation zone. The injury/fatality split uses a 2 m depth criterion. It does not use building damage states, so
  our inputs cannot drive it, and it is **not** added as a variant.

**Occupancy**
- **Source:** GHS-POP R2023A, E2020 for Palu, allocated to xBD buildings by footprint area within each grid cell.
- **Cross-check, not calibration:** BPS Kota Palu Dalam Angka 2019 (2018 population projection).
- **Variant:** kecamatan persons per household × 1 household per building, in the sensitivity analysis.
- **Limitation to verify:** residential population misses people at the coast at about 18:02 local time on
  28 Sep 2018.

**Kecamatan area check (cross-check (b)), 2026-12-06, 30-minute timebox**
- **Data:**
  - OSM admin_level-6 polygons (`osm/palu-tsunami_admin_boundaries.geojson`), areas from
    `results/silo3_plan/occupancy_check/palu-tsunami` (UTM);
  - BPS Kota Palu Dalam Angka 2019, Table 1.1.1 (km²).
- **Coverage:** the 8 OSM polygons tile the OSM Kota Palu boundary exactly (no overlap, no gap, 383.35 km²).

| BPS kecamatan | BPS km² | OSM polygon labelled | OSM km² | OSM / BPS |
|---|---|---|---|---|
| Palu Barat | 8.28 | "Ulujadi" | 8.07 | 0.97 |
| Ulujadi | 40.25 | "Palu Barat" | 48.71 | 1.21 |
| Tatanga | 14.95 | Tatanga | 13.86 | 0.93 |
| Palu Selatan | 27.38 | Palu Selatan | 19.76 | 0.72 |
| Palu Timur | 7.71 | Palu Timur | 6.42 | 0.83 |
| Mantikulore | 206.80 | Mantikulore | 195.67 | 0.95 |
| Palu Utara | 29.94 | Palu Utara | 30.70 | 1.03 |
| Tawaeli | 59.75 | Tawaeli | 60.15 | 1.01 |
| Kota Palu | 395.06 | Palu | 383.35 | 0.97 |

- **Finding 1, a label swap in the OSM data.** The OSM names "Palu Barat" and "Ulujadi" are on each other's polygons.
  - **Evidence:**
    - the BPS map (PETA WILAYAH KOTA PALU, p. iii of the same publication) draws Ulujadi as the large area west of
      the bay and Palu Barat as the small area at the head of the bay next to Palu Timur. The OSM "Palu Barat"
      polygon is the large western one (centroid 119.795 E); OSM "Ulujadi" is the small one (119.849 E);
    - BPS Table 2.2.4 lists Ulujadi's kelurahan as Buluri, Donggala Kodi, Kabonena, Silae, Tipo and Watusampu
      (the west-coast villages), and Palu Barat's as Balaroa, Baru, Kamonji, Lere, Siranindi and Ujuna;
    - the areas match only when swapped (8.07 vs 8.28 km²);
    - so does the GHS-POP population. Swapped: 50,032 vs BPS 63,251 (0.79) and 25,601 vs 28,190 (0.91). As
      labelled: 0.40 and 1.77.
- **Finding 2, unresolved residuals.** Even after the swap, three kecamatan differ from BPS by more than 15% in
  area: Ulujadi +21%, Palu Selatan −28% and Palu Timur −17%.
  - Neither source says where its boundary lines come from, and the timebox ended without a reconciliation.
  - **Cross-check (b) is therefore recorded as UNRESOLVED** at kecamatan level.
  - The city-level check stands: GHS-POP / BPS = 1.010 inside the OSM Kota Palu boundary (area ratio 0.97).
- **Consequences of the swap before it was corrected:**
  - **Primary occupancy (GHS-POP):** does not use kecamatan names. Not affected.
  - **Household-size variant (`household_occupants`):** affected. 10,530 xBD buildings in true Palu Barat got
    Ulujadi's 4.02 persons per household instead of 4.33 (−7%). 4,728 buildings in true Ulujadi got 4.33 instead of
    4.02 (+8%). This touched one sensitivity variant (`occupancy_household_size`) of the Palu run of 2026-12-06.
  - **Per-kecamatan rows of the occupancy check and the hospital table:** affected. The Palu Barat and Ulujadi rows
    were swapped.
- **Correction applied (decision of 2026-12-09):** a documented data correction in the boundary loader
  (`src/planner/occupancy.py`, `KECAMATAN_RELABEL` / `load_kecamatan`).
  - It is keyed on the OSM relation ids: 4274696, named "Palu Barat" in OSM, becomes Ulujadi; 4278549, named
    "Ulujadi" in OSM, becomes Palu Barat.
  - It checks the OSM name first, so a corrected OSM extract makes the loader fail instead of swapping the names back.
    The test is `tests/test_kecamatan_relabel.py`.
  - The occupancy check and the household-size variant both use it.
  - The occupancy check was re-run at clean d8fb309 from the `UrbanFL-plan` worktree. Its household-variant inputs
    over all event buildings: Palu Barat 10,530 xBD buildings × 4.33 persons per household, Ulujadi 4,728 × 4.02.
    The planner records the per-seed counts under `context.<seed>.household_variant_inputs`.
  - The residuals of finding 2 are unchanged. Cross-check (b) stays UNRESOLVED.

**Hospitals per kecamatan: the cleaned OSM layer vs BPS Table 4.2.4 (2018 facility counts, not post-event status)**

From `results/silo3_plan/occupancy_check/palu-tsunami` (d8fb309, relabel applied). The listing has each hospital's
coordinates and OSM tags.

| kecamatan | OSM hospitals in the polygon | BPS general hospitals | BPS maternity | BPS puskesmas |
|---|---|---|---|---|
| Palu Barat (OSM relation 4278549) | 1: RS Al-khairaat | 2 | 1 | 1 |
| Ulujadi (OSM relation 4274696) | 1: RS Anutapura | 0 | 0 | 1 |
| Tatanga | 0 | 2 | 0 | 2 |
| Palu Selatan | 1: Puskesmas Birobuli | 3 | 1 | 3 |
| Palu Timur | 5: RS Annisa, RS Bhayangkara, RS Woodward, RS Budi Agung, one unnamed | 2 | 2 | 1 |
| Mantikulore | 3: RS Korem 132, RSUD Undata, RSU Tadulako | 2 | 0 | 2 |
| Palu Utara | 0 | 1 | 0 | 1 |
| Tawaeli | 0 | 0 | 0 | 1 |
| **Kota Palu** | **11** (10 general, 1 puskesmas) | **12** | **4** | **12** |
| Outside Kota Palu (within 25 km) | 2: RSUD Kalelota, RSUD Tora Belo | | | |

- **The two layers agree on the city total of general hospitals (10 vs 12) but not on their placement.** OSM
  concentrates them in Palu Timur (5 vs 2) and has none in Tatanga, Palu Utara or Palu Selatan (BPS 2, 1 and 3).
- **Most puskesmas are absent from the OSM layer by design.** The cleaning rule keeps hospital-tagged features.
- **Neither source gives functional status after the earthquake.** Bed capacity is an assumption in the
  sensitivity grid.
- **One caveat on the placement:** a hospital near a kecamatan border may sit in a different kecamatan on the BPS
  map. Only the counts above come from code.

**Hazard-only prior: rule fixed before any comparison**
- **Inputs:** NOAA NCEI runup records of the event and the OSM coastline (today's map). d is the building's distance
  to the nearest coastline.
- **Height:** H = inverse-distance-weighted (power 1) runup height over the 3 nearest records with a height within
  5 km; 0 if there is none.
- **Inundation distance:** L = the same IDW of the recorded horizontal inundation distance. Where no record within
  5 km has one, L = the median of all recorded inundation distances of the event (a data constant).
- **Option A (primary):** depth = H × max(0, 1 − d / (f·L)).
- **Option B (robustness variant):** depth = H if d ≤ f·L, else 0.
- **f:** the inundation-distance factor, 1.0, in the ×0.5 / ×2 grid.
- **Reporting:** the prior's AUC against true major + destroyed damage is reported, and **never used to tune
  anything**.

**Fragility: choice made before any comparison**

| | Mas et al. 2020, field survey (FS) | Lahcene et al. 2021 |
|---|---|---|
| Damage data | Field survey (Paulik et al. 2019) | Same survey database |
| n | 307 | 124 (fit subset) |
| Depth | Interpolated surface from surveyed flow-depth points | Simulated (TUNAMI two-layer) |
| Curve | One "damaged" class (complete + unrepairable partial) | Three ordinal states, logit GLM in ln(depth) |
| Parameters | Stated in the text (mean 0.318, sd 0.748 of ln depth; log-normal, confirmed by the stated 0.69 at 2 m) | Stated in the text (Table E2) |

- **Primary: Lahcene, simulated-depth coefficients.** The demand model needs the full damage-state distribution: the
  Hazus rates for extensive and complete damage differ by a factor of about 27, and Mas's single class would need an
  extra split assumption.
- **Variant: Mas FS.** Its "damaged" class maps to xBD major + destroyed (labelled mapping), split by the Lahcene
  ratio P(≥ ds3) / P(≥ ds2) at the same depth.
- **Mas et al. built their depth surface by interpolating survey points,** the same idea as Option A.
- **Their satellite-based curves show damage at zero depth,** i.e. earthquake and liquefaction damage that a
  tsunami-only prior cannot capture by construction.
- **Copernicus GLO-30 DEM: approved 2026-12-06 as a hazard-prior SENSITIVITY variant only.** The committed primary
  prior (Option A above) is unchanged.
  - **Variant:** depth = runup height H − ground elevation (instead of the distance taper).
  - **Data:** one tile, `Copernicus_DSM_COG_10_S01_00_E119_00_DEM`, which covers the whole Palu xBD footprint.
    - Downloaded 2026-12-09 after your approval: 13,911,654 B, SHA-256 `c245f6da…55d1`, recorded in the manifest.
    - It lives at `C:\data\external\copernicus_dem\`, outside the repo.
    - **Not used by any code yet.** It is implemented as a hazard-prior sensitivity variant in Phase C, after
      `planner-freeze`, and the frozen design does not include it.
  - **Licence (read 2026-12-09):** "Licence for the use of the Copernicus WorldDEM-30", an annex to the ESA Copernicus
    Contributing Mission data access licence (issue 21/02/2025).
    - Free. Reproduction, distribution and adaptation are allowed. Use implies acceptance (Art. 1).
    - Any figure or table derived from it carries the Art. 6(b) notice: "produced using Copernicus WorldDEM-30 ©
      DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European
      Union and ESA; all rights reserved".
    - Redistributing the tile itself would need the Art. 6(a) notice and the Art. 6(c) liability sentence. Not
      planned: the tile stays out of the repo.
    - Cite doi:10.5270/ESA-c5d3d65.
  - **Known bias:** GLO-30 is a **surface** model (rooftops, trees), not bare ground. Elevations are too high in
    built-up and vegetated areas, so the variant's depth is biased **low** exactly where the buildings are. The bias
    is stated with every result of the variant.
  - **Fallback:** NASADEM / SRTM (public domain), also a surface model.

**Network and facilities**
- **Roads:** the OSM drive network refetched over the hull of buildings + hospitals + 2 km (today's map, not
  2018's). Facilities and zones are snapped to the largest strongly connected component; unreachable pairs and
  facilities more than 500 m from the graph are reported.
- **Hospitals:** OSM, cleaned by the stated rule; the BPS Table 4.2.4 comparison is in
  `results/silo3_plan/occupancy_check`. Since 2026-12-09 the rule also drops primary-care features (names starting
  with "Puskesmas" or "Klinik") and flags unnamed hospital features that are kept (see "Data-only fix" below).
- **Ambulance bases:** at the hospitals (assumption: OSM has no fire or ambulance stations in Palu).

**Conclusion rule:** a comparison (e.g. "method A has lower regret than B") is reported only if its sign holds at the
default and at both ends of every assumption, and in the occupancy, Option B and Mas variants.

**Primary outcomes (2026-12-05, set after a single-seed smoke run, before the end-to-end run):**
- untreated patients at 24 h and 72 h;
- the mean time to treatment over ALL patients, with every untreated patient counted at the horizon (restricted
  mean).

The mean over treated patients only is still reported, but it is not primary: in the smoke run, a plan that treated
far fewer patients showed a lower treated-only mean (survivor bias). The smoke run looked at outcomes, not at any
comparison between methods.

### Closed-loop dispatch: rules fixed 2026-12-06, before any closed-loop run

**Why it was added (disclosed in the paper).** Two design changes were made after seeing results:
- **Closed loop:** added after the first end-to-end results (open loop, commit f01545b). Even the oracle left
  27.7 of 64 patients untreated on average at 72 h. The cause was the open-loop design, not the inputs: visits were
  fixed in advance from rounded expected demand, zones with expected demand below about 0.5 were never planned, and
  nothing re-planned once patients were found. That is a design flaw.
- **Restricted-mean time to treatment:** adopted as a primary outcome after the seed-0 smoke test (above).

Both changes are disclosed in the paper's methods. The open loop stays, as an ablation.

**Closed-loop rules**
1. **Beliefs:**
   - Each input gives a continuous expected demand e_z per zone (the same expected-demand computation as the open
     loop) and its believed travel times.
   - There is no rounding and no visit count, so a zone with e_z = 0.2 is eligible.
2. **Initial dispatch at t = 0:** teams leave their bases one at a time, in fleet order. Each takes the zone with
   the highest score (rule 5). Each team sent to a zone lowers that zone's remaining belief by 1, which may go
   below 0. A zone is eligible while its remaining belief is above 0.
3. **On arrival:**
   - The zone's true patients are revealed.
   - The arriving team handles one patient with the existing dispatch and bed rules: on-scene time, nearest
     hospital with a free bed on the true graph, handover.
   - That zone's belief becomes its observed state, i.e. the true number of untreated patients still there minus
     the teams already heading to it.
   - Other zones' beliefs are not updated. This is a limitation: no spatial learning from what is found.
4. **Re-tasking:** an idle team (after handover, after an empty zone, or after a no-bed outcome) re-tasks by rule 5.
   Travel is executed on the true graph.
5. **Score:** remaining belief / (believed travel minutes from the team's current place + on-scene minutes), the
   open-loop priority score with the team's position in place of the base. Ties go to the lowest zone id.
   - **Interpretation (stated):** the user's rule is "the unvisited zone with the highest expected demand per
     believed travel minute". A visited zone whose observed state still has untreated patients competes on the same
     score with its observed count. Otherwise patients already found would be abandoned.
   - The on-scene term keeps the score finite for a team already at the zone, as in the open loop.
6. **Stops:**
   - **Cut-off zone:** if the chosen zone is unreachable on the true graph from the team's place, the zone is marked
     cut off and dropped for every team. Its patients count as untreated, and the attempt counts as an unreachable
     visit.
   - **No reachable bed:** a zone from which no hospital with a free bed is reachable is dropped likewise (no_bed).
   - **End:** a team stops when no zone has a remaining belief above 0. The simulation ends at the 72 h horizon.
7. **Unchanged:** the same 24 h / 72 h horizons, oracle (true damage, true roads), hazard prior, inputs, primary
   outcomes and the 30 variants. Regret is measured against the closed-loop oracle on the same draw.

**Draws and reporting (both loops)**
- **Draws:** 200 seeded patient draws per seed, the same draws for every input and both loops. Plans and beliefs
  are computed once per input.
- **Summaries:** the mean over draws per seed, then mean ± sd over the 3 seeds.
- **Conclusions:** by sign robustness across the 30 variants (the conclusion rule above). **No p-values from 3
  seeds.**
- **Open loop:** re-run with 200 draws, unchanged otherwise.

### Diagnosis and pre-registered additions: 2026-12-09, committed before the planner-freeze run

**Diagnosis of the closed loop** (`tools/silo3_zero_belief.py`, `results/silo3_plan/palu-tsunami/diagnosis`, clean
4afda71, default assumptions). It reproduces the committed closed-loop untreated regrets exactly, per seed and input.
- **FedAvg+FT's 8.50 does not come from zero beliefs.** Per seed it is 21.16 / 4.33 / 0.01.
  - FT has no zero-belief zone with true demand in any seed.
  - The loss is in zones FT believes are cut off that are reachable on the true graph. Its damage probabilities
    close roads under the closure rule, and the closed loop never sends a team to a zone believed unreachable.
  - Seed 0: 4 zones believed cut off, 2 truly cut off. The other 2 hold 26.95 patients on average, never picked up.
    Seed 1: 5 believed, 4 truly; the fifth holds 4.33.
- **Zero-belief zones with true demand:**
  - centralized: one zone in seeds 0 and 1 (0.76 and 0.12 patients). The cause is the stage-1 mask: all 2–3
    buildings undetected;
  - hazard prior: 11 / 14 / 8 zones (depth 0, so no damage predicted), holding 13.4 / 33.1 / 1.7 reachable patients;
  - none from the demand computation: every zone has occupants.
- **Regret is never clipped** (plain differences). Negative per-draw regret occurs because the oracle uses the same
  greedy rule and is not an optimum:
  - closed loop: on time to treatment only;
  - open loop: also on untreated.
- **Beds bind in seed 0** (65 beds, 70.1 patients). The closed-loop oracle leaves 5.79 patients in reachable zones
  through no-bed drops.

**Pre-registered additions** (code in this commit; the rules above stay primary and unchanged):
1. **Occupancy-only input (`occupancy_only`).**
   - Belief per building = occupants × the region-wide mean ambulance-demand rate per occupant under the true damage,
     r̄ = Σ occ·rate(true state) / Σ occ.
   - It has the oracle's expected total but no damage location, every building is "detected", and its roads are
     believed intact.
   - It tests whether damage information beats knowing where people live.
   - New comparisons: each Silo 2 method vs occupancy_only, and hazard vs occupancy_only.
2. **Sweep-fallback ablation (`closed_sweep`), labelled post-hoc.**
   - Same as the closed loop, except: when every remaining zone the input believes reachable has zero belief, an idle
     team goes to the nearest (believed minutes) unvisited zone no team is heading to. Patients found there are
     served as usual. Zones the input believes are cut off are not swept.
   - Regret is against the oracle under the same rule.
   - From the diagnosis it is NOT expected to change FedAvg+FT's loss, which sits in zones it believes are cut off.
3. **Fleet size:** already varied. `ambulances_per_base` is in the x0.5 / x2 grid: 7 / 13 / 27 teams for 13 bases.
   Nothing added.
4. **Reachable vs unreachable untreated.**
   - Per draw, `unreachable_patients` = patients in zones cut off on the true graph (unreachable from every base and
     hospital, or no hospital reachable from them), the same for every input.
   - `untreated_reachable_<h>` = untreated − unreachable. Its regret equals the untreated regret, because the
     unreachable count is common to all inputs on a draw.
   - Per seed: the cut-off zones (count, ids, buildings, oracle expected demand, mean patients).
5. **Exploratory operator output: cut-off detection per input.**
   - Predicted: zones the input believes are cut off with its expected demand > 0 ("needs non-road access").
   - True: zones cut off on the true graph with oracle expected demand > 0.
   - Reported: precision and recall per input and seed, in every variant. No conclusion rule; descriptive.
6. **Time-to-treatment regret** (restricted mean, 24 h and 72 h), already primary, is reported for the closed loop
   with its sign robustness next to untreated.
7. **Unchanged:** the conclusion rule, 200 draws, 3 seeds, 30 variants. The household-size variant now uses the
   corrected kecamatan names.

**Palu is the development event.** The run after this commit (both loops, the sweep ablation, all inputs including
occupancy_only, 200 draws, launched from the clean `UrbanFL-plan` worktree) is the last Palu design run. After it, the
planner design is frozen at the tag `planner-freeze`. Harvey and the leave-Palu-out planner evaluations use it
unchanged.

### Data-only fix 2026-12-09: hospital cleaning (tag `planner-freeze-2`)

**No planner rule changes.** The dispatch rules, inputs, outcomes, variants, draws, seeds and the conclusion rule are
those of `planner-freeze`. Only the hospital input data changed.

**Why.** The hospital list in the occupancy check showed that the cleaned OSM layer still held a primary-care
centre, Puskesmas Birobuli (`node/1570532173`), tagged `amenity=hospital`. A puskesmas is a community health centre,
not a hospital that receives ambulance patients. It was a base and a bed pool in the `planner-freeze` run (80f24e5).
- **Rule added to `src/planner/facilities.py::clean_osm`:** drop features whose name starts with "Puskesmas" or
  "Klinik" (case-insensitive; only a name *starting* with the word drops, so "RS Klinik Utama" stays). Dropped
  features are listed with their OSM ids under `cleaning.primary_care_dropped`.
- **Kept but flagged:** the unnamed hospital feature `way/1031524797` (identity unverified), listed under
  `cleaning.flagged_unnamed_kept`.
- **Effect on Palu:** 13 → 12 hospitals, so 12 ambulance bases, and the default fleet and bed pool shrink with them.

**Re-run.** The Palu development run is repeated unchanged apart from the data, from the clean `UrbanFL-plan`
worktree, with the summary/detail writer (`src/planner/summary.py`). Every headline number that changed vs 80f24e5
and every sign flip in the robustness tables are listed by `tools/silo3_compare_runs.py`. The planner design is
re-tagged `planner-freeze-2` ("data-only: hospital cleaning; no planner rule changes"); Harvey and the leave-Palu-out
planner evaluations use `planner-freeze-2`.

**Outcome** (run at clean 2b9dfae, results ae37af4; `results/silo3_plan/palu-tsunami/e2e/compare_80f24e5.md`):
- 231 headline numbers changed, as expected with 12 teams and 60 beds instead of 13 and 65.
- **No robustness verdict changed:** 87 of 180 comparisons hold in all variants, as before.
- **One default sign flipped:** closed-loop FedAvg vs centralized, restricted mean 24 h, −0.22 → +0.42 min. It was
  never robust.
- **Diagnosis re-run at 2b9dfae:** the same mechanisms and counts. Development findings:
  `docs/paper/silo3_dev_findings.md`.

**Limitations (stated with every Palu planner result):**
- **The OSM hospital layer is today's map (2026), not 2018's.** Inside Palu city it has 10 general hospitals after
  cleaning (counts per kecamatan in the occupancy check); the 25 km planning layer has 11 named general hospitals
  plus the flagged unnamed feature. BPS 2018 (Table 4.2.4) lists 12 hospitals in Palu; the OSM layer maps none in
  Palu Selatan, Tatanga or Palu Utara.
- **Post-earthquake hospital function is not modelled:** every hospital is assumed functional with its full bed
  share. Hospitals damaged in the 2018 earthquake are not removed.
- **Operator override** (marking a hospital closed, adding a field facility) is planned for the Phase E dashboard.

## 6. Next steps (when free commit memory > 3 GB; no planner code before approval)

1. Write and commit `experiments/silo3_feasibility.py`, which records for both regions:
   - xBD tile footprints;
   - the OSM graph statistics and road coverage vs building density;
   - facility counts by tag;
   - the hazard–tile overlap: ShakeMap grid extent, runup points inside the footprint, track distance to the tiles.
2. Fill the **pending** cells from that script's JSON, and re-check the **to verify** rows on their sources.
3. With your approval: download the HIFLD archive, the ShakeMap grid, the OSM extracts, the HumAID event files and the
   Hazus Earthquake Technical Manual (sizes stated before each download).
