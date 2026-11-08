# Silo 3 v2: planner feasibility and plan (roadmap phase B)

Status, 2026-11-08: **plan only, no planner code.** The desk research below was done with web access on 2026-11-08,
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
- **The hurricane: harvey, florence or michael**, chosen by the evidence comparison in section 7. hurricane-michael
  stays the working choice until the user confirms a switch.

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

`experiments/silo3_feasibility.py` fills this table. No switch away from michael happens until the user confirms.

| Criterion | harvey | florence | michael |
|---|---|---|---|
| xBD test pairs and buildings (split seeds 0–2), damage mix (no / minor / major / destroyed) | pending | pending | pending |
| HumAID tweets for the event (QCRI/HumAID-events; the dataset card reports train/dev/test; the measured count comes from the script) | card: 6,378 / 929 / 1,805; measured: pending | card: 4,384 / 639 / 1,241; measured: pending | none (not in HumAID) |
| HumAID label distribution after the mapping | pending (script; data downloaded) | pending | — |
| HIFLD hospitals within the region; share with BEDS / TRAUMA filled (snapshot 2024-06-30; file in place, see manifest) | pending (script) | pending | pending |
| OSM drivable road km; share of xBD buildings within 100 m / 250 m of a drivable road; facility counts | pending | pending | pending |
| Hazard data | USGS STN high-water marks (count within the region) | USGS STN high-water marks | HURDAT2 track + 34/50/64-kt radii; Rmax from EBTRK (downloaded) |
| Hazard type vs xBD damage | flooding (rain / surge) | flooding | wind + surge |

Recommendation rule (stated before the numbers):
- prefer the event with a text layer (HumAID tweets);
- adequate xBD test size, with all 4 damage classes present;
- real hospital fields;
- usable hazard data aligned with the tiles.

Ties are broken by the share of destroyed + major damage, since that drives planner demand.

## 6. Next steps (when free commit memory > 3 GB; no planner code before approval)

1. Write and commit `experiments/silo3_feasibility.py`, which records for both regions:
   - xBD tile footprints;
   - the OSM graph statistics and road coverage vs building density;
   - facility counts by tag;
   - the hazard–tile overlap: ShakeMap grid extent, runup points inside the footprint, track distance to the tiles.
2. Fill the **pending** cells from that script's JSON, and re-check the **to verify** rows on their sources.
3. With your approval: download the HIFLD archive, the ShakeMap grid, the OSM extracts, the HumAID event files and the
   Hazus Earthquake Technical Manual (sizes stated before each download).
