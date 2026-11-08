# Public release repository: plan (not built)

Written 2026-11-08. The working repository `Revanth574/UrbanFL` is **private** and keeps its history. Results record
commit hashes, so history is not rewritten. Old commits contain CrisisNLP tweet texts, which QCRI's terms require us to
keep confidential, so the working repository can never be made public again. A public release is therefore a
**separate, new repository** built from a clean export with no shared history.

## What goes in

| Content | How | Notes |
|---|---|---|
| Code | `src/fl`, `experiments/` (current pipeline), `tests/`, `tools/` | The legacy prototype (`src/federated`, `src/orchestrator.py`, …) and `frontend/` only if they work without bundled data |
| Text data | **Tweet IDs + labels + split files only**: `data/splits/*.json`, plus a per-event `tweet_id → label` table | The CrisisNLP terms allow sharing tweet IDs. No tweet text, no derived text files, no embedding caches |
| Imagery | **No xBD images or label files.** A script and instructions to fetch xBD from xView2 after registration | xBD is non-commercial and share-alike (stated as CC BY-NC-SA 4.0 by secondary sources), and access needs registration. Pair IDs and split files are fine to include |
| Results | `results/**/*.json` (metrics, summaries, per-building records, probabilities) | The guard test checks they contain IDs only, no text. Large `.npz` probability files stay in, or move to a release asset if size matters |
| Figures | `paper/figures/*.png` | Generated from results JSON only |
| External data | `docs/EXTERNAL_DATA.md` with official URLs, licences and the SHA-256 of what we used | No third-party files are copied in. `tools/fetch_external.ps1` re-downloads what can be automated and lists the manual ones |
| Docs | README with obtain-the-data steps per dataset, `CLAUDE.md` rules, `docs/ROADMAP.md`, protocol docs, model cards | Each dataset section: official source, licence, citation, what to place where |

## How it is built

1. Make a fresh directory and `git init`, with no shared history.
2. Copy files with an explicit allow-list script (`tools/make_public_release.ps1`, to be written). Never copy the
   working tree wholesale.
3. Before the first commit, run checks that refuse to proceed if any of these is found:
   - tweet text, via the same guard as `tests/test_no_tweet_text.py`, applied to every tracked file;
   - any file under `data/real/`, `data/cache/` or `frontend/public/xbd/`;
   - any `.npy`, `.pt` or `.tar*`;
   - files larger than a set size.
4. Run the full test suite in the release tree. Tests needing the private data skip with a clear message.
5. A results-reproduction check on a small public subset, using tweets re-hydrated by the user.
6. LICENSE for the code (to be chosen by the user, e.g. MIT or Apache-2.0), with dataset licences listed separately in
   README. Data stays under its own licences.

## Per-dataset "obtain it" instructions (README)

| Dataset | Official source | What the user places where |
|---|---|---|
| CrisisNLP crowdflower v2 | crisisnlp.qcri.org (request and terms) | The TSVs into `C:\data\external\crisisnlp\…` (configurable) |
| HumAID | Hugging Face `QCRI/HumAID-events` (CC BY-NC-SA 4.0) or Dataverse | `C:\data\external\humaid\…` |
| xBD | xview2.org (registration) | `xbd_root` (see `src/fl/config.py`) |
| USGS ShakeMap, NOAA NCEI, NHC HURDAT2, CIRA EBTRK, FEMA Hazus manual | fetched by `tools/fetch_external.ps1` | automatic |
| HIFLD Open Hospitals | DataLumos doi:10.3886/E239108V1 (sign-in) | `C:\data\external\hifld\` |
| OSM | fetched by `experiments/silo3_feasibility.py` (ODbL) | automatic |

## Open decisions (the user's)

- The code licence.
- Whether the legacy prototype and the dashboard are included.
- When to release (after the freeze tag, or after the report).
