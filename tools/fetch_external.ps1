# Download the approved external datasets (user approval 2026-11-08) to C:\data\external\<source>\ (outside the repo)
# and write the manifest: docs/external_data_manifest.json + docs/EXTERNAL_DATA.md (SHA-256, URL, access date, licence).
# Re-running skips files already present with the recorded hash. Region-dependent sources (OSM, NCEI runups, USGS STN
# high-water marks) are fetched by experiments/silo3_feasibility.py, which appends them to the same manifest.
# Manual downloads (sites that block automated access) are listed with status "manual" until the file is placed.
param([string]$Root = "C:\data\external", [string]$Repo = (Split-Path $PSScriptRoot -Parent))
$ErrorActionPreference = "Stop"
$ShakeUs = "https://earthquake.usgs.gov/product/shakemap/us1000h3p4/us/1543306574233/download"
$ShakeAtlas = "https://earthquake.usgs.gov/product/shakemap/us1000h3p4/atlas/1594396557034/download"
$PD = "Public domain (U.S. Government work)"
$items = @(
  @{ source = "usgs_shakemap"; file = "us1000h3p4/us_1543306574233/grid.xml"; url = "$ShakeUs/grid.xml"; licence = "$PD; USGS ShakeMap, NEIC version, review status 'reviewed'" },
  @{ source = "usgs_shakemap"; file = "us1000h3p4/us_1543306574233/uncertainty.xml.zip"; url = "$ShakeUs/uncertainty.xml.zip"; licence = $PD },
  @{ source = "usgs_shakemap"; file = "us1000h3p4/us_1543306574233/info.json"; url = "$ShakeUs/info.json"; licence = $PD },
  @{ source = "usgs_shakemap"; file = "us1000h3p4/atlas_1594396557034/grid.xml"; url = "$ShakeAtlas/grid.xml"; licence = "$PD; USGS ShakeMap ATLAS version, 'not reviewed by a scientist'" },
  @{ source = "usgs_shakemap"; file = "us1000h3p4/atlas_1594396557034/uncertainty.xml"; url = "$ShakeAtlas/uncertainty.xml"; licence = $PD },
  @{ source = "usgs_shakemap"; file = "us1000h3p4/atlas_1594396557034/info.json"; url = "$ShakeAtlas/info.json"; licence = $PD },
  @{ source = "humaid"; file = "HumAID_data_v1.0.tar.gz"; browser_only = $true; url = "https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/A7NVF7"; licence = "Harvard Dataverse doi:10.7910/DVN/A7NVF7: 'CC0 license with the following additional/modified terms and conditions'. Access requested 2026-11-08, pending owner approval; NOT USED (the QCRI Hugging Face per-event copy, source humaid/hf_QCRI_HumAID-events, is used instead)." },
  @{ source = "fema_hazus"; file = "fema_hazus-earthquake-model-technical-manual-6-1.pdf"; url = "https://www.fema.gov/sites/default/files/documents/fema_hazus-earthquake-model-technical-manual-6-1.pdf"; licence = "FEMA publication ($PD)" },
  @{ source = "nhc_hurdat2"; file = "hurdat2-1851-2025-092326.txt"; url = "https://www.nhc.noaa.gov/data/hurdat/hurdat2-1851-2025-092326.txt"; licence = "NOAA NHC ($PD)" },
  @{ source = "cira_ebtrk"; file = "EBTRK_AL_final_1851-2021_new_format_02-Sep-2022-1.txt"; url = "https://rammb2.cira.colostate.edu/wp-content/uploads/2020/11/EBTRK_AL_final_1851-2021_new_format_02-Sep-2022-1.txt"; licence = "CIRA/RAMMB Extended Best Track (Colorado State University with NOAA); terms per README" },
  @{ source = "cira_ebtrk"; file = "EBTRK_README_v3.0.2_16-Oct-2022.txt"; url = "https://rammb2.cira.colostate.edu/wp-content/uploads/2020/11/EBTRK_README_v3.0.2_16-Oct-2022.txt"; licence = "CIRA/RAMMB" },
  @{ source = "crisisnlp"; file = "MANUAL"; url = "https://crisisnlp.qcri.org (CrisisNLP CrowdFlower v2; Imran, Mitra, Castillo, LREC 2016)"; licence = "QCRI CrisisNLP terms of use (Terms of use.txt in the dataset): research on humanitarian computing only; 'You will keep the contents of these dataset(s) confidential (you can always share the tweet-ids)'; delete on request or at the end of the research; cite the paper. Tracked in the repo until 2026-11-08, then moved here byte-identical (verified against the committed git blobs); the repo keeps tweet IDs and labels only (data/crisisnlp_ids/)."; manual = $true },
  @{ source = "hifld"; file = "MANUAL"; url = "https://doi.org/10.3886/E239108V1"; licence = "HIFLD Open Hospitals (ORNL / DHS), snapshot 2024-06-30, archived on DataLumos/ICPSR 2025-10-22 (HIFLD Open deactivated 2025-08-26); U.S. Government data. Download needs an ICPSR sign-in: manual download, then re-run this script"; manual = $true },
  @{ source = "usgs_harvey_inundation"; file = "MANUAL"; accessed = "2026-11-09"; url = "https://doi.org/10.5066/F7VH5N3N (ScienceBase items Brazos 5aa02374e4b0b1c392e68400, San Bernard 5aa023c4e4b0b1c392e68705, San Jacinto 5aa023ebe4b0b1c392e6881b)"; licence = "$PD; USGS data release 'Data Used to Characterize Peak Streamflows and Flood Inundation Resulting from Hurricane Harvey ... August-September 2017' (2018). Downloaded by hand: sciencebase.gov blocks automated access (Cloudflare check). Zips extracted by the user; the zip archives themselves were not kept"; manual = $true },
  @{ source = "mas2020"; file = "MANUAL"; accessed = "2026-12-05"; url = "https://doi.org/10.1007/s00024-020-02501-4 (Mas et al. 2020, Pure Appl. Geophys. 177, 2437-2455)"; licence = "CC BY 4.0 (open access, stated in the article). Placed by the user (Springer blocks automated download)"; manual = $true },
  @{ source = "bps_palu"; file = "MANUAL"; accessed = "2026-12-05"; url = "https://palukota.bps.go.id (BPS Kota Palu, Kota Palu Dalam Angka 2019, catalog 1102001.7271, publication 7271.1903)"; licence = "BPS terms printed in the publication: announcing, distributing, communicating or copying part or all of it for commercial purposes without written permission from BPS-Statistics Indonesia is prohibited. Used for non-commercial research, cited. PDF placed by the user (the BPS site refuses automated access); the CSVs are extracted from it by tools/extract_planner_tables.py"; manual = $true },
  @{ source = "planner_sources"; file = "MANUAL"; accessed = "2026-11-09"; url = "https://houstontx.gov/fire/about/firestations.html"; licence = "City of Houston web page, snapshot kept only to make the ambulance-per-station count reproducible (src/planner/assumptions.py); not redistributed"; manual = $true }
)
# HumAID, QCRI's own per-event Hugging Face copy, pinned to one commit (public, not gated). Card licence: header
# 'cc-by-nc-sa-4.0', text 'cc-by-nc-4.0' (inconsistent; the stricter CC BY-NC-SA 4.0 is applied: non-commercial, share-alike).
$HfSha = "2e7ea23332006f075068b90d401b178d847b447a"
$HfLic = "CC BY-NC-SA 4.0 (applied: the stricter of the two statements on the dataset card, which says cc-by-nc-sa-4.0 in its header and cc-by-nc-4.0 in its text). Source: QCRI/HumAID-events @ $HfSha (Hugging Face, public). Non-commercial, share-alike, attribution: cite Alam et al., ICWSM 2021. Tweet texts stay outside the repo."
$HumaidEvents = @("california_wildfires_2018", "canada_wildfires_2016", "cyclone_idai_2019", "ecuador_earthquake_2016",
    "greece_wildfires_2018", "hurricane_dorian_2019", "hurricane_florence_2018", "hurricane_harvey_2017", "hurricane_irma_2017",
    "hurricane_maria_2017", "hurricane_matthew_2016", "italy_earthquake_aug_2016", "kaikoura_earthquake_2016",
    "kerala_floods_2018", "maryland_floods_2018", "midwestern_us_floods_2019", "pakistan_earthquake_2019",
    "puebla_mexico_earthquake_2017", "srilanka_floods_2017")
$items += @{ source = "humaid"; file = "hf_QCRI_HumAID-events/README.md"; url = "https://huggingface.co/datasets/QCRI/HumAID-events/resolve/$HfSha/README.md"; licence = $HfLic }
foreach ($ev in $HumaidEvents) { foreach ($sp in "train", "dev", "test") {
    $items += @{ source = "humaid"; file = "hf_QCRI_HumAID-events/$ev/$sp.json"; url = "https://huggingface.co/datasets/QCRI/HumAID-events/resolve/$HfSha/$ev/$sp.json"; licence = $HfLic }
} }
# NOAA/NWS Stage IV daily precipitation analysis (12Z-12Z, CONUS GeoTIFF), Harvey 2017-08-25 .. 2017-09-01: the
# hazard-only rainfall proxy for Harvey (docs/SILO3_V2_PLAN.md, user decision 2026-11-10; download approved).
foreach ($day in 25..31 + 1) {
    $ymd = if ($day -ge 25) { "201708$day" } else { "2017090$day" }
    $ym = $ymd.Substring(0, 4) + "/" + $ymd.Substring(4, 2) + "/" + $ymd.Substring(6, 2)
    $items += @{ source = "noaa_stageiv"; file = "nws_precip_1day_$($ymd)_conus.tif"; url = "https://water.noaa.gov/resources/downloads/precip/stageIV/$ym/nws_precip_1day_$($ymd)_conus.tif"; licence = "NOAA/NWS ($PD); Stage IV daily (12Z-12Z) precipitation analysis, CONUS" }
}
# GHS-POP R2023A (JRC), 3 arc-second (~90 m) residential population grid, the epoch nearest each event (user decision
# 2026-12-05): Palu 2018 -> E2020, Harvey 2017 -> E2015. Tiles are 10 x 10 degrees on a grid offset by 0.9 degrees
# (R10 spans 10.9 S - 0.9 S): Palu's buildings (0.99 S - 0.70 S, 119.80 - 119.93 E) need R9_C30 and R10_C30;
# Harvey's (29.44 - 30.06 N, 95.68 - 95.34 W) need R6_C9. Occupancy for the planner.
$GhsBase = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_POP_GLOBE_R2023A"
$GhsLic = "CC BY 4.0 (c) European Union 1995-2026, per the dataset's copyright.txt; cite Schiavina, Freire, Carioli, MacManus (2023), GHS-POP R2023A, JRC"
foreach ($t in @(@{ e = "E2020"; tile = "R9_C30" }, @{ e = "E2020"; tile = "R10_C30" }, @{ e = "E2015"; tile = "R6_C9" })) {
    $name = "GHS_POP_$($t.e)_GLOBE_R2023A_4326_3ss_V1_0_$($t.tile).zip"
    $items += @{ source = "ghsl_ghs_pop"; file = $name; url = "$GhsBase/GHS_POP_$($t.e)_GLOBE_R2023A_4326_3ss/V1-0/tiles/$name"; licence = $GhsLic }
}
# Documents read for the planner's demand and hazard models (2026-12-05)
$items += @{ source = "fema_hazus"; file = "Hazus_6.1_Tsunami_Model_Technical_Manual.pdf"; url = "https://www.fema.gov/sites/default/files/documents/Hazus_6.1_Tsunami_Model_Technical_Manual.pdf"; licence = "FEMA publication ($PD)" }
$items += @{ source = "papers"; file = "lahcene2021_nhess-21-2313-2021.pdf"; url = "https://nhess.copernicus.org/articles/21/2313/2021/nhess-21-2313-2021.pdf"; licence = "CC BY 4.0 (Lahcene et al. 2021, Nat. Hazards Earth Syst. Sci. 21, 2313-2344, doi:10.5194/nhess-21-2313-2021)" }
# Copernicus DEM GLO-30 (user decision 2026-12-06): hazard-prior SENSITIVITY variant only; the primary prior is unchanged.
# One 1x1 degree tile covers the Palu xBD footprint (lon 119.795-119.928, lat -0.990 to -0.703). Download approved by
# the user on 2026-12-09 (13,911,654 B by HEAD request on 2026-12-06). Licence read before download (2026-12-09): ESA
# Copernicus Contributing Mission data access licence (issue 21/02/2025), annex "Licence for the use of the Copernicus
# WorldDEM-30" (COP-DEM-GLO-30-F): free; reproduction, distribution, adaptation allowed; use implies acceptance (Art. 1);
# notices of Art. 6 (a)-(c) required. The S3 endpoint needs --ssl-no-revoke on this machine (curl exit 35 otherwise).
$CopDem = "Copernicus_DSM_COG_10_S01_00_E119_00_DEM"
$items += @{ source = "copernicus_dem"; file = "$CopDem.tif"; curl_extra = "--ssl-no-revoke";
             url = "https://copernicus-dem-30m.s3.eu-central-1.amazonaws.com/$CopDem/$CopDem.tif";
             licence = "Copernicus DEM GLO-30 Public (COP-DEM-GLO-30-F), Licence for the use of the Copernicus WorldDEM-30 (annex to the ESA Copernicus Contributing Mission data access licence, issue 21/02/2025; read 2026-12-09): free; reproduction, distribution, communication to the public, adaptation allowed; use implies acceptance (Art. 1). Notice when distributing (Art. 6a): '$([char]0xA9) DLR e.V. 2010-2014 and $([char]0xA9) Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved'. Adapted or modified data (Art. 6b): 'produced using Copernicus WorldDEM-30 $([char]0xA9) DLR e.V. 2010-2014 and $([char]0xA9) Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved'. When redistributing (Art. 6c): 'The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM-30'. No implied endorsement (Art. 6d). Research citation: doi:10.5270/ESA-c5d3d65. A surface model (DSM): includes buildings and vegetation" }
$manifestPath = Join-Path $Repo "docs\external_data_manifest.json"
$old = @{}
if (Test-Path $manifestPath) { (Get-Content $manifestPath -Raw | ConvertFrom-Json).entries | ForEach-Object { $old["$($_.source)/$($_.file)"] = $_ } }
$entries = New-Object System.Collections.Generic.List[object]
foreach ($it in $items) {
    $dir = Join-Path $Root $it.source
    New-Item -ItemType Directory -Force $dir | Out-Null
    if ($it.manual) {
        $files = Get-ChildItem $dir -File -Recurse -ErrorAction SilentlyContinue
        if (-not $files) { $entries.Add([ordered]@{ source = $it.source; file = "(manual download pending)"; url = $it.url; licence = $it.licence; status = "manual" }); continue }
        foreach ($f in $files) {
            $rel = $f.FullName.Substring($dir.Length + 1).Replace('\', '/')
            $st = if ($it.source -eq "crisisnlp") { "moved out of the repo (byte-identical to the tracked blob)" } else { "manual download" }
            $entries.Add([ordered]@{ source = $it.source; file = $rel; url = $it.url; licence = $it.licence; status = $st; bytes = $f.Length;
                                     sha256 = (Get-FileHash $f.FullName -Algorithm SHA256).Hash.ToLower();
                                     accessed = $(if ($it.accessed) { $it.accessed } else { $f.LastWriteTime.ToString("yyyy-MM-dd") }) })
        }
        continue
    }
    $path = Join-Path $dir $it.file
    New-Item -ItemType Directory -Force (Split-Path $path -Parent) | Out-Null
    $key = "$($it.source)/$($it.file)"
    if ((Test-Path $path) -and $old.ContainsKey($key) -and $old[$key].sha256 -eq (Get-FileHash $path -Algorithm SHA256).Hash.ToLower()) {
        $kept = $old[$key]; $kept.licence = $it.licence; $kept.url = $it.url   # metadata always from this script
        $entries.Add($kept); "keep  $key"; continue
    }
    if (Test-Path $path) {           # placed by hand (e.g. a site that needs terms accepted in a browser)
        $entries.Add([ordered]@{ source = $it.source; file = $it.file; url = $it.url; licence = $it.licence; status = "manual download";
                                 bytes = (Get-Item $path).Length; sha256 = (Get-FileHash $path -Algorithm SHA256).Hash.ToLower();
                                 accessed = (Get-Item $path).LastWriteTime.ToString("yyyy-MM-dd") })
        "found $key (placed manually)"; continue
    }
    if ($it.pending_approval) {      # listed with its size; never fetched until the user approves the download
        $entries.Add([ordered]@{ source = $it.source; file = $it.file; url = $it.url; licence = $it.licence;
                                 status = "not downloaded (awaits download approval; $($it.pending_approval))" })
        "pend  $key"; continue
    }
    if ($it.browser_only) {          # the API answers 403 without accepting the dataset terms in a browser
        $entries.Add([ordered]@{ source = $it.source; file = $it.file; url = $it.url; licence = $it.licence;
                                 status = "not downloaded (access request pending owner approval)" })
        "manual $key"; continue
    }
    $extra = @(); if ($it.curl_extra) { $extra = @($it.curl_extra) }
    curl.exe -sSL --fail --retry 5 --retry-delay 10 --retry-all-errors @extra -o "$path.part" $it.url
    if ($LASTEXITCODE -ne 0) { Remove-Item "$path.part" -ErrorAction SilentlyContinue; $entries.Add([ordered]@{ source = $it.source; file = $it.file; url = $it.url; licence = $it.licence; status = "FAILED (curl exit $LASTEXITCODE)" }); "FAIL  $key"; continue }
    Move-Item -Force "$path.part" $path
    $entries.Add([ordered]@{ source = $it.source; file = $it.file; url = $it.url; licence = $it.licence; status = "downloaded";
                             bytes = (Get-Item $path).Length; sha256 = (Get-FileHash $path -Algorithm SHA256).Hash.ToLower(); accessed = (Get-Date -Format "yyyy-MM-dd") })
    "ok    $key  $((Get-Item $path).Length) B"
}
$fetchedLists = @((Join-Path $Repo "results\silo3_feasibility\feasibility\fetched_files.json"),   # region-dependent
                   (Join-Path $Repo "results\silo3_plan\osm\fetched_files.json"))                   # planner OSM refetch
foreach ($fetched in $fetchedLists) { if (Test-Path $fetched) {
    foreach ($f in (Get-Content $fetched -Raw | ConvertFrom-Json)) {
        $key = "$($f.source)/$($f.file)"
        if (-not ($entries | Where-Object { "$($_.source)/$($_.file)" -eq $key })) { $entries.Add($f) }
    }
} }
$manifest = [ordered]@{ root = $Root; note = "Files live outside the repo; this manifest is the record. SHA-256 of the file as stored."; entries = $entries }
[IO.File]::WriteAllText($manifestPath, ($manifest | ConvertTo-Json -Depth 5), (New-Object System.Text.UTF8Encoding $false))
$md = @("# External data manifest", "", "Generated by ``tools/fetch_external.ps1`` (and ``experiments/silo3_feasibility.py`` for region-dependent sources).",
        "Files are stored under ``$Root\<source>\``, outside the repo.", "",
        "| Source | File | Status | Bytes | SHA-256 | Accessed | URL | Licence |", "|---|---|---|---|---|---|---|---|")
foreach ($e in $entries) { $md += "| $($e.source) | $($e.file) | $($e.status) | $($e.bytes) | ``$($e.sha256)`` | $($e.accessed) | $($e.url) | $($e.licence) |" }
$md += @("", "## Terms that restrict redistribution", "",
         "**CrisisNLP CrowdFlower v2** (QCRI, ``Terms of use.txt`` shipped with the dataset), quoted exactly:", "",
         "> - You will use the data only for research on humanitarian computing;",
         "> - You will keep the contents of these dataset(s) confidential (you can always share the tweet-ids);",
         "> - The dataset(s) will be deleted by you upon our request at any time (you can always keep the tweet-ids);",
         "> - The dataset(s) will be deleted by you upon completion of the research (you can always keep the tweet-ids);",
         "> - You will cite the corresponding paper in derived publications;", "",
         "So the repository keeps tweet IDs and labels only (``data/crisisnlp_ids/``). The TSVs live under ``$Root\crisisnlp\``, and ``tests/test_no_tweet_text.py`` fails if any tweet text is tracked again.",
         "", "**HumAID**: CC BY-NC-SA 4.0 (applied; the stricter of the two statements on the dataset card). Non-commercial, share-alike, attribution. The texts are not redistributed here.")
[IO.File]::WriteAllLines((Join-Path $Repo "docs\EXTERNAL_DATA.md"), [string[]]$md, (New-Object System.Text.UTF8Encoding $false))
"manifest: $($entries.Count) entries -> $manifestPath"
