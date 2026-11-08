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
  @{ source = "humaid"; file = "HumAID_data_v1.0.tar.gz"; browser_only = $true; url = "https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/A7NVF7"; licence ="Harvard Dataverse doi:10.7910/DVN/A7NVF7: 'CC0 license with the following additional/modified terms and conditions' (terms text truncated in the API; read them on the dataset page before any redistribution). Hugging Face mirrors state CC BY-NC(-SA) 4.0." },
  @{ source = "fema_hazus"; file = "fema_hazus-earthquake-model-technical-manual-6-1.pdf"; url = "https://www.fema.gov/sites/default/files/documents/fema_hazus-earthquake-model-technical-manual-6-1.pdf"; licence = "FEMA publication ($PD)" },
  @{ source = "nhc_hurdat2"; file = "hurdat2-1851-2025-092326.txt"; url = "https://www.nhc.noaa.gov/data/hurdat/hurdat2-1851-2025-092326.txt"; licence = "NOAA NHC ($PD)" },
  @{ source = "cira_ebtrk"; file = "EBTRK_AL_final_1851-2021_new_format_02-Sep-2022-1.txt"; url = "https://rammb2.cira.colostate.edu/wp-content/uploads/2020/11/EBTRK_AL_final_1851-2021_new_format_02-Sep-2022-1.txt"; licence = "CIRA/RAMMB Extended Best Track (Colorado State University with NOAA); terms per README" },
  @{ source = "cira_ebtrk"; file = "EBTRK_README_v3.0.2_16-Oct-2022.txt"; url = "https://rammb2.cira.colostate.edu/wp-content/uploads/2020/11/EBTRK_README_v3.0.2_16-Oct-2022.txt"; licence = "CIRA/RAMMB" },
  @{ source = "hifld"; file = "MANUAL"; url = "https://doi.org/10.3886/E239108V1"; licence = "HIFLD Open Hospitals (ORNL / DHS), snapshot 2024-06-30, archived on DataLumos/ICPSR 2025-10-22 (HIFLD Open deactivated 2025-08-26); U.S. Government data. Download needs an ICPSR sign-in: manual download, then re-run this script"; manual = $true }
)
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
            $entries.Add([ordered]@{ source = $it.source; file = $rel; url = $it.url; licence = $it.licence; status = "manual download"; bytes = $f.Length;
                                     sha256 = (Get-FileHash $f.FullName -Algorithm SHA256).Hash.ToLower(); accessed = $f.LastWriteTime.ToString("yyyy-MM-dd") })
        }
        continue
    }
    $path = Join-Path $dir $it.file
    New-Item -ItemType Directory -Force (Split-Path $path -Parent) | Out-Null
    $key = "$($it.source)/$($it.file)"
    if ((Test-Path $path) -and $old.ContainsKey($key) -and $old[$key].sha256 -eq (Get-FileHash $path -Algorithm SHA256).Hash.ToLower()) {
        $entries.Add($old[$key]); "keep  $key"; continue
    }
    if (Test-Path $path) {           # placed by hand (e.g. a site that needs terms accepted in a browser)
        $entries.Add([ordered]@{ source = $it.source; file = $it.file; url = $it.url; licence = $it.licence; status = "manual download";
                                 bytes = (Get-Item $path).Length; sha256 = (Get-FileHash $path -Algorithm SHA256).Hash.ToLower();
                                 accessed = (Get-Item $path).LastWriteTime.ToString("yyyy-MM-dd") })
        "found $key (placed manually)"; continue
    }
    if ($it.browser_only) {          # the API answers 403 without accepting the dataset terms in a browser
        $entries.Add([ordered]@{ source = $it.source; file = $it.file; url = $it.url; licence = $it.licence;
                                 status = "manual download pending (terms must be accepted in a browser)" })
        "manual $key"; continue
    }
    curl.exe -sSL --fail --retry 5 --retry-delay 10 --retry-all-errors -o "$path.part" $it.url
    if ($LASTEXITCODE -ne 0) { Remove-Item "$path.part" -ErrorAction SilentlyContinue; $entries.Add([ordered]@{ source = $it.source; file = $it.file; url = $it.url; licence = $it.licence; status = "FAILED (curl exit $LASTEXITCODE)" }); "FAIL  $key"; continue }
    Move-Item -Force "$path.part" $path
    $entries.Add([ordered]@{ source = $it.source; file = $it.file; url = $it.url; licence = $it.licence; status = "downloaded";
                             bytes = (Get-Item $path).Length; sha256 = (Get-FileHash $path -Algorithm SHA256).Hash.ToLower(); accessed = (Get-Date -Format "yyyy-MM-dd") })
    "ok    $key  $((Get-Item $path).Length) B"
}
$fetched = Join-Path $Repo "results\silo3_feasibility\feasibility\fetched_files.json"   # region-dependent sources
if (Test-Path $fetched) {
    foreach ($f in (Get-Content $fetched -Raw | ConvertFrom-Json)) {
        $key = "$($f.source)/$($f.file)"
        if (-not ($entries | Where-Object { "$($_.source)/$($_.file)" -eq $key })) { $entries.Add($f) }
    }
}
$manifest = [ordered]@{ root = $Root; note = "Files live outside the repo; this manifest is the record. SHA-256 of the file as stored."; entries = $entries }
[IO.File]::WriteAllText($manifestPath, ($manifest | ConvertTo-Json -Depth 5), (New-Object System.Text.UTF8Encoding $false))
$md = @("# External data manifest", "", "Generated by ``tools/fetch_external.ps1`` (and ``experiments/silo3_feasibility.py`` for region-dependent sources).",
        "Files are stored under ``$Root\<source>\``, outside the repo.", "",
        "| Source | File | Status | Bytes | SHA-256 | Accessed | URL | Licence |", "|---|---|---|---|---|---|---|---|")
foreach ($e in $entries) { $md += "| $($e.source) | $($e.file) | $($e.status) | $($e.bytes) | ``$($e.sha256)`` | $($e.accessed) | $($e.url) | $($e.licence) |" }
[IO.File]::WriteAllLines((Join-Path $Repo "docs\EXTERNAL_DATA.md"), [string[]]$md, (New-Object System.Text.UTF8Encoding $false))
"manifest: $($entries.Count) entries -> $manifestPath"
