"""
Extract the source tables the planner uses from their PDFs, by code (no hand transcription), with page references and
consistency checks. Run once after the PDFs are in place (C:/data/external, see docs/EXTERNAL_DATA.md):

  1. Hazus 6.1 Earthquake Technical Manual, Tables 12-3..12-7 (indoor casualty rates, % of occupants, by building type
     and structural damage state; Table 12-6 = complete without collapse, 12-7 = complete with collapse) and Table 12-8
     (collapse share of complete damage)  ->  data/planner/hazus_eq_indoor_casualty_rates.csv (in the repo: small text).
  2. BPS Kota Palu Dalam Angka 2019, Table 3.1.4 (p. 59; 2018 population and households by kecamatan; source: the
     municipal 2018 population PROJECTION, not a census) and Table 4.2.4 (p. 113; general / special / maternity
     hospitals and puskesmas by kecamatan, 2017 and 2018)  ->  CSVs next to the PDF (outside the repo: BPS terms).

    python -m tools.extract_planner_tables
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HAZUS_PDF = Path("C:/data/external/fema_hazus/fema_hazus-earthquake-model-technical-manual-6-1.pdf")
BPS_PDF = Path("C:/data/external/bps_palu/BPS7271-kota_palu_dalam_angka_2019.pdf")
HAZUS_CSV = REPO / "data" / "planner" / "hazus_eq_indoor_casualty_rates.csv"
BPS_HH_CSV = BPS_PDF.parent / "bps_palu_2019_table_3_1_4_households_2018.csv"
BPS_HOSP_CSV = BPS_PDF.parent / "bps_palu_2019_table_4_2_4_health_facilities.csv"
TYPES = ("W1", "C3L", "PC2L", "RM1L", "RM2L", "URML", "URMM", "MH")
STATES = {"12-3": "slight", "12-4": "moderate", "12-5": "extensive", "12-6": "complete_no_collapse",
          "12-7": "complete_collapse"}
KECAMATAN = ("Palu Barat", "Tatanga", "Ulujadi", "Palu Selatan", "Palu Timur", "Mantikulore", "Palu Utara", "Tawaeli")


def _pages(pdf: Path, first: int, last: int) -> dict[int, str]:
    import pypdf
    r = pypdf.PdfReader(str(pdf))
    return {i: r.pages[i - 1].extract_text() or "" for i in range(first, last + 1)}


def parse_hazus(pages: dict[int, str]) -> list[dict]:
    """Rows (table, state, type, sev1..sev4 %, collapse %, pdf page) for TYPES, walking the pages in order."""
    rows, table, collapse = [], None, {}
    for pg in sorted(pages):
        for line in pages[pg].splitlines():
            m = re.match(r"^\s*Table (12-[3-8])\b", line)
            if m:
                table = m.group(1)
                continue
            m = re.match(r"^\s*\d+\s+([A-Z0-9]+)\s+(.*)$", line)
            if not m or m.group(1) not in TYPES or table is None:
                continue
            nums = m.group(2).split()
            if table == "12-8":
                collapse[m.group(1)] = (float(nums[0].rstrip("%")), pg)
            elif table in STATES and len(nums) >= 4:
                rows.append({"table": f"Table {table}", "damage_state": STATES[table], "building_type": m.group(1),
                             **{f"severity{k + 1}_pct": float(nums[k]) for k in range(4)}, "pdf_page": pg})
    for r in rows:
        r["collapse_share_pct"], r["collapse_pdf_page"] = collapse[r["building_type"]]
    return rows


def parse_bps_households(text: str) -> list[dict]:
    rows = []
    for name in KECAMATAN:
        m = re.search(rf"\d\d\s+{re.escape(name)}\s+([\d,]+)\s+(\d+)\s+([\d,]+)", text)
        if m is None:
            raise ValueError(f"kecamatan {name} not found in Table 3.1.4")
        pop, hh = int(m.group(1).replace(",", "")), int(m.group(3).replace(",", ""))
        rows.append({"kecamatan": name, "population_2018_projection": pop, "households_2018": hh,
                     "persons_per_household": round(pop / hh, 4)})
    m = re.search(r"Palu 2018\s+([\d,]+)\s+(\d+)\s+([\d,]+)", text)
    total_pop, total_hh = int(m.group(1).replace(",", "")), int(m.group(3).replace(",", ""))
    if sum(r["population_2018_projection"] for r in rows) != total_pop or sum(r["households_2018"] for r in rows) != total_hh:
        raise AssertionError("kecamatan rows do not sum to the city totals")
    rows.append({"kecamatan": "Kota Palu (total)", "population_2018_projection": total_pop, "households_2018": total_hh,
                 "persons_per_household": round(total_pop / total_hh, 4)})
    return rows


def parse_bps_hospitals(text: str) -> list[dict]:
    def n(v):
        return 0 if v == "-" else int(v)
    rows = []
    for name in (*KECAMATAN, "Kota Palu"):
        m = re.search(rf"^{re.escape(name)}\s+((?:[\d-]+\s+){{7}}[\d-]+)\s*$", text, flags=re.M)
        if m is None:
            raise ValueError(f"{name} not found in Table 4.2.4")
        v = [n(x) for x in m.group(1).split()]
        rows.append({"kecamatan": name, "general_hospital_2017": v[0], "general_hospital_2018": v[1],
                     "special_hospital_2017": v[2], "special_hospital_2018": v[3], "maternity_2017": v[4],
                     "maternity_2018": v[5], "puskesmas_2017": v[6], "puskesmas_2018": v[7]})
    total = rows[-1]
    for k in total:
        if k != "kecamatan" and sum(r[k] for r in rows[:-1]) != total[k]:
            raise AssertionError(f"Table 4.2.4 column {k} does not sum to the city total")
    return rows


def _write(path: Path, rows: list[dict], header: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write(header)
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    hz = parse_hazus(_pages(HAZUS_PDF, 418, 425))
    _write(HAZUS_CSV, hz, "# Extracted by tools/extract_planner_tables.py from the FEMA Hazus 6.1 Earthquake Model "
                          "Technical Manual (July 2024), Tables 12-3..12-8 (public domain). Rates: % of occupants.\n")
    bps = _pages(BPS_PDF, 77, 77)[77]
    hh = parse_bps_households(bps)
    _write(BPS_HH_CSV, [{**r, "source": "BPS Kota Palu Dalam Angka 2019, Table 3.1.4, printed p. 59 (pdf p. 77); "
                                        "source of the table: Palu Municipality 2018 population projection"} for r in hh],
           "# Extracted by tools/extract_planner_tables.py. persons_per_household = population / households (the "
           "printed column is rounded to integers and is not used).\n")
    hosp = parse_bps_hospitals(_pages(BPS_PDF, 131, 131)[131])
    _write(BPS_HOSP_CSV, [{**r, "source": "BPS Kota Palu Dalam Angka 2019, Table 4.2.4, printed p. 113 (pdf p. 131); "
                                          "facility counts, not post-earthquake functional status"} for r in hosp],
           "# Extracted by tools/extract_planner_tables.py.\n")
    print(f"Hazus rows {len(hz)} -> {HAZUS_CSV}\nBPS households {len(hh)} rows -> {BPS_HH_CSV}\n"
          f"BPS health facilities {len(hosp)} rows -> {BPS_HOSP_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
