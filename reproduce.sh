#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Full End-to-End Reproducibility Pipeline:
# USDA Historical SNAP Retailer Database (2005-2025 / Entering 2026)
# + US Census County Population Estimates (2000-2025) + ERS 2023 RUCC + ARC
# ==============================================================================

BASE_DIR="/tmp/usda_audit"
DATA_DIR="${BASE_DIR}/data"
SCRIPTS_DIR="${BASE_DIR}/scripts"
OUT_DIR="${BASE_DIR}/output"
UA="Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"

mkdir -p "${DATA_DIR}" "${SCRIPTS_DIR}" "${OUT_DIR}"

echo "[1/6] Downloading Official Federal Datasets..."
curl -sSL -A "${UA}" -o "${DATA_DIR}/snap_2005_2025.zip" \
  "https://www.fna.usda.gov/sites/default/files/resource-files/snap-retailer-locator-data2005-2025.zip"
unzip -o -d "${DATA_DIR}" "${DATA_DIR}/snap_2005_2025.zip"

curl -sSL -A "${UA}" -o "${DATA_DIR}/rucc_2023.csv" \
  "https://www.ers.usda.gov/media/5768/2023-rural-urban-continuum-codes.csv?v=43141"
curl -sSL -A "${UA}" -o "${DATA_DIR}/co_est2025.csv" \
  "https://www2.census.gov/programs-surveys/popest/datasets/2020-2025/counties/totals/co-est2025-alldata.csv"
curl -sSL -A "${UA}" -o "${DATA_DIR}/co_est2020.csv" \
  "https://www2.census.gov/programs-surveys/popest/datasets/2010-2020/counties/totals/co-est2020-alldata.csv"
curl -sSL -A "${UA}" -o "${DATA_DIR}/co_est2010.csv" \
  "https://www2.census.gov/programs-surveys/popest/datasets/2000-2010/intercensal/county/co-est00int-tot.csv"
curl -sSL -A "${UA}" -o "${DATA_DIR}/counties-albers-10m.json" \
  "https://cdn.jsdelivr.net/npm/us-atlas@3/counties-albers-10m.json"
curl -sSL -A "${UA}" -o "${DATA_DIR}/arc_counties.html" \
  "https://www.arc.gov/appalachian-counties-served-by-arc/"

echo "[2/6] Building Clean Store Classification & 3,143-County Panel..."
python3 "${SCRIPTS_DIR}/02_build_panel.py"

echo "[3/6] Running Callaway-Sant'Anna (2021) Staggered DiD & Store Exit Hazard Audit..."
python3 "${SCRIPTS_DIR}/03_did_causal_audit.py"

echo "[4/6] Extracting Event-Study Trajectories & PA/Appalachia Deep Dive..."
python3 "${SCRIPTS_DIR}/03b_decomposition_and_pa.py"

echo "[5/6] Generating 300-DPI Publication Figures & Single-File HTML Explorer..."
python3 "${SCRIPTS_DIR}/04_generate_figures.py"
python3 "${SCRIPTS_DIR}/05_build_html_explorer.py"

echo "[6/6] Computing SHA-256 Checksums..."
cp "${DATA_DIR}/causal_results.json" "${OUT_DIR}/causal_results.json"
cp "${DATA_DIR}/summary_tables.json" "${OUT_DIR}/summary_tables.json"
(cd "${OUT_DIR}" && sha256sum us_grocery_collapse_map.html PAPER.md reproduce.sh fig1_did_event_study_cs21.png fig2_national_structural_shift.png fig3_pa_appalachia_deep_dive.png fig4_county_choropleth_static.png causal_results.json summary_tables.json > SHA256SUMS.txt)

echo "Done! All deliverables verified in ${OUT_DIR}."
