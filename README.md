# The Great Rural Retail Realignment: US Grocery Collapse & Dollar-Store Expansion (2005–2026)

20-year federal microdata and Callaway–Sant'Anna (2021) causal econometric audit of **all 703,441 official USDA Historical SNAP Retailer records** (100.00% matched across all **3,143 US counties**), paired with US Census population estimates and Appalachian Regional Commission (ARC) classifications.

## Key Verified Findings
- **78× Surge in Dollar-Store-Dominated Counties:** Between July 2005 (uncensored window start) and entering 2026, US counties with more active dollar-chain outlets (Dollar General, Family Dollar, Dollar Tree) than all supermarkets and independent grocery stores combined rose from **20 counties (0.6%)** to **1,564 counties (49.8%)** — including **80.0% (345 / 431)** of Greater Appalachia.
- **Pennsylvania & Western PA Deep Dive:** Independent grocers fell **−37.4%** per 10k statewide (`−40.6%` in Appalachian PA) while dollar chains grew **+350.5%** per 10k; **Fayette County** lost **93.8%** of its independent grocers (`32 → 2`) and **Greene County** lost **100%** (`4 → 0`).
- **Causal Displacement (Callaway–Sant'Anna Staggered DiD + Placebo Checks):**
  - First Dollar General / Family Dollar entry within **5 miles** of rural grocery markets (`N = 2,620`) reduces local independent grocery capacity by **−3.96 pp** across Years 1–5 (`p = 0.00068`, deepening to `−5.14 pp` by Year +5), while passing parallel pre-trends (`p = 0.3358`) and a 5–10 mile spatial placebo null (`p = 0.364`).
  - Nationwide store-level exit hazard (`N = 13,826` treated stores): entry within **2 miles** raises 5-year independent grocery exit probability by **+12.23 pp** (`58.3%` vs. `46.1%`, `RR = 1.27×`, `p = 3.7e-6`).

## Contents
- `us_grocery_collapse_map.html` — Interactive 2000–2026 US county grocery-vs-dollar-store explorer
- `charts/` — Event-study DiD, national shift, and PA/Appalachia publication figures
- `data/` — Summary tables and causal estimation JSON outputs
- `PAPER.md` & `reproduce.sh` — Full econometric paper & reproduction pipeline

---

**Qedent Research** · https://witnessresearch.vercel.app · Founded by Aarav Shah
