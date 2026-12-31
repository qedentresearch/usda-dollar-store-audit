import json
import numpy as np
import pandas as pd

DATA_DIR = "/tmp/usda_audit/data"
OUT_DIR = "/tmp/usda_audit/output"

panel = pd.read_parquet(f"{DATA_DIR}/county_year_panel.parquet")
counties = pd.read_parquet(f"{DATA_DIR}/counties_master.parquet")
with open(f"{DATA_DIR}/counties-albers-10m.json") as f:
    topo = json.load(f)
with open(f"{DATA_DIR}/causal_results.json") as f:
    causal = json.load(f)

# Strip unused objects from topojson (keep counties and states) to minimize size
topo_min = {
    "type": topo["type"],
    "transform": topo["transform"],
    "arcs": topo["arcs"],
    "objects": {
        "counties": topo["objects"]["counties"],
        "states": topo["objects"]["states"]
    }
}

# Build compact county metadata + 27-year arrays (2000..2026)
years = list(range(2000, 2027))
panel = panel.sort_values(["fips", "year"])

# Dict keyed by fips: [name, state, rucc, is_rural, is_app, fresh_arr, indep_arr, super_arr, dol_arr, pop_arr_int]
cty_data = {}
for fips, grp in panel.groupby("fips", sort=False):
    r0 = grp.iloc[0]
    cty_data[fips] = {
        "n": f"{r0['CTYNAME']}, {r0['state_abbr']}",
        "s": r0["state_abbr"],
        "r": int(r0["is_rural"]),
        "u": int(r0["rucc"]),
        "a": int(r0["is_appalachia"]),
        "f": grp["fresh_total"].astype(int).tolist(),
        "i": grp["indep_grocery"].astype(int).tolist(),
        "m": grp["supermarket"].astype(int).tolist(),
        "d": grp["dollar_chain"].astype(int).tolist(),
        "p": grp["pop"].round().astype(int).tolist(),
    }

# Compact causal payload for embedded interactive SVG
causal_ui = {
    "cs21_rural_5mi": causal["micromarket_cs21_5mi_rural"]["event_study"],
    "cs21_rural_5mi_meta": {
        "n": causal["micromarket_cs21_5mi_rural"]["n_units"],
        "tr": causal["micromarket_cs21_5mi_rural"]["n_treated"],
        "pre_p": causal["micromarket_cs21_5mi_rural"]["pre_trend_p"],
        "post_att": causal["micromarket_cs21_5mi_rural"]["post_1_5_att"],
        "post_p": causal["micromarket_cs21_5mi_rural"]["post_1_5_p"],
    },
    "store_2mi": causal["store_exit_2mi_all"]["horizons"],
    "store_placebo": causal["store_exit_placebo_2mi_all"]["horizons"],
}

topo_json = json.dumps(topo_min, separators=(",", ":"))
data_json = json.dumps(cty_data, separators=(",", ":"))
causal_json = json.dumps(causal_ui, separators=(",", ":"))

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>The Great Rural Retail Realignment: US Grocery Collapse vs. Dollar-Store Expansion (2000–2026)</title>
<style>
  :root {{
    --bg: #f8fafc;
    --surface: #ffffff;
    --ink: #0f172a;
    --muted: #475569;
    --border: #e2e8f0;
    --accent: #b91c1c;
    --teal: #0f766e;
    --blue: #1d4ed8;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.45;
  }}
  .header {{
    background: #0f172a;
    color: #f8fafc;
    padding: 20px 28px 18px;
    border-bottom: 3px solid #dc2626;
  }}
  .kicker {{
    font-size: 11px;
    letter-spacing: 1.4px;
    text-transform: uppercase;
    color: #f87171;
    font-weight: 700;
    margin-bottom: 6px;
  }}
  .header h1 {{
    font-family: Georgia, "Times New Roman", serif;
    font-size: 26px;
    font-weight: 700;
    line-height: 1.2;
    margin-bottom: 6px;
  }}
  .header p {{
    font-size: 13.5px;
    color: #cbd5e1;
    max-width: 980px;
  }}
  .container {{
    max-width: 1440px;
    margin: 0 auto;
    padding: 16px 20px 28px;
  }}
  .controls-bar {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 18px;
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 14px;
    box-shadow: 0 1px 3px rgba(15,23,42,0.04);
  }}
  .ctrl-group {{
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }}
  .ctrl-label {{
    font-size: 11.5px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    color: var(--muted);
  }}
  button.btn {{
    padding: 6px 12px;
    border-radius: 6px;
    border: 1px solid #cbd5e1;
    background: #fff;
    color: var(--ink);
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s;
  }}
  button.btn:hover {{ background: #f1f5f9; }}
  button.btn.active {{
    background: #0f172a;
    color: #fff;
    border-color: #0f172a;
  }}
  button.play-btn {{
    background: #dc2626;
    color: #fff;
    border-color: #dc2626;
    min-width: 84px;
  }}
  button.play-btn:hover {{ background: #b91c1c; }}
  select, input[type="text"] {{
    padding: 6px 10px;
    border-radius: 6px;
    border: 1px solid #cbd5e1;
    font-size: 12.5px;
    background: #fff;
    color: var(--ink);
  }}
  .year-slider-wrap {{
    display: flex;
    align-items: center;
    gap: 10px;
    min-width: 260px;
  }}
  #yearSlider {{ width: 170px; accent-color: #dc2626; cursor: pointer; }}
  #yearDisplay {{
    font-family: Georgia, serif;
    font-size: 24px;
    font-weight: 700;
    color: #dc2626;
    min-width: 58px;
  }}
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 10px;
    margin-bottom: 14px;
  }}
  @media (max-width: 960px) {{ .kpi-row {{ grid-template-columns: repeat(2, 1fr); }} }}
  .kpi-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 12px 14px;
    box-shadow: 0 1px 2px rgba(15,23,42,0.03);
  }}
  .kpi-title {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.5px; color: var(--muted); font-weight: 700; }}
  .kpi-val {{ font-size: 22px; font-weight: 800; margin-top: 3px; color: var(--ink); }}
  .kpi-sub {{ font-size: 11.5px; color: var(--muted); margin-top: 2px; }}
  .kpi-val.red {{ color: #b91c1c; }}
  .kpi-val.teal {{ color: #0f766e; }}
  .main-grid {{
    display: grid;
    grid-template-columns: 1fr 370px;
    gap: 14px;
    align-items: start;
  }}
  @media (max-width: 1100px) {{ .main-grid {{ grid-template-columns: 1fr; }} }}
  .map-card, .side-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px;
    box-shadow: 0 1px 3px rgba(15,23,42,0.04);
  }}
  .map-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
    flex-wrap: wrap;
    gap: 8px;
  }}
  .map-title {{ font-size: 14px; font-weight: 700; }}
  .trunc-badge {{
    font-size: 11px;
    background: #fef3c7;
    color: #92400e;
    padding: 3px 8px;
    border-radius: 5px;
    border: 1px solid #fde68a;
    display: none;
  }}
  #mapWrap {{
    position: relative;
    width: 100%;
    aspect-ratio: 975 / 610;
    background: #f8fafc;
    border-radius: 6px;
    overflow: hidden;
  }}
  #mapCanvas {{
    width: 100%;
    height: 100%;
    display: block;
    cursor: crosshair;
  }}
  #tooltip {{
    position: absolute;
    pointer-events: none;
    background: rgba(15, 23, 42, 0.95);
    color: #f8fafc;
    padding: 10px 12px;
    border-radius: 7px;
    font-size: 12px;
    min-width: 225px;
    box-shadow: 0 8px 20px rgba(0,0,0,0.28);
    display: none;
    z-index: 20;
  }}
  #tooltip .tt-name {{ font-weight: 700; font-size: 13px; margin-bottom: 4px; color: #fff; }}
  #tooltip .tt-row {{ display: flex; justify-content: space-between; gap: 12px; margin: 2px 0; }}
  .legend-bar {{
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
    justify-content: center;
    margin-top: 10px;
    font-size: 11.5px;
    color: var(--muted);
  }}
  .leg-item {{ display: flex; align-items: center; gap: 5px; }}
  .leg-swatch {{ width: 14px; height: 11px; border-radius: 2px; border: 1px solid rgba(15,23,42,0.15); }}
  .side-card h3 {{
    font-size: 14px;
    font-weight: 700;
    margin-bottom: 8px;
    padding-bottom: 6px;
    border-bottom: 1px solid var(--border);
  }}
  .search-wrap {{ position: relative; margin-bottom: 10px; }}
  .search-wrap input {{ width: 100%; }}
  #searchResults {{
    position: absolute;
    top: 100%; left: 0; right: 0;
    background: #fff;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    max-height: 180px;
    overflow-y: auto;
    z-index: 30;
    display: none;
    box-shadow: 0 6px 14px rgba(0,0,0,0.12);
  }}
  .sr-item {{ padding: 6px 10px; font-size: 12px; cursor: pointer; border-bottom: 1px solid #f1f5f9; }}
  .sr-item:hover {{ background: #eff6ff; }}
  .stat-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 7px;
    margin: 8px 0 12px;
  }}
  .stat-box {{
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 7px 9px;
  }}
  .stat-box .lbl {{ font-size: 10.5px; color: var(--muted); text-transform: uppercase; font-weight: 600; }}
  .stat-box .val {{ font-size: 15px; font-weight: 800; margin-top: 1px; }}
  .badge {{
    display: inline-block;
    font-size: 10.5px;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 10px;
    margin-right: 4px;
    background: #e2e8f0;
    color: #334155;
  }}
  .badge.rural {{ background: #fee2e2; color: #991b1b; }}
  .badge.arc {{ background: #fef3c7; color: #92400e; }}
  .causal-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
    margin-top: 14px;
  }}
  @media (max-width: 960px) {{ .causal-grid {{ grid-template-columns: 1fr; }} }}
  .causal-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
  }}
  .causal-card h3 {{ font-size: 14px; font-weight: 700; margin-bottom: 4px; }}
  .causal-card p.sub {{ font-size: 12px; color: var(--muted); margin-bottom: 10px; }}
  .footer {{
    margin-top: 16px;
    font-size: 11.5px;
    color: var(--muted);
    text-align: center;
  }}
</style>
</head>
<body>
<div class="header">
  <div class="kicker">Investigative Spatial Econometrics &bull; Official USDA SNAP + US Census (703,441 Real Stores)</div>
  <h1>The Great Rural Retail Realignment: US Grocery Collapse vs. Dollar-Store Expansion (2000–2026)</h1>
  <p>Explore all 3,143 US counties from 2000 through entering 2026. Between 2005 and 2026, counties where Dollar General, Family Dollar, and Dollar Tree outnumber all supermarkets and independent grocery stores combined surged from <strong>20</strong> to <strong>1,564 (49.8% of US counties; 80.0% of Appalachia)</strong>.</p>
</div>

<div class="container">
  <div class="controls-bar">
    <div class="ctrl-group year-slider-wrap">
      <button id="playBtn" class="btn play-btn">&#9654; Play</button>
      <input type="range" id="yearSlider" min="2000" max="2026" value="2026" step="1">
      <span id="yearDisplay">2026</span>
    </div>
    <div class="ctrl-group">
      <span class="ctrl-label">Metric:</span>
      <select id="metricSelect">
        <option value="ratio">Dollar-to-Fresh Store Ratio</option>
        <option value="fresh10k">Fresh-Produce Stores per 10k</option>
        <option value="dol10k">Dollar Chains per 10k</option>
        <option value="indep_chg">Indep. Grocery % Change vs 2005</option>
      </select>
    </div>
    <div class="ctrl-group">
      <span class="ctrl-label">Focus Region:</span>
      <button class="btn active" data-region="all">All US (3,143)</button>
      <button class="btn" data-region="rural">Rural America (1,957)</button>
      <button class="btn" data-region="appalachia">Appalachia (431)</button>
      <button class="btn" data-region="PA">Pennsylvania (67)</button>
    </div>
  </div>

  <div class="kpi-row">
    <div class="kpi-card">
      <div class="kpi-title">Active Dollar Chains</div>
      <div class="kpi-val red" id="kpiDollar">—</div>
      <div class="kpi-sub" id="kpiDollarSub">—</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-title">Fresh-Produce Stores</div>
      <div class="kpi-val teal" id="kpiFresh">—</div>
      <div class="kpi-sub" id="kpiFreshSub">—</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-title">Independent Groceries</div>
      <div class="kpi-val" id="kpiIndep">—</div>
      <div class="kpi-sub" id="kpiIndepSub">—</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-title">Dollar / Fresh Ratio</div>
      <div class="kpi-val red" id="kpiRatio">—</div>
      <div class="kpi-sub" id="kpiRatioSub">—</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-title">Dollar-Dominated Counties</div>
      <div class="kpi-val red" id="kpiDom">—</div>
      <div class="kpi-sub" id="kpiDomSub">Counties where Dollar &gt; Fresh</div>
    </div>
  </div>

  <div class="main-grid">
    <div class="map-card">
      <div class="map-header">
        <div class="map-title" id="mapTitle">Dollar-to-Fresh Store Ratio by US County (2026)</div>
        <div class="trunc-badge" id="truncBadge">2000–2004 reflects pre-2005 survivors in USDA's 20-yr release; 2005–2026 is 100% uncensored.</div>
      </div>
      <div id="mapWrap">
        <canvas id="mapCanvas" width="975" height="610"></canvas>
        <div id="tooltip"></div>
      </div>
      <div class="legend-bar" id="legendBar"></div>
    </div>

    <div class="side-card">
      <h3>County Deep-Dive Inspector</h3>
      <div class="search-wrap">
        <input type="text" id="countySearch" placeholder="Search county (e.g., Fayette, Allegheny, Mingo)...">
        <div id="searchResults"></div>
      </div>
      <div id="inspectorHeader" style="margin-bottom:6px;">
        <div style="font-size:16px;font-weight:800;" id="selName">Fayette County, PA</div>
        <div id="selBadges" style="margin-top:3px;"></div>
      </div>
      <div class="stat-grid">
        <div class="stat-box"><div class="lbl">Dollar Chains</div><div class="val" style="color:#b91c1c;" id="selDol">—</div></div>
        <div class="stat-box"><div class="lbl">Fresh-Produce</div><div class="val" style="color:#0f766e;" id="selFresh">—</div></div>
        <div class="stat-box"><div class="lbl">Indep. Groceries</div><div class="val" style="color:#1d4ed8;" id="selIndep">—</div></div>
        <div class="stat-box"><div class="lbl">Dollar / Fresh</div><div class="val" id="selRatio">—</div></div>
      </div>
      <div style="font-size:11.5px;font-weight:700;color:#475569;margin-bottom:4px;">2005–2026 Trajectory (Uncensored Window)</div>
      <svg id="sparkSvg" viewBox="0 0 330 170" style="width:100%;height:auto;background:#f8fafc;border:1px solid #e2e8f0;border-radius:6px;"></svg>
      <div style="display:flex;gap:14px;justify-content:center;font-size:11px;margin-top:5px;color:#475569;">
        <span><span style="display:inline-block;width:10px;height:3px;background:#dc2626;vertical-align:middle;margin-right:4px;"></span>Dollar Chains</span>
        <span><span style="display:inline-block;width:10px;height:3px;background:#0f766e;vertical-align:middle;margin-right:4px;"></span>Fresh-Produce</span>
        <span><span style="display:inline-block;width:10px;height:3px;background:#2563eb;vertical-align:middle;margin-right:4px;"></span>Indep. Grocers</span>
      </div>
      <div style="margin-top:12px;font-size:11.5px;color:#475569;background:#f1f5f9;padding:9px 10px;border-radius:6px;">
        <strong>Quick Jump (PA &amp; Appalachia):</strong>
        <div style="display:flex;flex-wrap:wrap;gap:5px;margin-top:5px;">
          <button class="btn" style="padding:3px 7px;font-size:11px;" onclick="selectCounty('42051')">Fayette, PA</button>
          <button class="btn" style="padding:3px 7px;font-size:11px;" onclick="selectCounty('42003')">Allegheny, PA</button>
          <button class="btn" style="padding:3px 7px;font-size:11px;" onclick="selectCounty('42129')">Westmoreland, PA</button>
          <button class="btn" style="padding:3px 7px;font-size:11px;" onclick="selectCounty('42059')">Greene, PA</button>
          <button class="btn" style="padding:3px 7px;font-size:11px;" onclick="selectCounty('54059')">Mingo, WV</button>
          <button class="btn" style="padding:3px 7px;font-size:11px;" onclick="selectCounty('21203')">Rockcastle, KY</button>
        </div>
      </div>
    </div>
  </div>

  <div class="causal-grid">
    <div class="causal-card">
      <h3>Callaway–Sant'Anna (2021) Rural 5-Mile Event Study</h3>
      <p class="sub">Local rural independent grocery capacity (% of baseline) following first Dollar General / Family Dollar entry within 5 miles (N = 2,620 rural markets; Pre-trend Wald p = 0.336; Year +5 ATT = &minus;5.14 pp, p = 0.00098).</p>
      <svg id="cs21Svg" viewBox="0 0 600 220" style="width:100%;height:auto;"></svg>
    </div>
    <div class="causal-card">
      <h3>Store-Level 1–5 Year Excess Exit Probability (&le; 2 Miles)</h3>
      <p class="sub">Matched cumulative exit probability difference for independent grocers exposed to first DG/FD entry within 2 miles (N = 13,826 treated stores; Yr 5 = +12.23 pp, RR = 1.27&times;, p = 3.7&times;10<sup>&minus;6</sup>) vs. 4-year pre-entry placebo (+2.45 pp).</p>
      <svg id="hazardSvg" viewBox="0 0 600 220" style="width:100%;height:auto;"></svg>
    </div>
  </div>

  <div class="footer">
    Data Sources: USDA FNS/FNA Historical SNAP Retailer Locator Data (2005–2025, 703,441 records, current Dec 31, 2025), US Census County Population Estimates (2000–2025 Vintage), USDA ERS 2023 Rural-Urban Continuum Codes, Appalachian Regional Commission (423 ARC Counties + 8 VA Independent Cities). Single-file offline explorer.
  </div>
</div>

<script>
const TOPO = {topo_json};
const DATA = {data_json};
const CAUSAL = {causal_json};

// Decode TopoJSON arcs -> pre-projected Albers 975x610 polygons
const sc = TOPO.transform.scale, tr = TOPO.transform.translate;
const ARCS = TOPO.arcs.map(arc => {{
  let x = 0, y = 0;
  return arc.map(d => {{ x += d[0]; y += d[1]; return [x * sc[0] + tr[0], y * sc[1] + tr[1]]; }});
}});
function decodeRing(idxs) {{
  const pts = [];
  for (const idx of idxs) {{
    const seg = idx >= 0 ? ARCS[idx] : ARCS[~idx].slice().reverse();
    for (let i = (pts.length ? 1 : 0); i < seg.length; i++) pts.push(seg[i]);
  }}
  return pts;
}}
const COUNTIES = TOPO.objects.counties.geometries.map(g => {{
  const fips = String(g.id).padStart(5, '0');
  const rings = [];
  let minX=1e9, maxX=-1e9, minY=1e9, maxY=-1e9;
  const addPoly = p => {{
    const r = decodeRing(p[0]);
    rings.push(r);
    for (const [x,y] of r) {{ if(x<minX)minX=x; if(x>maxX)maxX=x; if(y<minY)minY=y; if(y>maxY)maxY=y; }}
  }};
  if (g.type === 'Polygon') addPoly(g.arcs);
  else if (g.type === 'MultiPolygon') g.arcs.forEach(addPoly);
  return {{ fips, rings, bbox: [minX, minY, maxX, maxY] }};
}});
const STATES = TOPO.objects.states.geometries.map(g => {{
  const rings = [];
  if (g.type === 'Polygon') rings.push(decodeRing(g.arcs[0]));
  else if (g.type === 'MultiPolygon') g.arcs.forEach(p => rings.push(decodeRing(p[0])));
  return rings;
}});

// State variables
let curYear = 2026;
let curMetric = 'ratio';
let curRegion = 'all';
let selectedFips = '42051'; // Fayette County, PA
let hoveredFips = null;
let playing = false;
let playTimer = null;

const canvas = document.getElementById('mapCanvas');
const ctx = canvas.getContext('2d');
const tooltip = document.getElementById('tooltip');

function inRegion(d) {{
  if (!d) return false;
  if (curRegion === 'all') return true;
  if (curRegion === 'rural') return d.r === 1;
  if (curRegion === 'appalachia') return d.a === 1;
  if (curRegion === 'PA') return d.s === 'PA';
  return true;
}}

function metricValue(d, yi) {{
  const f = d.f[yi], ind = d.i[yi], dol = d.d[yi], pop = d.p[yi] || 1;
  if (curMetric === 'ratio') return dol / Math.max(f, 1);
  if (curMetric === 'fresh10k') return f / (pop / 10000);
  if (curMetric === 'dol10k') return dol / (pop / 10000);
  if (curMetric === 'indep_chg') {{
    const base = d.i[5]; // 2005
    if (base === 0) return ind > 0 ? 50 : 0;
    return ((ind - base) / base) * 100;
  }}
  return 0;
}}

const LEGENDS = {{
  ratio: [
    ['#0f766e', '< 0.25× (Grocery)'], ['#5eead4', '0.25–0.50×'], ['#fef08a', '0.50–1.00×'],
    ['#fb923c', '1.00–1.50× (Dollar >)'], ['#dc2626', '1.50–2.50×'], ['#7f1d1d', '≥ 2.50×']
  ],
  fresh10k: [
    ['#7f1d1d', '< 0.75 / 10k'], ['#dc2626', '0.75–1.5'], ['#fbbf24', '1.5–2.2'],
    ['#99f6e4', '2.2–3.5'], ['#0f766e', '≥ 3.5 / 10k']
  ],
  dol10k: [
    ['#f1f5f9', '0'], ['#fef08a', '0.01–0.75'], ['#fdba74', '0.75–1.5'],
    ['#f97316', '1.5–2.5'], ['#dc2626', '2.5–4.0'], ['#7f1d1d', '≥ 4.0 / 10k']
  ],
  indep_chg: [
    ['#991b1b', '≤ -50%'], ['#ef4444', '-50% to -20%'], ['#fecaca', '-20% to -1%'],
    ['#e2e8f0', 'No Change'], ['#93c5fd', '+1% to +25%'], ['#1d4ed8', '> +25%']
  ]
}};

function colorFor(v) {{
  if (curMetric === 'ratio') {{
    if (v < 0.25) return '#0f766e';
    if (v < 0.50) return '#5eead4';
    if (v < 1.00) return '#fef08a';
    if (v < 1.50) return '#fb923c';
    if (v < 2.50) return '#dc2626';
    return '#7f1d1d';
  }}
  if (curMetric === 'fresh10k') {{
    if (v < 0.75) return '#7f1d1d';
    if (v < 1.50) return '#dc2626';
    if (v < 2.20) return '#fbbf24';
    if (v < 3.50) return '#99f6e4';
    return '#0f766e';
  }}
  if (curMetric === 'dol10k') {{
    if (v <= 0) return '#f1f5f9';
    if (v < 0.75) return '#fef08a';
    if (v < 1.50) return '#fdba74';
    if (v < 2.50) return '#f97316';
    if (v < 4.00) return '#dc2626';
    return '#7f1d1d';
  }}
  if (v <= -50) return '#991b1b';
  if (v <= -20) return '#ef4444';
  if (v < 0) return '#fecaca';
  if (v === 0) return '#e2e8f0';
  if (v <= 25) return '#93c5fd';
  return '#1d4ed8';
}}

function renderLegend() {{
  const el = document.getElementById('legendBar');
  el.innerHTML = LEGENDS[curMetric].map(([c, l]) =>
    `<span class="leg-item"><span class="leg-swatch" style="background:${{c}}"></span>${{l}}</span>`
  ).join('');
}}

function renderMap() {{
  const yi = curYear - 2000;
  ctx.clearRect(0, 0, 975, 610);
  ctx.fillStyle = '#f8fafc';
  ctx.fillRect(0, 0, 975, 610);

  for (const c of COUNTIES) {{
    const d = DATA[c.fips];
    const active = inRegion(d);
    ctx.beginPath();
    for (const r of c.rings) {{
      if (r.length < 3) continue;
      ctx.moveTo(r[0][0], r[0][1]);
      for (let i = 1; i < r.length; i++) ctx.lineTo(r[i][0], r[i][1]);
      ctx.closePath();
    }}
    ctx.fillStyle = d ? (active ? colorFor(metricValue(d, yi)) : '#e2e8f0') : '#e2e8f0';
    ctx.fill();
    ctx.strokeStyle = active ? 'rgba(255,255,255,0.45)' : 'rgba(255,255,255,0.25)';
    ctx.lineWidth = 0.35;
    ctx.stroke();
  }}

  // State borders
  ctx.beginPath();
  for (const rings of STATES) {{
    for (const r of rings) {{
      if (r.length < 2) continue;
      ctx.moveTo(r[0][0], r[0][1]);
      for (let i = 1; i < r.length; i++) ctx.lineTo(r[i][0], r[i][1]);
    }}
  }}
  ctx.strokeStyle = 'rgba(15,23,42,0.42)';
  ctx.lineWidth = 0.85;
  ctx.stroke();

  // Highlight selected / hovered county
  for (const hl of [selectedFips, hoveredFips]) {{
    if (!hl) continue;
    const c = COUNTIES.find(x => x.fips === hl);
    if (!c) continue;
    ctx.beginPath();
    for (const r of c.rings) {{
      if (r.length < 3) continue;
      ctx.moveTo(r[0][0], r[0][1]);
      for (let i = 1; i < r.length; i++) ctx.lineTo(r[i][0], r[i][1]);
      ctx.closePath();
    }}
    ctx.strokeStyle = hl === selectedFips ? '#0f172a' : '#2563eb';
    ctx.lineWidth = hl === selectedFips ? 2.2 : 1.8;
    ctx.stroke();
  }}
}}

function updateKPIs() {{
  const yi = curYear - 2000;
  let totDol=0, totFresh=0, totInd=0, totPop=0, nDom=0, nTot=0;
  for (const fips in DATA) {{
    const d = DATA[fips];
    if (!inRegion(d)) continue;
    nTot++;
    totDol += d.d[yi];
    totFresh += d.f[yi];
    totInd += d.i[yi];
    totPop += d.p[yi];
    if (d.d[yi] > d.f[yi]) nDom++;
  }}
  const p10k = Math.max(totPop / 10000, 1);
  document.getElementById('kpiDollar').textContent = totDol.toLocaleString();
  document.getElementById('kpiDollarSub').textContent = `${{(totDol/p10k).toFixed(2)}} per 10k residents`;
  document.getElementById('kpiFresh').textContent = totFresh.toLocaleString();
  document.getElementById('kpiFreshSub').textContent = `${{(totFresh/p10k).toFixed(2)}} per 10k residents`;
  document.getElementById('kpiIndep').textContent = totInd.toLocaleString();
  document.getElementById('kpiIndepSub').textContent = `${{(totInd/p10k).toFixed(2)}} per 10k residents`;
  document.getElementById('kpiRatio').textContent = `${{(totDol/Math.max(totFresh,1)).toFixed(2)}}×`;
  document.getElementById('kpiRatioSub').textContent = `Dollar chains per fresh store`;
  document.getElementById('kpiDom').textContent = `${{nDom.toLocaleString()}} (${{(nDom/Math.max(nTot,1)*100).toFixed(1)}}%)`;
  document.getElementById('kpiDomSub').textContent = `of ${{nTot.toLocaleString()}} counties in view`;

  const titles = {{
    ratio: 'Dollar-to-Fresh Store Ratio by US County',
    fresh10k: 'Fresh-Produce Stores per 10,000 Residents',
    dol10k: 'Dollar Chains (DG + FD + DT) per 10,000 Residents',
    indep_chg: 'Independent Grocery Store % Change vs. 2005 Baseline'
  }};
  document.getElementById('mapTitle').textContent = `${{titles[curMetric]}} (${{curYear}})`;
  document.getElementById('truncBadge').style.display = curYear < 2005 ? 'inline-block' : 'none';
}}

function selectCounty(fips) {{
  if (!DATA[fips]) return;
  selectedFips = fips;
  const d = DATA[fips];
  const yi = curYear - 2000;
  document.getElementById('selName').textContent = d.n;
  let badges = `<span class="badge ${{d.r ? 'rural' : ''}}">${{d.r ? 'Rural (RUCC ' + d.u + ')' : 'Metro (RUCC ' + d.u + ')'}}</span>`;
  if (d.a) badges += `<span class="badge arc">ARC Appalachia</span>`;
  document.getElementById('selBadges').innerHTML = badges;
  document.getElementById('selDol').textContent = d.d[yi].toLocaleString();
  document.getElementById('selFresh').textContent = d.f[yi].toLocaleString();
  document.getElementById('selIndep').textContent = d.i[yi].toLocaleString();
  document.getElementById('selRatio').textContent = `${{(d.d[yi]/Math.max(d.f[yi],1)).toFixed(2)}}×`;
  renderSparkline(d);
  renderMap();
}}

function renderSparkline(d) {{
  const svg = document.getElementById('sparkSvg');
  // 2005..2026 (indices 5..26)
  const fArr = d.f.slice(5), dArr = d.d.slice(5), iArr = d.i.slice(5);
  const maxV = Math.max(5, ...fArr, ...dArr, ...iArr);
  const padL=32, padR=12, padT=12, padB=24, W=330, H=170;
  const xPos = k => padL + (k / 21) * (W - padL - padR);
  const yPos = v => H - padB - (v / maxV) * (H - padT - padB);
  const pathOf = arr => arr.map((v, k) => `${{k===0?'M':'L'}}${{xPos(k).toFixed(1)}},${{yPos(v).toFixed(1)}}`).join(' ');
  const curK = Math.max(0, curYear - 2005);
  let html = '';
  for (let g = 0; g <= 4; g++) {{
    const v = Math.round((maxV * g) / 4);
    const y = yPos(v);
    html += `<line x1="${{padL}}" y1="${{y}}" x2="${{W-padR}}" y2="${{y}}" stroke="#e2e8f0" stroke-dasharray="3,2"/>`;
    html += `<text x="${{padL-5}}" y="${{y+3}}" text-anchor="end" font-size="9" fill="#64748b">${{v}}</text>`;
  }}
  [2005, 2010, 2015, 2020, 2026].forEach(yr => {{
    const x = xPos(yr - 2005);
    html += `<text x="${{x}}" y="${{H-7}}" text-anchor="middle" font-size="9" fill="#64748b">${{yr}}</text>`;
  }});
  if (curYear >= 2005) {{
    const cx = xPos(curK);
    html += `<line x1="${{cx}}" y1="${{padT}}" x2="${{cx}}" y2="${{H-padB}}" stroke="#94a3b8" stroke-dasharray="2,2"/>`;
  }}
  html += `<path d="${{pathOf(fArr)}}" fill="none" stroke="#0f766e" stroke-width="2.2"/>`;
  html += `<path d="${{pathOf(iArr)}}" fill="none" stroke="#2563eb" stroke-width="1.8"/>`;
  html += `<path d="${{pathOf(dArr)}}" fill="none" stroke="#dc2626" stroke-width="2.5"/>`;
  svg.innerHTML = html;
}}

// Point-in-polygon hit test
function ptInRing(x, y, ring) {{
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {{
    const xi = ring[i][0], yi = ring[i][1], xj = ring[j][0], yj = ring[j][1];
    const intersect = ((yi > y) !== (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi);
    if (intersect) inside = !inside;
  }}
  return inside;
}}
function findCountyAt(mx, my) {{
  for (const c of COUNTIES) {{
    const [x0, y0, x1, y1] = c.bbox;
    if (mx < x0 || mx > x1 || my < y0 || my > y1) continue;
    for (const r of c.rings) {{
      if (ptInRing(mx, my, r)) return c.fips;
    }}
  }}
  return null;
}}

canvas.addEventListener('mousemove', e => {{
  const rect = canvas.getBoundingClientRect();
  const mx = (e.clientX - rect.left) * (975 / rect.width);
  const my = (e.clientY - rect.top) * (610 / rect.height);
  const fips = findCountyAt(mx, my);
  if (fips !== hoveredFips) {{
    hoveredFips = fips;
    renderMap();
  }}
  if (fips && DATA[fips]) {{
    const d = DATA[fips], yi = curYear - 2000;
    const pop10k = Math.max(d.p[yi]/10000, 0.01);
    tooltip.innerHTML = `
      <div class="tt-name">${{d.n}}</div>
      <div class="tt-row"><span>Population (${{curYear}}):</span><strong>${{d.p[yi].toLocaleString()}}</strong></div>
      <div class="tt-row"><span>Dollar Chains:</span><strong style="color:#fca5a5;">${{d.d[yi]}} (${{(d.d[yi]/pop10k).toFixed(2)}}/10k)</strong></div>
      <div class="tt-row"><span>Supermarkets:</span><strong>${{d.m[yi]}}</strong></div>
      <div class="tt-row"><span>Indep. Groceries:</span><strong style="color:#93c5fd;">${{d.i[yi]}}</strong></div>
      <div class="tt-row"><span>Dollar / Fresh Ratio:</span><strong style="color:#fde047;">${{(d.d[yi]/Math.max(d.f[yi],1)).toFixed(2)}}×</strong></div>
    `;
    tooltip.style.display = 'block';
    const tx = Math.min(rect.width - 245, Math.max(8, e.clientX - rect.left + 14));
    const ty = Math.min(rect.height - 135, Math.max(8, e.clientY - rect.top + 14));
    tooltip.style.left = tx + 'px';
    tooltip.style.top = ty + 'px';
  }} else {{
    tooltip.style.display = 'none';
  }}
}});
canvas.addEventListener('mouseleave', () => {{ tooltip.style.display = 'none'; hoveredFips = null; renderMap(); }});
canvas.addEventListener('click', e => {{
  const rect = canvas.getBoundingClientRect();
  const mx = (e.clientX - rect.left) * (975 / rect.width);
  const my = (e.clientY - rect.top) * (610 / rect.height);
  const fips = findCountyAt(mx, my);
  if (fips && DATA[fips]) selectCounty(fips);
}});

// Controls wiring
const slider = document.getElementById('yearSlider');
const yearDisplay = document.getElementById('yearDisplay');
function setYear(yr) {{
  curYear = yr;
  slider.value = yr;
  yearDisplay.textContent = yr;
  updateKPIs();
  selectCounty(selectedFips);
}}
slider.addEventListener('input', () => setYear(parseInt(slider.value)));

const playBtn = document.getElementById('playBtn');
playBtn.addEventListener('click', () => {{
  playing = !playing;
  playBtn.innerHTML = playing ? '&#10074;&#10074; Pause' : '&#9654; Play';
  if (playing) {{
    if (curYear >= 2026) setYear(2005);
    playTimer = setInterval(() => {{
      if (curYear >= 2026) {{
        playing = false;
        playBtn.innerHTML = '&#9654; Play';
        clearInterval(playTimer);
      }} else {{
        setYear(curYear + 1);
      }}
    }}, 340);
  }} else {{
    clearInterval(playTimer);
  }}
}});

document.getElementById('metricSelect').addEventListener('change', e => {{
  curMetric = e.target.value;
  renderLegend();
  updateKPIs();
  renderMap();
}});

document.querySelectorAll('[data-region]').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('[data-region]').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    curRegion = btn.dataset.region;
    updateKPIs();
    renderMap();
  }});
}});

// County search
const searchIn = document.getElementById('countySearch');
const searchRes = document.getElementById('searchResults');
const ALL_NAMES = Object.entries(DATA).map(([fips, d]) => [fips, d.n, d.n.toLowerCase()]);
searchIn.addEventListener('input', () => {{
  const q = searchIn.value.trim().toLowerCase();
  if (q.length < 2) {{ searchRes.style.display = 'none'; return; }}
  const hits = ALL_NAMES.filter(x => x[2].includes(q)).slice(0, 12);
  if (!hits.length) {{ searchRes.style.display = 'none'; return; }}
  searchRes.innerHTML = hits.map(([f, n]) => `<div class="sr-item" onclick="pickSearch('${{f}}','${{n.replace(/'/g,"\\\\'")}}')">${{n}}</div>`).join('');
  searchRes.style.display = 'block';
}});
window.pickSearch = (fips, name) => {{
  searchIn.value = name;
  searchRes.style.display = 'none';
  selectCounty(fips);
}};

// Render embedded Callaway-Sant'Anna SVG + Store Exit Hazard SVG
function renderCausalCharts() {{
  // 1. CS21 Event Study
  const svg1 = document.getElementById('cs21Svg');
  const rows = CAUSAL.cs21_rural_5mi;
  const W=600, H=220, pL=46, pR=18, pT=14, pB=30;
  const xOf = e => pL + ((e + 5) / 10) * (W - pL - pR);
  const yOf = v => H - pB - ((v + 9.5) / 13.0) * (H - pT - pB);
  let s = `<rect x="${{xOf(-0.5)}}" y="${{pT}}" width="${{W-pR-xOf(-0.5)}}" height="${{H-pT-pB}}" fill="#fef2f2"/>`;
  [-8,-6,-4,-2,0,2].forEach(v => {{
    const y = yOf(v);
    s += `<line x1="${{pL}}" y1="${{y}}" x2="${{W-pR}}" y2="${{y}}" stroke="${{v===0?'#64748b':'#e2e8f0'}}" stroke-dasharray="${{v===0?'':'3,2'}}"/>`;
    s += `<text x="${{pL-6}}" y="${{y+3}}" text-anchor="end" font-size="10" fill="#64748b">${{v>0?'+':''}}${{v}} pp</text>`;
  }});
  s += `<line x1="${{xOf(-0.5)}}" y1="${{pT}}" x2="${{xOf(-0.5)}}" y2="${{H-pB}}" stroke="#dc2626" stroke-dasharray="4,3" stroke-width="1.3"/>`;
  const polyTop = rows.map(r => `${{xOf(r.event_time).toFixed(1)}},${{yOf(r.ci_hi).toFixed(1)}}`).join(' ');
  const polyBot = rows.slice().reverse().map(r => `${{xOf(r.event_time).toFixed(1)}},${{yOf(r.ci_lo).toFixed(1)}}`).join(' ');
  s += `<polygon points="${{polyTop}} ${{polyBot}}" fill="#dc2626" fill-opacity="0.16"/>`;
  const line = rows.map((r, i) => `${{i===0?'M':'L'}}${{xOf(r.event_time).toFixed(1)}},${{yOf(r.att).toFixed(1)}}`).join(' ');
  s += `<path d="${{line}}" fill="none" stroke="#b91c1c" stroke-width="2.4"/>`;
  rows.forEach(r => {{
    const x = xOf(r.event_time), y = yOf(r.att);
    s += `<circle cx="${{x}}" cy="${{y}}" r="4" fill="#b91c1c"/>`;
    s += `<text x="${{x}}" y="${{H-10}}" text-anchor="middle" font-size="10" fill="#475569">${{r.event_time>=0?'+':''}}${{r.event_time}}</text>`;
  }});
  svg1.innerHTML = s;

  // 2. Store Exit Hazard
  const svg2 = document.getElementById('hazardSvg');
  const h2 = CAUSAL.store_2mi, hp = CAUSAL.store_placebo;
  const x2 = yr => pL + ((yr - 1) / 4) * (W - pL - pR - 20) + 10;
  const y2 = v => H - pB - ((v + 2) / 21) * (H - pT - pB);
  let s2 = '';
  [0, 5, 10, 15].forEach(v => {{
    const y = y2(v);
    s2 += `<line x1="${{pL}}" y1="${{y}}" x2="${{W-pR}}" y2="${{y}}" stroke="${{v===0?'#64748b':'#e2e8f0'}}" stroke-dasharray="${{v===0?'':'3,2'}}"/>`;
    s2 += `<text x="${{pL-6}}" y="${{y+3}}" text-anchor="end" font-size="10" fill="#64748b">+${{v}} pp</text>`;
  }});
  const pTr = h2.map((r,i) => `${{i===0?'M':'L'}}${{x2(r.horizon_yr).toFixed(1)}},${{y2(r.diff_pp).toFixed(1)}}`).join(' ');
  const pPl = hp.map((r,i) => `${{i===0?'M':'L'}}${{x2(r.horizon_yr).toFixed(1)}},${{y2(r.diff_pp).toFixed(1)}}`).join(' ');
  s2 += `<path d="${{pTr}}" fill="none" stroke="#1d4ed8" stroke-width="2.5"/>`;
  s2 += `<path d="${{pPl}}" fill="none" stroke="#64748b" stroke-width="2" stroke-dasharray="5,3"/>`;
  h2.forEach(r => {{
    const x = x2(r.horizon_yr), y = y2(r.diff_pp);
    s2 += `<line x1="${{x}}" y1="${{y2(r.ci_lo_pp)}}" x2="${{x}}" y2="${{y2(r.ci_hi_pp)}}" stroke="#1d4ed8" stroke-width="1.4"/>`;
    s2 += `<circle cx="${{x}}" cy="${{y}}" r="4.2" fill="#1d4ed8"/>`;
    s2 += `<text x="${{x}}" y="${{y-9}}" text-anchor="middle" font-size="10" font-weight="700" fill="#1d4ed8">+${{r.diff_pp.toFixed(1)}}</text>`;
    s2 += `<text x="${{x}}" y="${{H-10}}" text-anchor="middle" font-size="10" fill="#475569">Year ${{r.horizon_yr}}</text>`;
  }});
  hp.forEach(r => {{
    const x = x2(r.horizon_yr), y = y2(r.diff_pp);
    s2 += `<circle cx="${{x}}" cy="${{y}}" r="3.5" fill="#64748b"/>`;
  }});
  s2 += `<text x="${{x2(3)+10}}" y="${{y2(2.45)+4}}" font-size="10" fill="#475569">4-Yr Pre-Entry Placebo (+2.5 pp)</text>`;
  svg2.innerHTML = s2;
}}

renderLegend();
updateKPIs();
selectCounty('42051');
renderCausalCharts();
</script>
</body>
</html>
"""

out_path = f"{OUT_DIR}/us_grocery_collapse_map.html"
with open(out_path, "w", encoding="utf-8") as f:
    f.write(html)
import os
print(f"Built {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB)!")
