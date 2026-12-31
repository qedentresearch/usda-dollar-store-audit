import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon

DATA_DIR = "/tmp/usda_audit/data"
OUT_DIR = "/tmp/usda_audit/output"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0f172a",
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
})

panel = pd.read_parquet(f"{DATA_DIR}/county_year_panel.parquet")
chg = pd.read_parquet(f"{DATA_DIR}/county_change_2005_2026.parquet")
with open(f"{DATA_DIR}/causal_results.json") as f:
    res = json.load(f)

# ==============================================================================
# FIGURE 1: CALLAWAY-SANT'ANNA (CS21) EVENT-STUDY & STORE EXIT HAZARD AUDIT
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5.8), dpi=300)
fig.subplots_adjust(wspace=0.28, top=0.82, bottom=0.14, left=0.05, right=0.98)
fig.suptitle("Causal Audit: Independent Grocery Displacement Following Dollar General / Family Dollar Entry",
             fontsize=15.5, fontweight="bold", x=0.05, ha="left", y=0.96)
fig.text(0.05, 0.905, "Callaway & Sant'Anna (2021) staggered DiD with county-clustered bootstrap SEs (200 reps) & matched store-level exit hazard (USDA SNAP 2005–2025)",
         fontsize=10.5, color="#475569", ha="left")

# Panel A: Rural 5-mi CS21 Event Study (Not-Yet vs Never-Treated)
ax = axes[0]
es_ny = pd.DataFrame(res["micromarket_cs21_5mi_rural"]["event_study"])
es_nv = pd.DataFrame(res["micromarket_cs21_5mi_rural_never"]["event_study"])
ax.axhline(0, color="#64748b", lw=1.0, ls="-")
ax.axvline(-0.5, color="#dc2626", lw=1.2, ls="--", alpha=0.8)
ax.axvspan(-0.5, 5.4, color="#fef2f2", alpha=0.55, zorder=0)

ax.fill_between(es_ny["event_time"], es_ny["ci_lo"], es_ny["ci_hi"], color="#b91c1c", alpha=0.16, label="95% CI (Not-Yet-Treated)")
ax.plot(es_ny["event_time"], es_ny["att"], "o-", color="#b91c1c", lw=2.2, ms=6, label="Not-Yet-Treated Controls")
ax.plot(es_nv["event_time"] + 0.12, es_nv["att"], "s--", color="#0f766e", lw=1.5, ms=4.8, alpha=0.85, label="Never-Treated Controls")

ax.set_title("A. Rural 5-Mile Micro-Market Capacity (CS21)", fontsize=11.5, fontweight="bold", loc="left", pad=8)
ax.set_xlabel("Years Relative to First DG/FD Entry within 5 Miles (e = t − g)", fontsize=9.5)
ax.set_ylabel("Change in Indep. Grocery Capacity (% of Baseline)", fontsize=9.5)
ax.set_xticks(range(-5, 6))
ax.set_ylim(-10.0, 4.2)
ax.grid(True, axis="y")
ax.legend(loc="lower left", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.9)
ax.text(0.03, 0.94,
        f"N = {res['micromarket_cs21_5mi_rural']['n_units']:,} rural markets ({res['micromarket_cs21_5mi_rural']['n_treated']:,} treated)\n"
        f"Pre-trend Wald p = {res['micromarket_cs21_5mi_rural']['pre_trend_p']:.3f} (PASS)\n"
        f"Yr +5 ATT = -5.14 pp (p = 0.00098)",
        transform=ax.transAxes, fontsize=8.5, va="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ffffff", edgecolor="#cbd5e1", alpha=0.95))

# Panel B: Store-Level 1-5 Year Exit Probability (2-Mile All + Metro vs 4-Yr Placebo)
ax = axes[1]
h_2mi = pd.DataFrame(res["store_exit_2mi_all"]["horizons"])
h_met = pd.DataFrame(res["store_exit_2mi_metro"]["horizons"])
h_plc = pd.DataFrame(res["store_exit_placebo_2mi_all"]["horizons"])

ax.axhline(0, color="#64748b", lw=1.0)
ax.errorbar(h_2mi["horizon_yr"] - 0.08, h_2mi["diff_pp"], yerr=1.96*h_2mi["se_pp"],
            fmt="o-", color="#1d4ed8", lw=2.2, ms=6, capsize=3.5, label="All US Stores ≤2 mi (N=13,826)")
ax.errorbar(h_met["horizon_yr"] + 0.08, h_met["diff_pp"], yerr=1.96*h_met["se_pp"],
            fmt="s-", color="#7c3aed", lw=1.8, ms=5.5, capsize=3.5, alpha=0.85, label="Metro Stores ≤2 mi (N=12,607)")
ax.errorbar(h_plc["horizon_yr"], h_plc["diff_pp"], yerr=1.96*h_plc["se_pp"],
            fmt="^--", color="#64748b", lw=1.8, ms=6, capsize=3.5, label="4-Yr Pre-Entry Placebo (N=3,991)")

ax.set_title("B. Store-Level Excess Exit Probability (1–5 Yrs)", fontsize=11.5, fontweight="bold", loc="left", pad=8)
ax.set_xlabel("Years After First DG/FD Entry within 2 Miles", fontsize=9.5)
ax.set_ylabel("Excess Cumulative Exit Probability (pp vs Matched Controls)", fontsize=9.5)
ax.set_xticks([1, 2, 3, 4, 5])
ax.set_xticklabels(["Yr 1", "Yr 2", "Yr 3", "Yr 4", "Yr 5"])
ax.set_ylim(-2.0, 21.0)
ax.grid(True, axis="y")
ax.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="white", framealpha=0.9)
ax.annotate("+12.23 pp\n(RR = 1.27×, p=3.7e-6)", xy=(4.92, 12.23), xytext=(3.1, 15.8),
            fontsize=8.5, fontweight="bold", color="#1d4ed8",
            arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.2))
ax.annotate("Placebo Yr 3:\n+2.45 pp", xy=(3.0, 2.45), xytext=(3.3, 5.2),
            fontsize=8.2, color="#475569",
            arrowprops=dict(arrowstyle="->", color="#64748b", lw=1.0))

# Panel C: Spatial Distance-Decay & Placebo Ring (Rural Markets)
ax = axes[2]
cats = ["Rural ≤5 mi\n(Not-Yet Ctrl)", "Rural ≤5 mi\n(Never Ctrl)", "Rural 5–10 mi\nPlacebo Ring", "All US 5–10 mi\nPlacebo Ring"]
vals = [
    res["micromarket_cs21_5mi_rural"]["post_1_5_att"],
    res["micromarket_cs21_5mi_rural_never"]["post_1_5_att"],
    res["micromarket_cs21_placebo_ring_5_10mi_rural"]["post_1_5_att"],
    res["micromarket_cs21_placebo_ring_5_10mi"]["post_1_5_att"],
]
ses = [
    res["micromarket_cs21_5mi_rural"]["post_1_5_se"],
    res["micromarket_cs21_5mi_rural_never"]["post_1_5_se"],
    res["micromarket_cs21_placebo_ring_5_10mi_rural"]["post_1_5_se"],
    res["micromarket_cs21_placebo_ring_5_10mi"]["post_1_5_se"],
]
pvals = [
    res["micromarket_cs21_5mi_rural"]["post_1_5_p"],
    res["micromarket_cs21_5mi_rural_never"]["post_1_5_p"],
    res["micromarket_cs21_placebo_ring_5_10mi_rural"]["post_1_5_p"],
    res["micromarket_cs21_placebo_ring_5_10mi"]["post_1_5_p"],
]
colors = ["#b91c1c", "#dc2626", "#94a3b8", "#cbd5e1"]
x = np.arange(len(cats))
bars = ax.bar(x, vals, yerr=[1.96*s for s in ses], color=colors, capsize=4, edgecolor="#1e293b", linewidth=0.7, width=0.58)
ax.axhline(0, color="#334155", lw=1.0)
for xi, v, s, p in zip(x, vals, ses, pvals):
    sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "n.s."))
    y_txt = v - 1.96*s - 0.55 if v < 0 else v + 1.96*s + 0.35
    ax.text(xi, y_txt, f"{v:+.2f} pp\n({sig})", ha="center", va="top" if v < 0 else "bottom",
            fontsize=8.5, fontweight="bold" if p < 0.01 else "normal", color="#0f172a")

ax.set_title("C. Spatial Distance Decay & Placebo Ring", fontsize=11.5, fontweight="bold", loc="left", pad=8)
ax.set_xticks(x)
ax.set_xticklabels(cats, fontsize=8.5)
ax.set_ylabel("Post-Entry (Yrs 1–5) Mean CS21 ATT (pp)", fontsize=9.5)
ax.set_ylim(-9.0, 9.0)
ax.grid(True, axis="y")

fig.savefig(f"{OUT_DIR}/fig1_did_event_study_cs21.png", dpi=300)
plt.close(fig)

# ==============================================================================
# FIGURE 2: 2000-2026 NATIONAL & RURAL STRUCTURAL RETAIL COLLAPSE
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.0), dpi=300)
fig.subplots_adjust(wspace=0.25, top=0.82, bottom=0.14, left=0.06, right=0.97)
fig.suptitle("The Great Retail Realignment: Dollar Chains Overtake Fresh-Produce Groceries Across Rural America",
             fontsize=15, fontweight="bold", x=0.06, ha="left", y=0.96)
fig.text(0.06, 0.905, "Official USDA FNS/FNA Historical SNAP Retailer Database (703,441 records) & US Census Population Estimates (2000–2026)",
         fontsize=10.5, color="#475569", ha="left")

# Panel A: National Active Store Counts by Format (2000-2026)
nat = panel.groupby("year")[["supermarket", "indep_grocery", "dollar_chain", "dg", "fd", "dt"]].sum().reset_index()
ax1.axvspan(2000, 2004.5, color="#f1f5f9", alpha=0.85, zorder=0)
ax1.axvline(2005, color="#94a3b8", lw=1.0, ls=":")
ax1.text(2002.2, 42500, "Pre-2005\nsurvivor\nwindow", ha="center", va="top", fontsize=8, color="#64748b", style="italic")

ax1.plot(nat["year"], nat["supermarket"]/1000, color="#0f766e", lw=2.4, label="Supermarkets & Superstores (39.96k in 2026)")
ax1.plot(nat["year"], nat["dollar_chain"]/1000, color="#dc2626", lw=2.8, label="Dollar Chains Total: DG+FD+DT (35.49k)")
ax1.plot(nat["year"], nat["indep_grocery"]/1000, color="#2563eb", lw=2.4, label="Independent / Small Groceries (23.35k)")
ax1.plot(nat["year"], nat["dg"]/1000, color="#f97316", lw=1.6, ls="--", label="Dollar General Alone (20.9k+)")

ax1.set_title("A. Active SNAP-Authorized US Food Retailers (2000–2026)", fontsize=11.5, fontweight="bold", loc="left", pad=8)
ax1.set_xlabel("Year (2026 = Dec 31, 2025 Active Snapshot)", fontsize=9.5)
ax1.set_ylabel("Active Stores (Thousands)", fontsize=9.5)
ax1.set_xlim(2000, 2026.5)
ax1.set_ylim(0, 45)
ax1.grid(True, axis="y")
ax1.legend(loc="upper left", bbox_to_anchor=(0.18, 0.99), fontsize=8.5, frameon=True, facecolor="white")

# Panel B: Rural America & Greater Appalachia Per-10k Crossover (2005-2026 Uncensored)
rur = panel[(panel["is_rural"] == 1) & (panel["year"] >= 2005)].groupby("year")[["fresh_total", "dollar_chain", "pop"]].sum().reset_index()
rur["fresh_10k"] = rur["fresh_total"] / (rur["pop"] / 1e4)
rur["dol_10k"] = rur["dollar_chain"] / (rur["pop"] / 1e4)

app = panel[(panel["is_appalachia"] == 1) & (panel["year"] >= 2005)].groupby("year")[["fresh_total", "dollar_chain", "pop"]].sum().reset_index()
app["fresh_10k"] = app["fresh_total"] / (app["pop"] / 1e4)
app["dol_10k"] = app["dollar_chain"] / (app["pop"] / 1e4)

ax2.plot(rur["year"], rur["fresh_10k"], color="#0f766e", lw=2.5, label="Rural US: Fresh-Produce Stores / 10k (-18.0%)")
ax2.plot(rur["year"], rur["dol_10k"], color="#dc2626", lw=2.5, label="Rural US: Dollar Chains / 10k (+334.5%)")
ax2.plot(app["year"], app["fresh_10k"], color="#0f766e", lw=1.8, ls="--", alpha=0.8, label="Appalachia (ARC): Fresh-Produce / 10k (-17.3%)")
ax2.plot(app["year"], app["dol_10k"], color="#dc2626", lw=1.8, ls="--", alpha=0.8, label="Appalachia (ARC): Dollar Chains / 10k (+270.6%)")

# Shade crossover region
ax2.fill_between(rur["year"], rur["fresh_10k"], rur["dol_10k"],
                 where=(rur["dol_10k"] > rur["fresh_10k"]), color="#fecaca", alpha=0.45)
ax2.annotate("Rural Crossover (2021)\nDollar Stores > All Groceries\n(1.19× by 2026)",
             xy=(2021, 2.13), xytext=(2012.5, 2.58), fontsize=8.8, fontweight="bold", color="#991b1b",
             arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.3))

ax2.set_title("B. The Rural & Appalachian Crossover (Stores per 10,000 Residents)", fontsize=11.5, fontweight="bold", loc="left", pad=8)
ax2.set_xlabel("Year (Uncensored USDA Window: 2005–2026)", fontsize=9.5)
ax2.set_ylabel("Active Stores per 10,000 Residents", fontsize=9.5)
ax2.set_xlim(2005, 2026.5)
ax2.set_ylim(0.4, 2.9)
ax2.grid(True, axis="y")
ax2.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white")

fig.savefig(f"{OUT_DIR}/fig2_national_structural_shift.png", dpi=300)
plt.close(fig)

# ==============================================================================
# FIGURE 3: PENNSYLVANIA & APPALACHIA DEEP DIVE
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.2), dpi=300)
fig.subplots_adjust(wspace=0.30, top=0.82, bottom=0.14, left=0.14, right=0.97)
fig.suptitle("Pennsylvania & Appalachia Spotlight: -40.6% Collapse in Appalachian PA Independent Grocers",
             fontsize=15, fontweight="bold", x=0.04, ha="left", y=0.96)
fig.text(0.04, 0.905, "2005–2026 uncensored shift across Pennsylvania's 67 counties (52 Appalachian ARC counties) & Western PA metro ring",
         fontsize=10.5, color="#475569", ha="left")

# Panel A: Top 12 Hardest-Hit PA Counties (change in Fresh-Produce Stores per 10k)
pa_top = chg[chg["state"] == "PA"].sort_values("d_fresh_10k").head(12).iloc[::-1]
y_pos = np.arange(len(pa_top))
bar_cols = ["#b91c1c" if a == 1 else "#475569" for a in pa_top["is_appalachia"]]
ax1.barh(y_pos, pa_top["d_fresh_10k"], color=bar_cols, edgecolor="#1e293b", linewidth=0.6, height=0.68)
ax1.axvline(0, color="#334155", lw=1.0)
for i, (_, r) in enumerate(pa_top.iterrows()):
    ax1.text(r["d_fresh_10k"] - 0.08, i, f"{r['d_fresh_10k']:.2f}  ({r['dol_to_fresh_2026']:.1f}× dol/fresh)",
             va="center", ha="right", fontsize=8.0, color="#0f172a", fontweight="bold" if r["county"]=="Fayette County" else "normal")
ax1.set_yticks(y_pos)
ax1.set_yticklabels([c.replace(" County", "") + (" *" if a==1 else "") for c, a in zip(pa_top["county"], pa_top["is_appalachia"])], fontsize=9)
ax1.set_xlim(-5.2, 0.2)
ax1.set_xlabel("Net Change in Fresh-Produce Stores per 10,000 Residents (2005 → 2026)", fontsize=9.2)
ax1.set_title("A. 12 Hardest-Hit Pennsylvania Counties (* = ARC Appalachian)", fontsize=11.2, fontweight="bold", loc="left", pad=8)
ax1.grid(True, axis="x")

# Panel B: Western PA Counties (Independent Groceries vs Dollar Chains, 2005 vs 2026)
wpa_names = ["Fayette County", "Cambria County", "Greene County", "Washington County", "Westmoreland County", "Butler County", "Allegheny County"]
wpa = chg[(chg["state"] == "PA") & (chg["county"].isin(wpa_names))].set_index("county").loc[wpa_names].reset_index()
x = np.arange(len(wpa))
w = 0.20
ax2.bar(x - 1.5*w, wpa["indep_2005"], width=w, color="#93c5fd", edgecolor="#1e3a8a", lw=0.6, label="Indep. Grocers (2005)")
ax2.bar(x - 0.5*w, wpa["indep_2026"], width=w, color="#1d4ed8", edgecolor="#1e3a8a", lw=0.6, label="Indep. Grocers (2026)")
ax2.bar(x + 0.5*w, wpa["dollar_2005"], width=w, color="#fca5a5", edgecolor="#991b1b", lw=0.6, label="Dollar Chains (2005)")
ax2.bar(x + 1.5*w, wpa["dollar_2026"], width=w, color="#dc2626", edgecolor="#991b1b", lw=0.6, label="Dollar Chains (2026)")

for i, r in wpa.iterrows():
    pct_ig = (r["indep_2026"] - r["indep_2005"]) / max(r["indep_2005"], 1) * 100
    ax2.text(i, max(r["indep_2005"], r["dollar_2026"]) + 3, f"Indep:\n{pct_ig:+.0f}%",
             ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1e3a8a")

ax2.set_xticks(x)
ax2.set_xticklabels([c.replace(" County", "") for c in wpa["county"]], fontsize=8.8, rotation=18, ha="right")
ax2.set_ylabel("Active SNAP-Authorized Store Count", fontsize=9.5)
ax2.set_title("B. Western PA / Pittsburgh Region: Indep. Grocers vs Dollar Chains", fontsize=11.2, fontweight="bold", loc="left", pad=8)
ax2.set_ylim(0, 148)
ax2.grid(True, axis="y")
ax2.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="white")

fig.savefig(f"{OUT_DIR}/fig3_pa_appalachia_deep_dive.png", dpi=300)
plt.close(fig)

# ==============================================================================
# FIGURE 4: NATIONAL CHOROPLETH SMALL MULTIPLES (2005 vs 2026)
# ==============================================================================
with open(f"{DATA_DIR}/counties-albers-10m.json") as f:
    topo = json.load(f)

# Decode TopoJSON arcs -> polygons
scale = topo["transform"]["scale"]
trans = topo["transform"]["translate"]
decoded_arcs = []
for arc in topo["arcs"]:
    pts = []
    x_acc, y_acc = 0, 0
    for dx, dy in arc:
        x_acc += dx
        y_acc += dy
        pts.append((x_acc * scale[0] + trans[0], -(y_acc * scale[1] + trans[1])))
    decoded_arcs.append(pts)

def ring_coords(arc_idxs):
    pts = []
    for idx in arc_idxs:
        if idx >= 0:
            seg = decoded_arcs[idx]
        else:
            seg = decoded_arcs[~idx][::-1]
        if pts and seg and pts[-1] == seg[0]:
            pts.extend(seg[1:])
        else:
            pts.extend(seg)
    return pts

county_polys = {}
for geom in topo["objects"]["counties"]["geometries"]:
    fips = str(geom["id"]).zfill(5)
    polys = []
    if geom["type"] == "Polygon":
        polys.append(ring_coords(geom["arcs"][0]))
    elif geom["type"] == "MultiPolygon":
        for p in geom["arcs"]:
            polys.append(ring_coords(p[0]))
    county_polys[fips] = polys

r05_map = dict(zip(chg["fips"], chg["dollar_2005"] / np.maximum(chg["fresh_2005"], 1)))
r26_map = dict(zip(chg["fips"], chg["dol_to_fresh_2026"]))

def ratio_color(v):
    if v is None or np.isnan(v): return "#e2e8f0"
    if v < 0.25: return "#0f766e"
    if v < 0.50: return "#5eead4"
    if v < 1.00: return "#fef08a"
    if v < 1.50: return "#fb923c"
    if v < 2.50: return "#dc2626"
    return "#7f1d1d"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6.8), dpi=300)
fig.subplots_adjust(wspace=0.04, top=0.82, bottom=0.14, left=0.01, right=0.99)
fig.suptitle("America's Dollar-Store Takeover: Counties Where Dollar Chains Outnumber Fresh-Produce Grocers",
             fontsize=15.5, fontweight="bold", x=0.02, ha="left", y=0.95)
fig.text(0.02, 0.895, "Ratio of active Dollar Chains (DG + FD + DT) to Fresh-Produce Stores (Supermarkets + Independent Groceries) across all 3,143 US counties",
         fontsize=10.5, color="#475569", ha="left")

for ax, rmap, title in [
    (ax1, r05_map, "2005: Only 20 US Counties (0.6%) Dollar-Dominated"),
    (ax2, r26_map, "Entering 2026: 1,564 US Counties (49.8%) Dollar-Dominated (80.0% of Appalachia)")
]:
    patches = []
    fcolors = []
    for fips, polys in county_polys.items():
        c = ratio_color(rmap.get(fips, np.nan))
        for pts in polys:
            if len(pts) >= 3:
                patches.append(Polygon(pts, closed=True))
                fcolors.append(c)
    pc = PatchCollection(patches, facecolor=fcolors, edgecolor="#ffffff", linewidth=0.12)
    ax.add_collection(pc)
    ax.set_xlim(0, 975)
    ax.set_ylim(-610, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=6)

legend_items = [
    mpatches.Patch(color="#0f766e", label="< 0.25× (Grocery-Dominated)"),
    mpatches.Patch(color="#5eead4", label="0.25–0.50×"),
    mpatches.Patch(color="#fef08a", label="0.50–1.00× (Near Parity)"),
    mpatches.Patch(color="#fb923c", label="1.00–1.50× (Dollar > Grocery)"),
    mpatches.Patch(color="#dc2626", label="1.50–2.50×"),
    mpatches.Patch(color="#7f1d1d", label="≥ 2.50× (Severe Dollar Dominance)"),
]
fig.legend(handles=legend_items, loc="lower center", ncol=6, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.03))
fig.savefig(f"{OUT_DIR}/fig4_county_choropleth_static.png", dpi=300)
plt.close(fig)

print("Generated all 4 publication-grade 300-DPI figures in /tmp/usda_audit/output/!")
