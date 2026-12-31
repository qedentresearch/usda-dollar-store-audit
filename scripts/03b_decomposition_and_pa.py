import json
import numpy as np
import pandas as pd

DATA_DIR = "/tmp/usda_audit/data"
panel = pd.read_parquet(f"{DATA_DIR}/county_year_panel.parquet")
with open(f"{DATA_DIR}/causal_results.json") as f:
    res = json.load(f)

print("=== EVENT-STUDY COEFFICIENTS: RURAL 5-MILE MICRO-MARKET CS21 ===")
for r in res["micromarket_cs21_5mi_rural"]["event_study"]:
    e = r["event_time"]
    print(f"  e={e:+d}: ATT={r['att']:+.2f} pp (SE={r['se']:.2f}, 95% CI=[{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}], p={r['p_val']:.4g})")

print("\n=== STORE-LEVEL 1-5 YEAR EXIT PROBABILITY: 2-MILE ALL & METRO ===")
for lbl in ["store_exit_2mi_all", "store_exit_2mi_metro", "store_exit_5mi_all", "store_exit_5mi_rural", "store_exit_placebo_2mi_all", "store_exit_placebo_5mi_rural"]:
    print(f"--- {lbl} (N_tr={res[lbl]['n_treated_stores']:,}) ---")
    for h in res[lbl]["horizons"]:
        print(f"  Yr {h['horizon_yr']}: Tr={h['treated_exit_pct']:.1f}% vs Ctrl={h['control_exit_pct']:.1f}% | Diff={h['diff_pp']:+.2f} pp (SE={h['se_pp']:.2f}, RR={h['rel_risk']:.2f}x, p={h['p_val']:.4g})")

print("\n=== PENNSYLVANIA & APPALACHIA COUNTY DEEP DIVE (2005 -> 2026) ===")
p05 = panel[panel["year"] == 2005].set_index("fips")
p26 = panel[panel["year"] == 2026].set_index("fips")

chg = pd.DataFrame({
    "fips": p26.index,
    "state": p26["state_abbr"].values,
    "county": p26["CTYNAME"].values,
    "rucc": p26["rucc"].values,
    "is_rural": p26["is_rural"].values,
    "is_appalachia": p26["is_appalachia"].values,
    "pop_2005": p05["pop"].values,
    "pop_2026": p26["pop"].values,
    "fresh_2005": p05["fresh_total"].values,
    "fresh_2026": p26["fresh_total"].values,
    "indep_2005": p05["indep_grocery"].values,
    "indep_2026": p26["indep_grocery"].values,
    "super_2005": p05["supermarket"].values,
    "super_2026": p26["supermarket"].values,
    "dollar_2005": p05["dollar_chain"].values,
    "dollar_2026": p26["dollar_chain"].values,
    "fresh_10k_2005": p05["fresh_per_10k"].values,
    "fresh_10k_2026": p26["fresh_per_10k"].values,
    "dollar_10k_2005": p05["dollar_per_10k"].values,
    "dollar_10k_2026": p26["dollar_per_10k"].values,
})
chg["d_fresh_10k"] = chg["fresh_10k_2026"] - chg["fresh_10k_2005"]
chg["d_dollar_10k"] = chg["dollar_10k_2026"] - chg["dollar_10k_2005"]
chg["dol_to_fresh_2026"] = chg["dollar_2026"] / np.maximum(chg["fresh_2026"], 1)

# Counties where Dollar Stores > Fresh-Produce Stores (entering 2026 vs 2005)
n_dol_gt_fresh_05 = int((chg["dollar_2005"] > chg["fresh_2005"]).sum())
n_dol_gt_fresh_26 = int((chg["dollar_2026"] > chg["fresh_2026"]).sum())
n_rural_dol_gt_26 = int(((chg["is_rural"] == 1) & (chg["dollar_2026"] > chg["fresh_2026"])).sum())
n_app_dol_gt_26 = int(((chg["is_appalachia"] == 1) & (chg["dollar_2026"] > chg["fresh_2026"])).sum())
n_pa_dol_gt_26 = int(((chg["state"] == "PA") & (chg["dollar_2026"] > chg["fresh_2026"])).sum())
n_zero_fresh_26 = int((chg["fresh_2026"] == 0).sum())
n_zero_fresh_with_dol_26 = int(((chg["fresh_2026"] == 0) & (chg["dollar_2026"] > 0)).sum())

print(f"US Counties where Dollar Stores > Fresh-Produce Stores: 2005={n_dol_gt_fresh_05} -> 2026={n_dol_gt_fresh_26} / 3,143 ({n_dol_gt_fresh_26/3143*100:.1f}%)")
print(f"  Rural Counties (of 1,957): {n_rural_dol_gt_26} ({n_rural_dol_gt_26/1957*100:.1f}%)")
print(f"  Appalachian Counties (of 431): {n_app_dol_gt_26} ({n_app_dol_gt_26/431*100:.1f}%)")
print(f"  Pennsylvania Counties (of 67): {n_pa_dol_gt_26} ({n_pa_dol_gt_26/67*100:.1f}%)")
print(f"  US Counties with ZERO supermarkets/groceries in 2026: {n_zero_fresh_26} (of which {n_zero_fresh_with_dol_26} have >=1 Dollar Store!)")

pa = chg[chg["state"] == "PA"].sort_values("d_fresh_10k")
print("\nTop 12 Hardest-Hit Pennsylvania Counties (Fresh-Produce Stores/10k, 2005->2026):")
print(pa[["county", "is_appalachia", "pop_2026", "fresh_2005", "fresh_2026", "dollar_2005", "dollar_2026", "d_fresh_10k", "dol_to_fresh_2026"]].head(12).to_string(index=False))

print("\nKey Western PA / Pittsburgh Metro Counties (Allegheny, Westmoreland, Fayette, Greene, Washington, Cambria, Butler):")
wpa = pa[pa["county"].isin(["Allegheny County", "Westmoreland County", "Fayette County", "Greene County", "Washington County", "Cambria County", "Butler County"])]
print(wpa[["county", "pop_2026", "fresh_2005", "fresh_2026", "indep_2005", "indep_2026", "dollar_2005", "dollar_2026", "d_fresh_10k", "dol_to_fresh_2026"]].to_string(index=False))

app_top = chg[(chg["is_appalachia"] == 1) & (chg["pop_2026"] >= 15000)].sort_values("dol_to_fresh_2026", ascending=False)
print("\nTop 10 Most Dollar-Dominated Appalachian Counties (pop >= 15k, 2026):")
print(app_top[["state", "county", "pop_2026", "fresh_2026", "dollar_2026", "dol_to_fresh_2026", "d_fresh_10k"]].head(10).to_string(index=False))

# Save summary JSON
summary = {
    "n_dol_gt_fresh_2005": n_dol_gt_fresh_05,
    "n_dol_gt_fresh_2026": n_dol_gt_fresh_26,
    "n_rural_dol_gt_2026": n_rural_dol_gt_26,
    "n_app_dol_gt_2026": n_app_dol_gt_26,
    "n_pa_dol_gt_2026": n_pa_dol_gt_26,
    "n_zero_fresh_2026": n_zero_fresh_26,
    "n_zero_fresh_with_dol_2026": n_zero_fresh_with_dol_26,
    "pa_hardest_hit": pa.head(15).to_dict("records"),
    "wpa_counties": wpa.to_dict("records"),
    "app_most_dominated": app_top.head(15).to_dict("records"),
}
with open(f"{DATA_DIR}/summary_tables.json", "w") as f:
    json.dump(summary, f, indent=2)
chg.to_parquet(f"{DATA_DIR}/county_change_2005_2026.parquet", index=False)
print("\nSaved summary_tables.json and county_change_2005_2026.parquet!")
