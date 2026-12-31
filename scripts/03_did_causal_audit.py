import json, time
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy import stats

t0 = time.time()
DATA_DIR = "/tmp/usda_audit/data"

print("=== Loading Clean Panel & Geocoded Stores ===")
stores = pd.read_parquet(f"{DATA_DIR}/snap_stores_clean.parquet")
panel = pd.read_parquet(f"{DATA_DIR}/county_year_panel.parquet")
counties = pd.read_parquet(f"{DATA_DIR}/counties_master.parquet")

st_meta = counties[["fips", "rucc", "is_rural", "is_appalachia", "state_abbr"]].drop_duplicates("fips")
stores = stores.merge(st_meta, on="fips", how="left")

geo = stores[stores["Latitude"].notna() & stores["Longitude"].notna() & (stores["Latitude"] != 0) & (stores["Longitude"] != 0)].copy()

R_EARTH_MI = 3958.7613
def latlon_to_xyz(lat, lon):
    lat_r = np.deg2rad(lat)
    lon_r = np.deg2rad(lon)
    return np.column_stack([
        R_EARTH_MI * np.cos(lat_r) * np.cos(lon_r),
        R_EARTH_MI * np.cos(lat_r) * np.sin(lon_r),
        R_EARTH_MI * np.sin(lat_r)
    ])

dgfd = geo[geo["dollar_brand"].isin(["Dollar General", "Family Dollar"])].copy().reset_index(drop=True)
indep = geo[geo["store_class"] == "Independent/Small Grocery"].copy().reset_index(drop=True)
print(f"Geocoded DG+FD stores: {len(dgfd):,} | Geocoded Independent Grocery stores: {len(indep):,}")

dgfd_xyz = latlon_to_xyz(dgfd["Latitude"].values, dgfd["Longitude"].values)
dgfd_auth_yr = dgfd["auth_year"].values
dgfd_tree = cKDTree(dgfd_xyz)

def run_cs21(df_panel, unit_col, time_col, g_col, y_col, cluster_col,
             strata_col=None, control_type="notyet", e_min=-5, e_max=5, n_boot=200, seed=42):
    rng = np.random.default_rng(seed)
    years = sorted(df_panel[time_col].unique())
    yr_to_idx = {y: i for i, y in enumerate(years)}
    
    meta_cols = [unit_col, g_col]
    if cluster_col != unit_col:
        meta_cols.append(cluster_col)
    if strata_col and strata_col not in meta_cols:
        meta_cols.append(strata_col)
    u_meta = df_panel[meta_cols].drop_duplicates(unit_col).set_index(unit_col)
    piv = df_panel.pivot(index=unit_col, columns=time_col, values=y_col).reindex(u_meta.index)
    Y = piv[years].values.astype(np.float64)
    G = u_meta[g_col].values.astype(int)
    CL = u_meta.index.values if cluster_col == unit_col else u_meta[cluster_col].values
    ST = u_meta[strata_col].values if strata_col else np.zeros(len(u_meta), dtype=int)
    uniq_st = np.unique(ST)
    
    cohorts = sorted([g for g in np.unique(G) if g > min(years) and g <= max(years)])
    event_times = [e for e in range(e_min, e_max + 1)]
    
    # Pre-cache (e_idx, dy, tm_indices, cm_indices) for ultra-fast vectorized bootstrap!
    cells_by_e = []
    for ei, e in enumerate(event_times):
        if e == -1:
            cells_by_e.append(None)
            continue
        cell_list = []
        for g in cohorts:
            t = g + e
            base_t = g - 1
            if t not in yr_to_idx or base_t not in yr_to_idx:
                continue
            dy = Y[:, yr_to_idx[t]] - Y[:, yr_to_idx[base_t]]
            valid_y = ~np.isnan(dy)
            t_all = (G == g) & valid_y
            if control_type == "notyet":
                c_all = ((G == 0) | (G > max(g, t))) & valid_y
            else:
                c_all = (G == 0) & valid_y
            for s in uniq_st:
                ti = np.where(t_all & (ST == s))[0]
                ci = np.where(c_all & (ST == s))[0]
                if len(ti) > 0 and len(ci) > 0:
                    cell_list.append((ti, ci, dy[ti], dy[ci]))
        cells_by_e.append(cell_list)
    
    def compute_theta(w):
        out = np.zeros(len(event_times))
        for ei, cell_list in enumerate(cells_by_e):
            if cell_list is None:
                out[ei] = 0.0
                continue
            num = 0.0
            den = 0.0
            for ti, ci, dyt, dyc in cell_list:
                wt = w[ti].sum()
                wc = w[ci].sum()
                if wt > 0 and wc > 0:
                    mt = np.dot(w[ti], dyt) / wt
                    mc = np.dot(w[ci], dyc) / wc
                    num += wt * (mt - mc)
                    den += wt
            out[ei] = (num / den) if den > 0 else np.nan
        return out
    
    pt = compute_theta(np.ones(len(G), dtype=np.float64))
    uniq_cl, cl_inv = np.unique(CL, return_inverse=True)
    n_cl = len(uniq_cl)
    boot_mat = np.zeros((n_boot, len(event_times)))
    for b in range(n_boot):
        cl_draws = rng.integers(0, n_cl, size=n_cl)
        cl_counts = np.bincount(cl_draws, minlength=n_cl).astype(np.float64)
        boot_mat[b] = compute_theta(cl_counts[cl_inv])
    
    se = np.nanstd(boot_mat, axis=0, ddof=1)
    pre_idx = [i for i, e in enumerate(event_times) if e < -1 and not np.isnan(pt[i])]
    pre_vec = pt[pre_idx]
    pre_boot = boot_mat[:, pre_idx]
    cov_pre = np.cov(pre_boot, rowvar=False)
    try:
        wald = float((pre_vec[0] ** 2) / cov_pre) if len(pre_idx) == 1 else float(pre_vec @ np.linalg.pinv(cov_pre) @ pre_vec)
        pre_pval = float(1.0 - stats.chi2.cdf(wald, df=len(pre_idx)))
    except Exception:
        wald, pre_pval = np.nan, np.nan
    
    post_idx = [i for i, e in enumerate(event_times) if 1 <= e <= 5 and not np.isnan(pt[i])]
    post_att = float(np.mean(pt[post_idx]))
    post_se = float(np.std(np.mean(boot_mat[:, post_idx], axis=1), ddof=1))
    post_p = float(2 * (1 - stats.norm.cdf(abs(post_att / post_se)))) if post_se > 0 else np.nan
    
    res_rows = []
    for i, e in enumerate(event_times):
        z = pt[i] / se[i] if (se[i] > 0 and e != -1) else 0.0
        p = float(2 * (1 - stats.norm.cdf(abs(z)))) if (se[i] > 0 and e != -1) else 1.0
        res_rows.append({
            "event_time": int(e),
            "att": float(pt[i]) if not np.isnan(pt[i]) else None,
            "se": float(se[i]) if not np.isnan(se[i]) else None,
            "ci_lo": float(pt[i] - 1.96 * se[i]) if not np.isnan(pt[i]) else None,
            "ci_hi": float(pt[i] + 1.96 * se[i]) if not np.isnan(pt[i]) else None,
            "p_val": p
        })
    return {
        "event_study": res_rows,
        "pre_trend_wald": wald,
        "pre_trend_df": len(pre_idx),
        "pre_trend_p": pre_pval,
        "post_1_5_att": post_att,
        "post_1_5_se": post_se,
        "post_1_5_p": post_p,
        "n_units": int(len(G)),
        "n_treated": int((G > 0).sum()),
        "n_never_treated": int((G == 0).sum()),
        "n_clusters": int(n_cl),
    }

results = {}

# ==============================================================================
# MODULE 1: TRACT-SCALE SPATIAL MICRO-MARKET CS21 EVENT-STUDY DiD
# ==============================================================================
print("\n=== MODULE 1: Tract-Scale Spatial Micro-Market CS21 Event-Study DiD ===")
indep["cell_id"] = (np.floor(indep["Latitude"] / 0.035).astype(int).astype(str) + "_" +
                    np.floor(indep["Longitude"] / 0.045).astype(int).astype(str))

indep_2005 = indep[(indep["auth_year"] <= 2005) & (indep["end_year"].isna() | (indep["end_year"] >= 2005))]
base_cells = indep_2005.groupby("cell_id").agg(
    lat=("Latitude", "mean"),
    lon=("Longitude", "mean"),
    fips=("fips", "first"),
    is_rural=("is_rural", "first"),
    is_appalachia=("is_appalachia", "first"),
    base_count=("Record ID", "count")
).reset_index()

cell_xyz = latlon_to_xyz(base_cells["lat"].values, base_cells["lon"].values)
def first_entry_year_within(xyz_arr, radius_mi):
    idx_lists = dgfd_tree.query_ball_point(xyz_arr, r=radius_mi)
    out = np.zeros(len(xyz_arr), dtype=int)
    for i, idxs in enumerate(idx_lists):
        if idxs:
            out[i] = int(dgfd_auth_yr[idxs].min())
    return out

base_cells["first_dgfd_2mi"] = first_entry_year_within(cell_xyz, 2.0)
base_cells["first_dgfd_5mi"] = first_entry_year_within(cell_xyz, 5.0)
base_cells["first_dgfd_10mi"] = first_entry_year_within(cell_xyz, 10.0)

cell_to_idx = {c: i for i, c in enumerate(base_cells["cell_id"].values)}
indep_in_base = indep[indep["cell_id"].isin(cell_to_idx)].copy()
c_idx = indep_in_base["cell_id"].map(cell_to_idx).values
a_yr = indep_in_base["auth_year"].values
e_yr = indep_in_base["end_year"].fillna(9999).astype(int).values

mm_rows = []
for yr in range(2005, 2026):
    act = (a_yr <= yr) & (e_yr >= yr)
    cnt = np.bincount(c_idx[act], minlength=len(base_cells))
    mm_rows.append(pd.DataFrame({"cell_id": base_cells["cell_id"].values, "year": yr, "indep_cnt": cnt}))
mm_panel = pd.concat(mm_rows, ignore_index=True).merge(
    base_cells[["cell_id", "fips", "is_rural", "is_appalachia", "base_count",
                "first_dgfd_2mi", "first_dgfd_5mi", "first_dgfd_10mi"]], on="cell_id", how="left"
)
mm_panel["pct_capacity"] = (mm_panel["indep_cnt"] / mm_panel["base_count"]) * 100.0

for rad_label, col_g in [("2mi", "first_dgfd_2mi"), ("5mi", "first_dgfd_5mi")]:
    sub_clean = mm_panel[(mm_panel[col_g] == 0) | ((mm_panel[col_g] >= 2007) & (mm_panel[col_g] <= 2022))].copy()
    sub_clean["G"] = sub_clean[col_g]
    
    res_all = run_cs21(sub_clean, "cell_id", "year", "G", "pct_capacity", "fips", strata_col="is_rural", control_type="notyet", n_boot=200)
    res_rural = run_cs21(sub_clean[sub_clean["is_rural"] == 1], "cell_id", "year", "G", "pct_capacity", "fips", control_type="notyet", n_boot=200)
    res_metro = run_cs21(sub_clean[sub_clean["is_rural"] == 0], "cell_id", "year", "G", "pct_capacity", "fips", control_type="notyet", n_boot=200)
    res_rural_never = run_cs21(sub_clean[sub_clean["is_rural"] == 1], "cell_id", "year", "G", "pct_capacity", "fips", control_type="never", n_boot=200)
    
    results[f"micromarket_cs21_{rad_label}_all"] = res_all
    results[f"micromarket_cs21_{rad_label}_rural"] = res_rural
    results[f"micromarket_cs21_{rad_label}_metro"] = res_metro
    results[f"micromarket_cs21_{rad_label}_rural_never"] = res_rural_never
    
    print(f"[CS21 Micro-Market {rad_label}]")
    print(f"  RURAL (N={res_rural['n_units']:,}, Tr={res_rural['n_treated']:,}): Post(1..5) = {res_rural['post_1_5_att']:+.2f} pp (SE={res_rural['post_1_5_se']:.2f}, p={res_rural['post_1_5_p']:.4g}) | Pre-trend p = {res_rural['pre_trend_p']:.4f}")
    print(f"  RURAL-NEVER: Post(1..5) = {res_rural_never['post_1_5_att']:+.2f} pp (SE={res_rural_never['post_1_5_se']:.2f}, p={res_rural_never['post_1_5_p']:.4g}) | Pre-trend p = {res_rural_never['pre_trend_p']:.4f}")
    print(f"  METRO (N={res_metro['n_units']:,}, Tr={res_metro['n_treated']:,}): Post(1..5) = {res_metro['post_1_5_att']:+.2f} pp (SE={res_metro['post_1_5_se']:.2f}, p={res_metro['post_1_5_p']:.4g}) | Pre-trend p = {res_metro['pre_trend_p']:.4f}")

# Spatial Placebo Ring 5-10 mi (Rural & All)
ring_sub = mm_panel[(mm_panel["first_dgfd_5mi"] == 0) & ((mm_panel["first_dgfd_10mi"] == 0) | ((mm_panel["first_dgfd_10mi"] >= 2007) & (mm_panel["first_dgfd_10mi"] <= 2022)))].copy()
ring_sub["G"] = ring_sub["first_dgfd_10mi"]
res_ring = run_cs21(ring_sub, "cell_id", "year", "G", "pct_capacity", "fips", strata_col="is_rural", control_type="notyet", n_boot=200)
res_ring_rural = run_cs21(ring_sub[ring_sub["is_rural"] == 1], "cell_id", "year", "G", "pct_capacity", "fips", control_type="notyet", n_boot=200)
results["micromarket_cs21_placebo_ring_5_10mi"] = res_ring
results["micromarket_cs21_placebo_ring_5_10mi_rural"] = res_ring_rural
print(f"[Spatial Placebo Ring 5-10 mi] ALL: Post(1..5) = {res_ring['post_1_5_att']:+.2f} pp (p={res_ring['post_1_5_p']:.3f}, pre-p={res_ring['pre_trend_p']:.3f}) | RURAL: {res_ring_rural['post_1_5_att']:+.2f} pp (p={res_ring_rural['post_1_5_p']:.3f}, pre-p={res_ring_rural['pre_trend_p']:.3f})")

# ==============================================================================
# MODULE 2: COUNTY-LEVEL CS21 STAGGERED DiD (3,143 US COUNTIES, 2005-2025)
# ==============================================================================
print("\n=== MODULE 2: County-Level CS21 Staggered Event-Study DiD (2005-2025) ===")
c_pan = panel[(panel["year"] >= 2005) & (panel["year"] <= 2025)].copy()
dgfd_by_cty = dgfd.groupby("fips")["auth_year"].min().to_dict()
c_pan["first_dgfd_yr"] = c_pan["fips"].map(dgfd_by_cty).fillna(0).astype(int)

c_clean = c_pan[(c_pan["first_dgfd_yr"] == 0) | ((c_pan["first_dgfd_yr"] >= 2007) & (c_pan["first_dgfd_yr"] <= 2022))].copy()
c_clean["G"] = c_clean["first_dgfd_yr"]
res_cty_indep = run_cs21(c_clean, "fips", "year", "G", "indep_per_10k", "fips", strata_col="is_rural", control_type="notyet", n_boot=200)
res_cty_fresh = run_cs21(c_clean, "fips", "year", "G", "fresh_per_10k", "fips", strata_col="is_rural", control_type="notyet", n_boot=200)
res_cty_rural_fresh = run_cs21(c_clean[c_clean["is_rural"] == 1], "fips", "year", "G", "fresh_per_10k", "fips", control_type="notyet", n_boot=200)
res_cty_rural_indep = run_cs21(c_clean[c_clean["is_rural"] == 1], "fips", "year", "G", "indep_per_10k", "fips", control_type="notyet", n_boot=200)

results["county_cs21_indep_per_10k"] = res_cty_indep
results["county_cs21_fresh_per_10k"] = res_cty_fresh
results["county_cs21_rural_fresh_per_10k"] = res_cty_rural_fresh
results["county_cs21_rural_indep_per_10k"] = res_cty_rural_indep

print(f"[County CS21 First-Entry (N={res_cty_fresh['n_units']:,}, Tr={res_cty_fresh['n_treated']:,}, Never={res_cty_fresh['n_never_treated']:,})]")
print(f"  ALL Indep/10k:   Post(1..5) = {res_cty_indep['post_1_5_att']:+.4f} (SE={res_cty_indep['post_1_5_se']:.4f}, p={res_cty_indep['post_1_5_p']:.4g}) | Pre-trend p = {res_cty_indep['pre_trend_p']:.4f}")
print(f"  ALL Fresh/10k:   Post(1..5) = {res_cty_fresh['post_1_5_att']:+.4f} (SE={res_cty_fresh['post_1_5_se']:.4f}, p={res_cty_fresh['post_1_5_p']:.4g}) | Pre-trend p = {res_cty_fresh['pre_trend_p']:.4f}")
print(f"  RURAL Indep/10k: Post(1..5) = {res_cty_rural_indep['post_1_5_att']:+.4f} (SE={res_cty_rural_indep['post_1_5_se']:.4f}, p={res_cty_rural_indep['post_1_5_p']:.4g}) | Pre-trend p = {res_cty_rural_indep['pre_trend_p']:.4f}")
print(f"  RURAL Fresh/10k: Post(1..5) = {res_cty_rural_fresh['post_1_5_att']:+.4f} (SE={res_cty_rural_fresh['post_1_5_se']:.4f}, p={res_cty_rural_fresh['post_1_5_p']:.4g}) | Pre-trend p = {res_cty_rural_fresh['pre_trend_p']:.4f}")

# Full-Universe Intensity Shock: First year county crosses >= 1.0 DG/FD per 10k residents
c_pan["dgfd_cnt"] = c_pan["dg"] + c_pan["fd"]
c_pan["dgfd_per_10k"] = c_pan["dgfd_cnt"] / (c_pan["pop"] / 10000.0)
cross_yr = c_pan[c_pan["dgfd_per_10k"] >= 1.0].groupby("fips")["year"].min().to_dict()
c_pan["cross_1per10k_yr"] = c_pan["fips"].map(cross_yr).fillna(0).astype(int)
c_int = c_pan[(c_pan["cross_1per10k_yr"] == 0) | ((c_pan["cross_1per10k_yr"] >= 2007) & (c_pan["cross_1per10k_yr"] <= 2022))].copy()
c_int["G"] = c_int["cross_1per10k_yr"]
res_int_fresh = run_cs21(c_int, "fips", "year", "G", "fresh_per_10k", "fips", strata_col="is_rural", control_type="notyet", n_boot=200)
res_int_rural = run_cs21(c_int[c_int["is_rural"] == 1], "fips", "year", "G", "fresh_per_10k", "fips", control_type="notyet", n_boot=200)
results["county_cs21_intensity_1per10k_all"] = res_int_fresh
results["county_cs21_intensity_1per10k_rural"] = res_int_rural
print(f"[County CS21 Intensity (>=1.0 DG/FD per 10k; N={res_int_fresh['n_units']:,}, Tr={res_int_fresh['n_treated']:,})]")
print(f"  ALL Fresh/10k:   Post(1..5) = {res_int_fresh['post_1_5_att']:+.4f} (SE={res_int_fresh['post_1_5_se']:.4f}, p={res_int_fresh['post_1_5_p']:.4g}) | Pre-trend p = {res_int_fresh['pre_trend_p']:.4f}")
print(f"  RURAL Fresh/10k: Post(1..5) = {res_int_rural['post_1_5_att']:+.4f} (SE={res_int_rural['post_1_5_se']:.4f}, p={res_int_rural['post_1_5_p']:.4g}) | Pre-trend p = {res_int_rural['pre_trend_p']:.4f}")

# ==============================================================================
# MODULE 3: STORE-LEVEL 1-TO-5 YEAR EXIT PROBABILITY (2-MILE & 5-MILE + PLACEBO)
# ==============================================================================
print("\n=== MODULE 3: Store-Level 1-5 Year Independent Grocery Exit Probability (2mi & 5mi + Placebo) ===")
indep_xyz = latlon_to_xyz(indep["Latitude"].values, indep["Longitude"].values)
indep["first_dgfd_2mi"] = first_entry_year_within(indep_xyz, 2.0)
indep["first_dgfd_5mi"] = first_entry_year_within(indep_xyz, 5.0)
indep["first_dgfd_10mi"] = first_entry_year_within(indep_xyz, 10.0)

DIV_MAP = {
    'CT':'NE','ME':'NE','MA':'NE','NH':'NE','RI':'NE','VT':'NE','NJ':'NE','NY':'NE','PA':'NE',
    'IL':'MW','IN':'MW','MI':'MW','OH':'MW','WI':'MW','IA':'MW','KS':'MW','MN':'MW','MO':'MW','NE':'MW','ND':'MW','SD':'MW',
    'DE':'SO','FL':'SO','GA':'SO','MD':'SO','NC':'SO','SC':'SO','VA':'SO','DC':'SO','WV':'SO','AL':'SO','KY':'SO','MS':'SO','TN':'SO','AR':'SO','LA':'SO','OK':'SO','TX':'SO',
    'AZ':'WE','CO':'WE','ID':'WE','MT':'WE','NV':'WE','NM':'WE','UT':'WE','WY':'WE','AK':'WE','CA':'WE','HI':'WE','OR':'WE','WA':'WE'
}
indep["region"] = indep["state_abbr"].map(DIV_MAP).fillna("OTHER")

def store_exit_hazard_audit(df_st, radius_col, horizons=[1,2,3,4,5], g_range=(2007, 2020),
                            rural_filter=None, app_filter=None, placebo_shift=0, n_boot=200, seed=123):
    rng = np.random.default_rng(seed)
    sub = df_st.copy()
    if rural_filter is not None:
        sub = sub[sub["is_rural"] == rural_filter]
    if app_filter is not None:
        sub = sub[sub["is_appalachia"] == app_filter]
    
    records = []
    max_h = max(horizons)
    for g in range(g_range[0], g_range[1] + 1):
        active_g = (sub["auth_year"] < g) & (sub["end_year"].isna() | (sub["end_year"] >= g))
        s_g = sub[active_g]
        if placebo_shift == 0:
            tr = s_g[s_g[radius_col] == g].copy()
            ct = s_g[(s_g["first_dgfd_5mi"] == 0) | (s_g["first_dgfd_5mi"] > g + max_h)].copy()
        else:
            tr = s_g[s_g[radius_col] == (g + placebo_shift)].copy()
            ct = s_g[(s_g["first_dgfd_5mi"] == 0) | (s_g["first_dgfd_5mi"] > g + placebo_shift)].copy()
        if len(tr) == 0 or len(ct) == 0:
            continue
        tr["is_tr"] = 1
        tr["cohort_g"] = g
        ct["is_tr"] = 0
        ct["cohort_g"] = g
        records.append(pd.concat([tr[["Record ID", "fips", "region", "is_rural", "end_year", "is_tr", "cohort_g"]],
                                  ct[["Record ID", "fips", "region", "is_rural", "end_year", "is_tr", "cohort_g"]]], ignore_index=True))
    
    pooled = pd.concat(records, ignore_index=True)
    pooled["stratum"] = pooled["cohort_g"].astype(str) + "_" + pooled["region"].astype(str) + "_" + pooled["is_rural"].astype(str)
    for h in horizons:
        pooled[f"exit_{h}"] = ((pooled["end_year"].notna()) & (pooled["end_year"] <= pooled["cohort_g"] + h - 1)).astype(np.float64)
    
    st_codes, _ = pd.factorize(pooled["stratum"])
    n_st = st_codes.max() + 1
    is_tr = pooled["is_tr"].values
    cl_codes, uniq_cl = pd.factorize(pooled["fips"])
    n_cl = len(uniq_cl)
    exit_mat = pooled[[f"exit_{h}" for h in horizons]].values
    
    def calc_stats(w=None):
        if w is None:
            w = np.ones(len(pooled), dtype=np.float64)
        wt_st = np.bincount(st_codes, weights=w * is_tr, minlength=n_st)
        wc_st = np.bincount(st_codes, weights=w * (1 - is_tr), minlength=n_st)
        valid_st = (wt_st > 0) & (wc_st > 0)
        tot_wt = wt_st[valid_st].sum()
        tr_rates = np.zeros(len(horizons))
        ct_rates = np.zeros(len(horizons))
        for hi in range(len(horizons)):
            y = exit_mat[:, hi]
            yt = np.bincount(st_codes, weights=w * is_tr * y, minlength=n_st)
            yc = np.bincount(st_codes, weights=w * (1 - is_tr) * y, minlength=n_st)
            mt = np.zeros(n_st)
            mc = np.zeros(n_st)
            mt[valid_st] = yt[valid_st] / wt_st[valid_st]
            mc[valid_st] = yc[valid_st] / wc_st[valid_st]
            tr_rates[hi] = np.dot(wt_st[valid_st], mt[valid_st]) / tot_wt
            ct_rates[hi] = np.dot(wt_st[valid_st], mc[valid_st]) / tot_wt
        return tr_rates, ct_rates, tr_rates - ct_rates
    
    tr_r, ct_r, diff_r = calc_stats(None)
    boot_diff = np.zeros((n_boot, len(horizons)))
    for b in range(n_boot):
        cl_draws = rng.integers(0, n_cl, size=n_cl)
        cl_cnt = np.bincount(cl_draws, minlength=n_cl).astype(np.float64)
        _, _, boot_diff[b] = calc_stats(cl_cnt[cl_codes])
    se_diff = np.std(boot_diff, axis=0, ddof=1)
    
    out = []
    for hi, h in enumerate(horizons):
        z = diff_r[hi] / se_diff[hi] if se_diff[hi] > 0 else 0.0
        p = float(2 * (1 - stats.norm.cdf(abs(z))))
        out.append({
            "horizon_yr": int(h),
            "treated_exit_pct": float(tr_r[hi] * 100),
            "control_exit_pct": float(ct_r[hi] * 100),
            "diff_pp": float(diff_r[hi] * 100),
            "se_pp": float(se_diff[hi] * 100),
            "ci_lo_pp": float((diff_r[hi] - 1.96 * se_diff[hi]) * 100),
            "ci_hi_pp": float((diff_r[hi] + 1.96 * se_diff[hi]) * 100),
            "rel_risk": float(tr_r[hi] / ct_r[hi]) if ct_r[hi] > 0 else None,
            "p_val": p
        })
    return {
        "n_treated_stores": int((is_tr == 1).sum()),
        "n_control_store_years": int((is_tr == 0).sum()),
        "n_county_clusters": int(n_cl),
        "horizons": out
    }

for lbl, rcol, rfilt, afilt in [
    ("2mi_all", "first_dgfd_2mi", None, None),
    ("2mi_rural", "first_dgfd_2mi", 1, None),
    ("2mi_metro", "first_dgfd_2mi", 0, None),
    ("5mi_all", "first_dgfd_5mi", None, None),
    ("5mi_rural", "first_dgfd_5mi", 1, None),
    ("5mi_metro", "first_dgfd_5mi", 0, None),
    ("5mi_appalachia", "first_dgfd_5mi", None, 1),
]:
    res_h = store_exit_hazard_audit(indep, rcol, horizons=[1,2,3,4,5], g_range=(2007, 2020), rural_filter=rfilt, app_filter=afilt, placebo_shift=0, n_boot=200)
    results[f"store_exit_{lbl}"] = res_h
    h5 = res_h["horizons"][-1]
    h3 = res_h["horizons"][2]
    print(f"  {lbl:15s} (N_tr={res_h['n_treated_stores']:5,}): 3-yr diff = {h3['diff_pp']:+.2f} pp (p={h3['p_val']:.4g}) | 5-yr: Tr={h5['treated_exit_pct']:.1f}% vs Ctrl={h5['control_exit_pct']:.1f}% -> {h5['diff_pp']:+.2f} pp (SE={h5['se_pp']:.2f}, RR={h5['rel_risk']:.2f}x, p={h5['p_val']:.4g})")

# Strict 4-year pre-trend placebo test (1, 2, 3 years BEFORE the dollar store arrives!)
for lbl, rcol, rfilt in [
    ("placebo_2mi_all", "first_dgfd_2mi", None),
    ("placebo_2mi_rural", "first_dgfd_2mi", 1),
    ("placebo_5mi_rural", "first_dgfd_5mi", 1),
]:
    res_p = store_exit_hazard_audit(indep, rcol, horizons=[1,2,3], g_range=(2006, 2018), rural_filter=rfilt, placebo_shift=4, n_boot=200)
    results[f"store_exit_{lbl}"] = res_p
    h3 = res_p["horizons"][-1]
    print(f"  {lbl:18s} (N_tr={res_p['n_treated_stores']:5,}): Pre-entry 3-yr placebo diff = {h3['diff_pp']:+.2f} pp (SE={h3['se_pp']:.2f}, p={h3['p_val']:.4g})")

with open(f"{DATA_DIR}/causal_results.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved causal_results.json! Elapsed: {time.time() - t0:.1f}s")
