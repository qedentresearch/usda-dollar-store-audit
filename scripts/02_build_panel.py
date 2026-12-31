import os, re, json
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from scipy.spatial import cKDTree

DATA_DIR = "/tmp/usda_audit/data"

print("=== STEP 1: Load & Harmonize US Census County Populations (2000-2025) ===")
c10 = pd.read_csv(f"{DATA_DIR}/co_est2010.csv", encoding="latin1")
c10 = c10[c10["SUMLEV"] == 50].copy()
c10["fips"] = c10["STATE"].astype(int).astype(str).str.zfill(2) + c10["COUNTY"].astype(int).astype(str).str.zfill(3)
c10 = c10[["fips", "STNAME", "CTYNAME"] + [f"POPESTIMATE{y}" for y in range(2000, 2010)]]

c20 = pd.read_csv(f"{DATA_DIR}/co_est2020.csv", encoding="latin1")
c20 = c20[c20["SUMLEV"] == 50].copy()
c20["fips"] = c20["STATE"].astype(int).astype(str).str.zfill(2) + c20["COUNTY"].astype(int).astype(str).str.zfill(3)
c20_2020 = c20[["fips", "POPESTIMATE2020"]].copy()
c20 = c20[["fips", "STNAME", "CTYNAME"] + [f"POPESTIMATE{y}" for y in range(2010, 2020)]]

c25 = pd.read_csv(f"{DATA_DIR}/co_est2025.csv", encoding="latin1")
c25_st = c25[(c25["SUMLEV"] == 40) & (c25["STATE"] == 9)].iloc[0]
ct_growth = {y: c25_st[f"POPESTIMATE{y}"] / c25_st["POPESTIMATE2020"] for y in range(2020, 2026)}
c25 = c25[c25["SUMLEV"] == 50].copy()
c25["fips"] = c25["STATE"].astype(int).astype(str).str.zfill(2) + c25["COUNTY"].astype(int).astype(str).str.zfill(3)
c25 = c25[["fips", "STNAME", "CTYNAME"] + [f"POPESTIMATE{y}" for y in range(2020, 2026)]]

rucc_raw = pd.read_csv(f"{DATA_DIR}/rucc_2023.csv", encoding="latin1")
rucc_raw["fips"] = rucc_raw["FIPS"].astype(int).astype(str).str.zfill(5)
rucc_piv = rucc_raw.pivot(index=["fips", "State", "County_Name"], columns="Attribute", values="Value").reset_index()
rucc_piv["RUCC_2023"] = pd.to_numeric(rucc_piv["RUCC_2023"], errors="coerce")
rucc_piv = rucc_piv[rucc_piv["fips"].str[:2].astype(int) <= 56].copy()

FIPS_REMAP = {
    "46113": "46102", # Shannon -> Oglala Lakota SD
    "02270": "02158", # Wade Hampton -> Kusilvak AK
    "51515": "51019", # Bedford City -> Bedford County VA
    "12025": "12086", # Dade -> Miami-Dade FL
}
for df_c in (c10, c20, c20_2020, c25):
    df_c["fips"] = df_c["fips"].replace(FIPS_REMAP)

pop10 = c10.groupby("fips", as_index=False)[[f"POPESTIMATE{y}" for y in range(2000, 2010)]].sum()
pop20 = c20.groupby("fips", as_index=False)[[f"POPESTIMATE{y}" for y in range(2010, 2020)]].sum()
pop25 = c25.groupby("fips", as_index=False)[[f"POPESTIMATE{y}" for y in range(2020, 2026)]].sum()
c20_2020_s = c20_2020.groupby("fips")["POPESTIMATE2020"].sum()

meta = c20[["fips", "STNAME", "CTYNAME"]].drop_duplicates("fips").copy()
counties = meta.merge(pop10, on="fips", how="left").merge(pop20, on="fips", how="left").merge(pop25, on="fips", how="left")

ct_mask = counties["fips"].str.startswith("09")
for y in range(2020, 2026):
    counties.loc[ct_mask, f"POPESTIMATE{y}"] = (counties.loc[ct_mask, "fips"].map(c20_2020_s) * ct_growth[y]).round()

vc_mask = counties["fips"] == "02261"
if vc_mask.any():
    ak_sum = pop25[pop25["fips"].isin(["02063", "02066"])].sum(numeric_only=True)
    for y in range(2020, 2026):
        counties.loc[vc_mask, f"POPESTIMATE{y}"] = ak_sum[f"POPESTIMATE{y}"]

pop_cols = [f"POPESTIMATE{y}" for y in range(2000, 2026)]
counties[pop_cols] = counties[pop_cols].bfill(axis=1).ffill(axis=1)
# Entering 2026 uses official Vintage 2025 July 1, 2025 Census estimate
counties["POPESTIMATE2026"] = counties["POPESTIMATE2025"]

rucc_map = dict(zip(rucc_piv["fips"], rucc_piv["RUCC_2023"]))
ct_legacy_rucc = {
    "09001": 2, "09003": 1, "09005": 4, "09007": 1,
    "09009": 2, "09011": 2, "09013": 1, "09015": 2,
    "02261": 9,
}
counties["rucc"] = counties["fips"].map(rucc_map).fillna(counties["fips"].map(ct_legacy_rucc)).fillna(6).astype(int)
counties["is_rural"] = (counties["rucc"] >= 4).astype(int)

STATE_ABBR = {
    'Alabama':'AL','Alaska':'AK','Arizona':'AZ','Arkansas':'AR','California':'CA','Colorado':'CO',
    'Connecticut':'CT','Delaware':'DE','District of Columbia':'DC','Florida':'FL','Georgia':'GA',
    'Hawaii':'HI','Idaho':'ID','Illinois':'IL','Indiana':'IN','Iowa':'IA','Kansas':'KS','Kentucky':'KY',
    'Louisiana':'LA','Maine':'ME','Maryland':'MD','Massachusetts':'MA','Michigan':'MI','Minnesota':'MN',
    'Mississippi':'MS','Missouri':'MO','Montana':'MT','Nebraska':'NE','Nevada':'NV','New Hampshire':'NH',
    'New Jersey':'NJ','New Mexico':'NM','New York':'NY','North Carolina':'NC','North Dakota':'ND',
    'Ohio':'OH','Oklahoma':'OK','Oregon':'OR','Pennsylvania':'PA','Rhode Island':'RI','South Carolina':'SC',
    'South Dakota':'SD','Tennessee':'TN','Texas':'TX','Utah':'UT','Vermont':'VT','Virginia':'VA',
    'Washington':'WA','West Virginia':'WV','Wisconsin':'WI','Wyoming':'WY'
}
counties["state_abbr"] = counties["STNAME"].map(STATE_ABBR)

def norm_county_name(s, strip_city=False):
    s = str(s).upper().strip()
    s = re.sub(r"\b(COUNTY|PARISH|BOROUGH|CENSUS AREA|MUNICIPALITY|CITY AND BOROUGH)\b", "", s)
    if strip_city:
        s = re.sub(r"\bCITY\b", "", s)
    s = re.sub(r"[^A-Z0-9 ]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

counties["cty_norm"] = counties["CTYNAME"].apply(lambda x: norm_county_name(x, strip_city=False))
counties["cty_nocity"] = counties["CTYNAME"].apply(lambda x: norm_county_name(x, strip_city=True))
counties["is_indep_city"] = counties["CTYNAME"].str.endswith(" city").astype(int)

print("\n=== STEP 2: Parse Official 423 ARC Appalachian Counties ===")
with open(f"{DATA_DIR}/arc_counties.html", "r", encoding="utf-8", errors="ignore") as f:
    soup = BeautifulSoup(f.read(), "html.parser")

lines = [l.strip() for l in soup.get_text("\n").split("\n") if l.strip()]
arc_entries = []
for i, l in enumerate(lines):
    if l in STATE_ABBR and i + 2 < len(lines) and re.match(r"^\(\d+\s*count", lines[i+1], re.I):
        st = STATE_ABBR[l]
        raw_list = lines[i+2]
        # Handle VA independent cities note if on same or next line
        for cty in raw_list.split(","):
            cty_clean = re.sub(r"\(.*?\)", "", cty).strip().rstrip(".")
            cty_clean = re.sub(r"^and\s+", "", cty_clean, flags=re.I).strip()
            if cty_clean:
                arc_entries.append((st, cty_clean))

# ARC Virginia also includes 8 independent cities: Bristol, Buena Vista, Covington, Galax, Lexington, Martinsville, Norton, Radford
# Check if they were in lines[i+2] or next line
va_arc = [c for s, c in arc_entries if s == "VA"]
print(f"Parsed {len(arc_entries)} ARC entries (VA count={len(va_arc)})")

arc_nospace = {(st, norm_county_name(c, strip_city=False).replace(" ", "")) for st, c in arc_entries}
# Add the 8 official ARC VA independent cities explicitly (they are listed as a footnote on ARC page)
VA_ARC_CITIES = {"BRISTOL", "BUENAVISTA", "COVINGTON", "GALAX", "LEXINGTON", "MARTINSVILLE", "NORTON", "RADFORD"}

def is_arc_row(r):
    st = r["state_abbr"]
    ns = r["cty_norm"].replace(" ", "")
    ns_nc = r["cty_nocity"].replace(" ", "")
    if st == "VA" and r["is_indep_city"] == 1:
        return 1 if ns_nc in VA_ARC_CITIES else 0
    return 1 if (st, ns) in arc_nospace else 0

counties["is_appalachia"] = counties.apply(is_arc_row, axis=1)
print(f"Matched ARC Appalachian counties: {counties['is_appalachia'].sum()} (official ARC = 423)")
print("ARC counties by state:", counties[counties["is_appalachia"] == 1].groupby("state_abbr").size().to_dict())
counties.to_parquet(f"{DATA_DIR}/counties_master.parquet", index=False)

print("\n=== STEP 3: Load, Classify & Geocode-Match All 703,441 SNAP Stores ===")
snap = pd.read_csv(f"{DATA_DIR}/Historical SNAP Retailer Locator Data 2005-2025.csv", low_memory=False)
snap["auth_dt"] = pd.to_datetime(snap["Authorization Date"], errors="coerce")
snap["end_dt"] = pd.to_datetime(snap["End Date"], errors="coerce")
snap["auth_year"] = snap["auth_dt"].dt.year.astype(int)
snap["end_year"] = snap["end_dt"].dt.year

name_u = snap["Store Name"].fillna("").str.upper().str.strip()
stype = snap["Store Type"].fillna("Unknown").str.strip()

is_dg = name_u.str.contains(r"\bDOLLAR GENERAL\b|\bDG MARKET\b|\bDGX\b|\bDOLLAR GEN\b|\bPOPSHELF\b", regex=True)
is_fd = name_u.str.contains(r"\bFAMILY DOLLAR\b", regex=True)
is_dt = name_u.str.contains(r"\bDOLLAR TREE\b", regex=True)
is_dollar_chain = is_dg | is_fd | is_dt

snap["dollar_brand"] = np.where(is_dg, "Dollar General",
                       np.where(is_fd & is_dt, "FD/DT Combo",
                       np.where(is_fd, "Family Dollar",
                       np.where(is_dt, "Dollar Tree", "None"))))

out_cls = np.full(len(snap), "Other/Specialty", dtype=object)
out_cls[stype.isin(["Convenience Store"])] = "Convenience Store"
out_cls[stype.isin(["Small Grocery Store", "Medium Grocery Store", "Large Grocery Store"])] = "Independent/Small Grocery"
out_cls[stype.isin(["Supermarket", "Super Store"])] = "Supermarket/Superstore"
out_cls[stype.isin(["Combination Grocery/Other"])] = "Other Combination"
out_cls[is_dollar_chain.values] = "Dollar Chain"
snap["store_class"] = out_cls

us_states = set(STATE_ABBR.values())
snap["State"] = snap["State"].fillna("").str.upper().str.strip()
snap_us = snap[snap["State"].isin(us_states)].copy()

# Build comprehensive lookup
cty_lookup = {}
nospace_lookup = {}
for _, r in counties.iterrows():
    st = r["state_abbr"]
    nm = r["cty_norm"]
    nc = r["cty_nocity"]
    full_u = re.sub(r"[^A-Z0-9 ]", "", r["CTYNAME"].upper()).strip()
    cty_lookup[(st, full_u)] = r["fips"]
    if r["is_indep_city"] == 1:
        cty_lookup[(st, nm)] = r["fips"]
        cty_lookup[(st, nc + " CITY")] = r["fips"]
        nospace_lookup[(st, nm.replace(" ", ""))] = r["fips"]
        # For VA cities without same-named county, also map bare name
        if (st, nc) not in cty_lookup:
            cty_lookup[(st, nc)] = r["fips"]
        if (st, nc.replace(" ", "")) not in nospace_lookup:
            nospace_lookup[(st, nc.replace(" ", ""))] = r["fips"]
    else:
        cty_lookup[(st, nm)] = r["fips"]
        nospace_lookup[(st, nm.replace(" ", ""))] = r["fips"]
        if nm.startswith("ST "):
            cty_lookup[(st, "SAINT " + nm[3:])] = r["fips"]
            nospace_lookup[(st, ("SAINT" + nm[3:]).replace(" ", ""))] = r["fips"]

SNAP_COUNTY_FIX = {
    ("VA", "BEDFORD CITY"): "51019",
    ("SD", "SHANNON"): "46102",
    ("AK", "WADE HAMPTON"): "02158",
    ("FL", "DADE"): "12086",
    ("DC", "DISTRICT OF COLUMBIA"): "11001",
    ("DC", "DIST OF COLUMBIA"): "11001",
    ("DC", "WASHINGTON"): "11001",
    ("MD", "BALTIMORE CITY"): "24510",
    ("MO", "ST LOUIS CITY"): "29510",
    ("MO", "SAINT LOUIS CITY"): "29510",
    ("NV", "CARSON CITY"): "32510",
    ("NM", "DONA ANA"): "35013",
    ("NM", "DOA ANA"): "35013",
}

def map_snap_fips(st, cty_raw):
    c_raw = re.sub(r"[^A-Z0-9 ]", "", str(cty_raw).upper()).strip()
    if (st, c_raw) in SNAP_COUNTY_FIX:
        return SNAP_COUNTY_FIX[(st, c_raw)]
    if (st, c_raw) in cty_lookup:
        return cty_lookup[(st, c_raw)]
    c_norm = norm_county_name(cty_raw)
    if (st, c_norm) in SNAP_COUNTY_FIX:
        return SNAP_COUNTY_FIX[(st, c_norm)]
    if (st, c_norm) in cty_lookup:
        return cty_lookup[(st, c_norm)]
    ns = c_norm.replace(" ", "")
    if (st, ns) in nospace_lookup:
        return nospace_lookup[(st, ns)]
    return None

snap_us["fips"] = [map_snap_fips(s, c) for s, c in zip(snap_us["State"], snap_us["County"].fillna(""))]
matched_12 = snap_us["fips"].notna().sum()
print(f"Pass 1+2 exact/norm county match: {matched_12:,} / {len(snap_us):,} ({matched_12/len(snap_us)*100:.2f}%)")

unm = snap_us["fips"].isna()
if unm.sum() > 0:
    valid_matched = snap_us[snap_us["fips"].notna() & snap_us["Latitude"].notna() & (snap_us["Latitude"] != 0)]
    centroids = valid_matched.groupby(["State", "fips"])[["Latitude", "Longitude"]].median().reset_index()
    for st, grp in snap_us[unm & snap_us["Latitude"].notna() & (snap_us["Latitude"] != 0)].groupby("State"):
        c_st = centroids[centroids["State"] == st]
        if len(c_st) == 0: continue
        tree = cKDTree(c_st[["Latitude", "Longitude"]].values)
        _, idx = tree.query(grp[["Latitude", "Longitude"]].values)
        snap_us.loc[grp.index, "fips"] = c_st["fips"].values[idx]

matched_3 = snap_us["fips"].notna().sum()
print(f"Pass 3 final county match: {matched_3:,} / {len(snap_us):,} ({matched_3/len(snap_us)*100:.2f}%)")

keep_cols = ["Record ID", "Store Name", "Store Type", "store_class", "dollar_brand",
             "City", "State", "Zip Code", "County", "fips", "Latitude", "Longitude",
             "auth_dt", "end_dt", "auth_year", "end_year"]
snap_us[keep_cols].to_parquet(f"{DATA_DIR}/snap_stores_clean.parquet", index=False)

print("\n=== STEP 4: Build 3,143-County x 27-Year Panel (2000-2026) ===")
# Vectorized interval counting per county!
# Snapshot dates: July 1 of 2000..2025, plus Dec 31, 2025 labeled as 2026 (entering 2026)
valid = snap_us[snap_us["fips"].notna()].copy()
# Convert dates to integer YYYYMMDD for ultra-fast vectorized comparison
auth_int = (valid["auth_dt"].dt.year * 10000 + valid["auth_dt"].dt.month * 100 + valid["auth_dt"].dt.day).values
end_int = np.where(valid["end_dt"].isna(), 99991231,
                   (valid["end_dt"].dt.year.fillna(9999) * 10000 + valid["end_dt"].dt.month.fillna(12) * 100 + valid["end_dt"].dt.day.fillna(31)).values).astype(int)

fips_list = counties["fips"].values
fips_to_idx = {f: i for i, f in enumerate(fips_list)}
store_cidx = valid["fips"].map(fips_to_idx).values
cls_arr = valid["store_class"].values
brand_arr = valid["dollar_brand"].values
auth_yr_arr = valid["auth_year"].values
end_yr_arr = valid["end_year"].fillna(-1).astype(int).values

years = list(range(2000, 2027))
snap_dates = [y * 10000 + 701 for y in range(2000, 2026)] + [20251231]

n_c = len(fips_list)
n_y = len(years)

classes = {
    "supermarket": (cls_arr == "Supermarket/Superstore"),
    "indep_grocery": (cls_arr == "Independent/Small Grocery"),
    "dollar_chain": (cls_arr == "Dollar Chain"),
    "dg": (brand_arr == "Dollar General"),
    "fd": (brand_arr == "Family Dollar"),
    "dt": (brand_arr == "Dollar Tree"),
    "convenience": (cls_arr == "Convenience Store"),
    "other_combo": (cls_arr == "Other Combination"),
    "other_spec": (cls_arr == "Other/Specialty"),
}

panel_rows = []
for yi, (yr, dt_int) in enumerate(zip(years, snap_dates)):
    act = (auth_int <= dt_int) & (end_int >= dt_int)
    d = {"fips": fips_list, "year": np.full(n_c, yr, dtype=int)}
    for cname, cmask in classes.items():
        m = act & cmask
        d[cname] = np.bincount(store_cidx[m], minlength=n_c)
    # Annual independent grocery exits & entries during calendar year yr (for 2005..2025)
    if yr <= 2025:
        ex_ig = (cls_arr == "Independent/Small Grocery") & (end_yr_arr == yr)
        en_ig = (cls_arr == "Independent/Small Grocery") & (auth_yr_arr == yr)
        en_dc = (cls_arr == "Dollar Chain") & (auth_yr_arr == yr)
        en_dgfd = ((brand_arr == "Dollar General") | (brand_arr == "Family Dollar")) & (auth_yr_arr == yr)
        d["indep_exits"] = np.bincount(store_cidx[ex_ig], minlength=n_c)
        d["indep_entries"] = np.bincount(store_cidx[en_ig], minlength=n_c)
        d["dollar_entries"] = np.bincount(store_cidx[en_dc], minlength=n_c)
        d["dgfd_entries"] = np.bincount(store_cidx[en_dgfd], minlength=n_c)
    else:
        d["indep_exits"] = np.zeros(n_c, dtype=int)
        d["indep_entries"] = np.zeros(n_c, dtype=int)
        d["dollar_entries"] = np.zeros(n_c, dtype=int)
        d["dgfd_entries"] = np.zeros(n_c, dtype=int)
    panel_rows.append(pd.DataFrame(d))

panel = pd.concat(panel_rows, ignore_index=True)

# Merge population & static attributes
pop_long = counties.melt(id_vars=["fips"], value_vars=[f"POPESTIMATE{y}" for y in range(2000, 2027)],
                         var_name="yr_col", value_name="pop")
pop_long["year"] = pop_long["yr_col"].str.replace("POPESTIMATE", "").astype(int)
pop_long = pop_long[["fips", "year", "pop"]]

panel = panel.merge(pop_long, on=["fips", "year"], how="left")
panel = panel.merge(counties[["fips", "STNAME", "CTYNAME", "state_abbr", "rucc", "is_rural", "is_appalachia"]], on="fips", how="left")

panel["fresh_total"] = panel["supermarket"] + panel["indep_grocery"]
panel["fresh_per_10k"] = panel["fresh_total"] / (panel["pop"] / 10000.0)
panel["indep_per_10k"] = panel["indep_grocery"] / (panel["pop"] / 10000.0)
panel["super_per_10k"] = panel["supermarket"] / (panel["pop"] / 10000.0)
panel["dollar_per_10k"] = panel["dollar_chain"] / (panel["pop"] / 10000.0)
panel["dollar_to_fresh_ratio"] = panel["dollar_chain"] / np.maximum(panel["fresh_total"], 1)

panel.to_parquet(f"{DATA_DIR}/county_year_panel.parquet", index=False)
print(f"Saved county_year_panel.parquet: {len(panel):,} county-years ({panel['fips'].nunique()} counties x {panel['year'].nunique()} years)")

print("\n=== HEADLINE FRESH-PRODUCE CAPACITY (2000 -> 2005 -> 2026) ===")
def summarize_region(df, label):
    rows = []
    for y in [2000, 2005, 2010, 2015, 2020, 2026]:
        sub = df[df["year"] == y]
        pop = sub["pop"].sum()
        sup = sub["supermarket"].sum()
        ind = sub["indep_grocery"].sum()
        frs = sub["fresh_total"].sum()
        dol = sub["dollar_chain"].sum()
        dg_c = sub["dg"].sum()
        fd_c = sub["fd"].sum()
        dt_c = sub["dt"].sum()
        rows.append({
            "year": y, "pop_M": pop/1e6, "super": sup, "indep": ind, "fresh": frs,
            "dollar": dol, "dg": dg_c, "fd": fd_c, "dt": dt_c,
            "fresh_per_10k": frs / (pop / 1e4),
            "indep_per_10k": ind / (pop / 1e4),
            "dollar_per_10k": dol / (pop / 1e4),
            "dol_to_fresh": dol / max(frs, 1)
        })
    res = pd.DataFrame(rows)
    r00, r05, r26 = res[res["year"]==2000].iloc[0], res[res["year"]==2005].iloc[0], res[res["year"]==2026].iloc[0]
    print(f"\n--- {label} (N={df['fips'].nunique()} counties) ---")
    print(res[["year", "pop_M", "super", "indep", "fresh", "dollar", "fresh_per_10k", "dollar_per_10k", "dol_to_fresh"]].to_string(index=False))
    print(f"  2005->2026 Fresh/10k: {r05['fresh_per_10k']:.3f} -> {r26['fresh_per_10k']:.3f} ({(r26['fresh_per_10k']-r05['fresh_per_10k'])/r05['fresh_per_10k']*100:+.1f}%) | Indep/10k: {r05['indep_per_10k']:.3f} -> {r26['indep_per_10k']:.3f} ({(r26['indep_per_10k']-r05['indep_per_10k'])/r05['indep_per_10k']*100:+.1f}%) | Dollar/10k: {r05['dollar_per_10k']:.3f} -> {r26['dollar_per_10k']:.3f} ({(r26['dollar_per_10k']-r05['dollar_per_10k'])/r05['dollar_per_10k']*100:+.1f}%)")
    print(f"  2000->2026 Fresh/10k: {r00['fresh_per_10k']:.3f} -> {r26['fresh_per_10k']:.3f} ({(r26['fresh_per_10k']-r00['fresh_per_10k'])/r00['fresh_per_10k']*100:+.1f}%) [Note: 2000-2004 reflects pre-2005 survivors]")

summarize_region(panel, "United States (All 3,143 Counties)")
summarize_region(panel[panel["is_rural"] == 1], "Rural America (RUCC 4-9)")
summarize_region(panel[panel["is_rural"] == 0], "Metro / Urban America (RUCC 1-3)")
summarize_region(panel[panel["is_appalachia"] == 1], "Greater Appalachia (423 ARC Counties)")
summarize_region(panel[panel["state_abbr"] == "PA"], "Pennsylvania (All 67 Counties)")
summarize_region(panel[(panel["state_abbr"] == "PA") & (panel["is_appalachia"] == 1)], "Appalachian Pennsylvania (52 Counties)")
summarize_region(panel[(panel["state_abbr"] == "PA") & (panel["is_appalachia"] == 0)], "Non-Appalachian Pennsylvania (15 Counties)")
