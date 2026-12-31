import pandas as pd
import numpy as np
import re

path = "/tmp/usda_audit/data/Historical SNAP Retailer Locator Data 2005-2025.csv"
df = pd.read_csv(path, low_memory=False)
print("Total rows:", len(df))
print("Columns:", list(df.columns))

df['auth_dt'] = pd.to_datetime(df['Authorization Date'], errors='coerce')
df['end_dt'] = pd.to_datetime(df['End Date'], errors='coerce')
print("Auth date min/max:", df['auth_dt'].min(), df['auth_dt'].max(), "missing:", df['auth_dt'].isna().sum())
print("End date min/max:", df['end_dt'].min(), df['end_dt'].max(), "still active (NaT):", df['end_dt'].isna().sum())

print("\n=== Store Type Counts ===")
print(df['Store Type'].value_counts(dropna=False))

print("\n=== Valid Lat/Lon ===")
valid_geo = df['Latitude'].notna() & df['Longitude'].notna() & (df['Latitude'] != 0) & (df['Longitude'] != 0)
print(f"Valid lat/lon: {valid_geo.sum():,} ({valid_geo.mean()*100:.2f}%)")

print("\n=== Top Dollar Store Patterns ===")
name_u = df['Store Name'].fillna('').str.upper().str.strip()
dg = name_u.str.contains(r'\bDOLLAR GENERAL\b|\bDG MARKET\b|\bDGX\b|\bDOLLAR GEN\b', regex=True)
fd = name_u.str.contains(r'\bFAMILY DOLLAR\b', regex=True)
dt = name_u.str.contains(r'\bDOLLAR TREE\b', regex=True)
c99 = name_u.str.contains(r'\b99 CENTS ONLY\b|\b99¢ ONLY\b', regex=True)
other_dollar = name_u.str.contains(r'\bDOLLAR\b', regex=True) & ~(dg | fd | dt | c99)

print(f"Dollar General (incl DG Market/DGX): {dg.sum():,}")
print(f"Family Dollar: {fd.sum():,}")
print(f"Dollar Tree: {dt.sum():,}")
print(f"Combo FD+DT: {(fd & dt).sum():,}")
print(f"99 Cents Only: {c99.sum():,}")
print(f"Other 'DOLLAR' names: {other_dollar.sum():,}")
print("\nSample Store Types for DG/FD/DT:")
print(df.loc[dg | fd | dt, 'Store Type'].value_counts().head(10))

print("\n=== Active Store Counts on July 1 by Year (2000-2025) + Dec 31, 2025 ===")
for yr in [1995, 2000, 2004, 2005, 2006, 2010, 2015, 2020, 2025]:
    dt_ref = pd.Timestamp(f"{yr}-07-01")
    act = (df['auth_dt'] <= dt_ref) & (df['end_dt'].isna() | (df['end_dt'] >= dt_ref))
    print(f"  {yr}: total={act.sum():,}, DG/FD/DT={(act & (dg|fd|dt)).sum():,}")

dt_end = pd.Timestamp("2025-12-31")
act_end = (df['auth_dt'] <= dt_end) & (df['end_dt'].isna() | (df['end_dt'] >= dt_end))
print(f"  2025-12-31 (entering 2026): total={act_end.sum():,}, DG/FD/DT={(act_end & (dg|fd|dt)).sum():,}")

print("\n=== End Date Year Distribution (earliest closures) ===")
print(df['end_dt'].dt.year.value_counts().sort_index().head(10))
