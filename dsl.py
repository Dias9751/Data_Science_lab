import pandas as pd
import numpy as np

from sklearn.impute import KNNImputer
from sklearn.preprocessing import MinMaxScaler

# =====================================================
# LOAD DATA
# =====================================================

goal8 = pd.read_csv("OECD.WISE.RSB,DSD_SDG@DF_SDG_G_8,2.0+all.csv")

goal9 = pd.read_csv("OECD.WISE.RSB,DSD_SDG@DF_SDG_G_9,2.0+all.csv")

# =====================================================
# SELECT FEATURES
# =====================================================

goal8_features = [
    "8_5_2_OECD",
    "8_6_1_OECD",
    "8_1_1_NY_GDP_PCAP",
    "8_2_1_SL_EMP_PCAP",
    "8_10_2_FB_BNK_ACCSS"
]

goal9_features = [
    "9_5_1_GB_XPD_RSDV",
    "9_5_2_GB_POP_SCIERD",
    "9_2_1_NV_IND_MANF_CD",
    "9_2_1_NV_IND_MANFPC",
    "9_C_1_OECD"
]

goal8 = goal8[
    goal8["SDG_SERIES"].isin(goal8_features)
]

goal9 = goal9[
    goal9["SDG_SERIES"].isin(goal9_features)
]

# =====================================================
# KEEP IMPORTANT COLUMNS
# =====================================================

goal8 = goal8[[
    "REF_AREA",
    "TIME_PERIOD",
    "SDG_SERIES",
    "OBS_VALUE"
]]

goal9 = goal9[[
    "REF_AREA",
    "TIME_PERIOD",
    "SDG_SERIES",
    "OBS_VALUE"
]]

# Rename columns
goal8.columns = ["Country", "Year", "Indicator", "Value"]
goal9.columns = ["Country", "Year", "Indicator", "Value"]

# =====================================================
# DATA TYPES
# =====================================================

goal8["Year"] = pd.to_numeric(goal8["Year"], errors="coerce")
goal9["Year"] = pd.to_numeric(goal9["Year"], errors="coerce")

goal8["Value"] = pd.to_numeric(goal8["Value"], errors="coerce")
goal9["Value"] = pd.to_numeric(goal9["Value"], errors="coerce")

# =====================================================
# REMOVE DUPLICATES
# =====================================================

goal8 = goal8.drop_duplicates()
goal9 = goal9.drop_duplicates()

# =====================================================
# REMOVE NEGATIVE VALUES
# =====================================================

goal8 = goal8[goal8["Value"] >= 0]
goal9 = goal9[goal9["Value"] >= 0]

# =====================================================
# PIVOT TABLE
# indicators -> columns
# =====================================================

goal8_wide = goal8.pivot_table(
    index=["Country", "Year"],
    columns="Indicator",
    values="Value"
).reset_index()

goal9_wide = goal9.pivot_table(
    index=["Country", "Year"],
    columns="Indicator",
    values="Value"
).reset_index()

# =====================================================
# HANDLE MISSING VALUES
# =====================================================

# Interpolation by country
goal8_wide = goal8_wide.groupby("Country").apply(
    lambda group: group.interpolate()
)

goal9_wide = goal9_wide.groupby("Country").apply(
    lambda group: group.interpolate()
)

goal8_wide = goal8_wide.reset_index(drop=True)
goal9_wide = goal9_wide.reset_index(drop=True)

# Fill remaining NA with median
goal8_wide = goal8_wide.fillna(
    goal8_wide.median(numeric_only=True)
)

goal9_wide = goal9_wide.fillna(
    goal9_wide.median(numeric_only=True)
)

# =====================================================
# KNN IMPUTATION
# =====================================================

numeric_cols8 = goal8_wide.select_dtypes(
    include=np.number
).columns.drop("Year")

numeric_cols9 = goal9_wide.select_dtypes(
    include=np.number
).columns.drop("Year")

imputer = KNNImputer(n_neighbors=5)

goal8_wide[numeric_cols8] = imputer.fit_transform(
    goal8_wide[numeric_cols8]
)

goal9_wide[numeric_cols9] = imputer.fit_transform(
    goal9_wide[numeric_cols9]
)

# =====================================================
# NORMALIZATION
# =====================================================

scaler = MinMaxScaler()

goal8_wide[numeric_cols8] = scaler.fit_transform(
    goal8_wide[numeric_cols8]
)

goal9_wide[numeric_cols9] = scaler.fit_transform(
    goal9_wide[numeric_cols9]
)

# =====================================================
# MERGE DATASETS
# =====================================================

merged_df = pd.merge(
    goal8_wide,
    goal9_wide,
    on=["Country", "Year"],
    how="inner"
)

# =====================================================
# FINAL CHECK
# =====================================================

print(merged_df.head())

print(merged_df.shape)

print(merged_df.isnull().sum())

# =====================================================
# SAVE FINAL DATASET
# =====================================================

merged_df.to_csv(
    "final_merged_dataset.csv",
    index=False
)

print("Dataset saved successfully.")