import statsmodels.api as sm
import pandas as pd
import numpy as np

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

merged_df = pd.read_csv("final_merged_dataset.csv")

# =========================================
# VARIABLES
# =========================================

X = merged_df["9_5_1_GB_XPD_RSDV"]

y = merged_df["8_1_1_NY_GDP_PCAP"]

# Add constant
X = sm.add_constant(X)

# =========================================
# MODEL
# =========================================

model = sm.OLS(y, X).fit()

# =========================================
# PREDICTIONS
# =========================================

predictions = model.predict(X)

# =========================================
# EVALUATION METRICS
# =========================================

# MSE
mse = mean_squared_error(
    y,
    predictions
)

# RMSE
rmse = np.sqrt(mse)

# MAE
mae = mean_absolute_error(
    y,
    predictions
)

# R²
r2 = r2_score(
    y,
    predictions
)

# =========================================
# RESULTS
# =========================================

print("RMSE:", rmse)
print("MAE:", mae)
print("R²:", r2)