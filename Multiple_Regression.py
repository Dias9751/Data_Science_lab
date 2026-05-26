import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns

merged_df = pd.read_csv("final_merged_dataset.csv")
X = merged_df[[
    "9_5_1_GB_XPD_RSDV",
    "8_2_1_SL_EMP_PCAP",
    "8_5_2_OECD",
    "9_C_1_OECD"
]]

y = merged_df["8_1_1_NY_GDP_PCAP"]

X = sm.add_constant(X)

model = sm.OLS(y, X).fit()

print(model.summary())

# Scatterplot with Regression Line

plt.figure(figsize=(10,6))

sns.regplot(
    data=merged_df,
    x="9_5_1_GB_XPD_RSDV",
    y="8_1_1_NY_GDP_PCAP",
    scatter_kws={"alpha":0.6},
    line_kws={"color":"red"}
)

plt.title("R&D Spending vs GDP Growth")

plt.show()

# Regression Residual Plot
predictions = model.predict(X)

residuals = y - predictions

plt.figure(figsize=(10,6))

sns.scatterplot(
    x=predictions,
    y=residuals
)

plt.axhline(
    y=0,
    color="red",
    linestyle="--"
)

plt.title("Residual Plot")

plt.xlabel("Predicted Values")
plt.ylabel("Residuals")

plt.show()

# Distribution of Residuals

plt.figure(figsize=(10,6))

sns.histplot(
    residuals,
    kde=True
)

plt.title("Distribution of Residuals")

plt.show()

# VIF (Multicollinearity Check)
from statsmodels.stats.outliers_influence import variance_inflation_factor

vif_data = pd.DataFrame()

vif_data["Feature"] = X.columns

vif_data["VIF"] = [
    variance_inflation_factor(X.values, i)
    for i in range(X.shape[1])
]

print(vif_data)

# Actual vs Predicted Plot
plt.figure(figsize=(10,6))

sns.scatterplot(
    x=y,
    y=predictions
)

plt.plot(
    [y.min(), y.max()],
    [y.min(), y.max()],
    color="red"
)

plt.title("Actual vs Predicted GDP Growth")

plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")

plt.show()