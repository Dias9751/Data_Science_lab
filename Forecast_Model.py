import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression


merged_df = pd.read_csv("final_merged_dataset.csv")

yearly_gdp = merged_df.groupby("Year")[
    "8_1_1_NY_GDP_PCAP"
].mean().reset_index()

# X and y
X = yearly_gdp[["Year"]]

y = yearly_gdp["8_1_1_NY_GDP_PCAP"]

# Model
forecast_model = LinearRegression()

forecast_model.fit(X, y)

# Future years
future_years = pd.DataFrame({
    "Year": [2025, 2026, 2027, 2028, 2029, 2030]
})

# Predictions
future_predictions = forecast_model.predict(
    future_years
)

# Results
forecast_df = future_years.copy()

forecast_df["Forecast_GDP"] = future_predictions

print(forecast_df)

# Plot Forecast

plt.figure(figsize=(12,6))

# Historical
plt.plot(
    yearly_gdp["Year"],
    yearly_gdp["8_1_1_NY_GDP_PCAP"],
    marker="o",
    linewidth=3,
    label="Historical"
)

# Forecast
plt.plot(
    forecast_df["Year"],
    forecast_df["Forecast_GDP"],
    marker="o",
    linestyle="--",
    linewidth=3,
    label="Forecast"
)

plt.title(
    "GDP Growth Forecast to 2030",
    fontsize=18,
    fontweight="bold"
)

plt.xlabel("Year")
plt.ylabel("Average GDP Growth")

plt.legend()

plt.grid(alpha=0.3)

plt.show()