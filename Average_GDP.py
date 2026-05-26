import pandas as pd
import matplotlib.pyplot as plt

merged_df = pd.read_csv("final_merged_dataset.csv")

yearly_gdp = merged_df.groupby("Year")[
    "8_1_1_NY_GDP_PCAP"
].mean().reset_index()

print(yearly_gdp.head())

# Trend Plot
plt.figure(figsize=(10,6))

plt.plot(
    yearly_gdp["Year"],
    yearly_gdp["8_1_1_NY_GDP_PCAP"],
    marker="o",
    linewidth=3
)

plt.title("Average GDP Growth Over Time")

plt.xlabel("Year")
plt.ylabel("GDP Growth")

plt.grid(alpha=0.3)

plt.show()
