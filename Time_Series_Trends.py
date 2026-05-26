import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

merged_df = pd.read_csv("final_merged_dataset.csv")

# Professional style
sns.set_theme(style="whitegrid")

# Bigger fonts
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["axes.titlesize"] = 18
plt.rcParams["axes.labelsize"] = 14
plt.rcParams["xtick.labelsize"] = 11
plt.rcParams["ytick.labelsize"] = 11
plt.rcParams["legend.fontsize"] = 11

# Better DPI
plt.rcParams["figure.dpi"] = 120

yearly = merged_df.groupby("Year").mean(numeric_only=True)

plt.figure(figsize=(12,6))

plt.plot(
    yearly.index,
    yearly["9_5_1_GB_XPD_RSDV"],
    marker="o",
    linewidth=3
)

plt.title(
    "Average R&D Spending Over Time",
    fontsize=20,
    fontweight="bold"
)

plt.xlabel("Year")
plt.ylabel("Average Normalized Value")

plt.grid(alpha=0.3)

plt.show()