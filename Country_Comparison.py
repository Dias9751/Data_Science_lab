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

top_rd = merged_df.groupby("Country")[
    "9_5_1_GB_XPD_RSDV"
].mean().sort_values(ascending=False).head(10)

plt.figure(figsize=(10,6))

top_rd.plot(
    kind="barh"
)

plt.title(
    "Top 10 Countries by R&D Spending",
    fontsize=20,
    fontweight="bold"
)

plt.xlabel("Average Normalized R&D Spending")
plt.ylabel("Country")

plt.grid(alpha=0.3)

plt.show()