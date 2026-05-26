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

plt.figure(figsize=(14,8))

sns.boxplot(
    data=merged_df.drop(columns=["Country", "Year"]),
    palette="Set2",
    linewidth=1.5
)

plt.xticks(rotation=45)

plt.title(
    "Boxplots of Economic and Innovation Indicators",
    fontsize=20,
    fontweight="bold"
)

plt.xlabel("Indicators")
plt.ylabel("Normalized Values")

plt.grid(alpha=0.3)

plt.show()