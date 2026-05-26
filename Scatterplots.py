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

plt.figure(figsize=(10,6))

sns.regplot(
    data=merged_df,
    x="9_5_1_GB_XPD_RSDV",
    y="8_1_1_NY_GDP_PCAP",
    scatter_kws={
        "alpha":0.6,
        "s":60
    },
    line_kws={
        "color":"red",
        "linewidth":3
    }
)

plt.title(
    "R&D Spending vs GDP Growth",
    fontsize=20,
    fontweight="bold"
)

plt.xlabel("R&D Spending")
plt.ylabel("GDP per Capita Growth")

plt.grid(alpha=0.3)

plt.show()
